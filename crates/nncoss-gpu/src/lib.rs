//! 在 Vulkan 上运行 `nncoss-gpu-kernels` 编译出的 SPIR-V 内核。
//!
//! 内核用普通 Rust 编写，经 rustc、`nncoss-gpuc` 与 LLVM 的 SPIR-V 后端编译（见 docs/gpu.md 与
//! tools/build_gpu_kernels.py），生成的 SPIR-V 嵌在本 crate 里。Vulkan 在运行时动态加载，
//! 没有 Vulkan 的机器上 [`Gpu::new`] 返回错误，其余代码照常编译。macOS 上经 MoltenVK 运行。
//!
//! 目前提供 INT8 分块矩阵乘向量（[`Q8Matvec`]），权重布局与 nncoss 的 INT8 模型文件相同。

use std::ffi::{CStr, CString};
use std::fmt;
use std::sync::Arc;
use std::time::Instant;

use ash::vk;

/// 嵌入的内核：(入口名, SPIR-V, 每组线程数)。
pub const VECTOR_ADD: Kernel = Kernel {
    entry: "vector_add",
    spirv: include_bytes!("../kernels/vector_add.spv"),
    threads: 64,
};
pub const Q8_MATVEC: Kernel = Kernel {
    entry: "q8_matvec",
    spirv: include_bytes!("../kernels/q8_matvec.spv"),
    threads: 64,
};

#[derive(Clone, Copy, Debug)]
pub struct Kernel {
    pub entry: &'static str,
    pub spirv: &'static [u8],
    pub threads: u32,
}

#[derive(Debug)]
pub struct Error(String);

impl fmt::Display for Error {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0)
    }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;

fn error(context: &str, result: vk::Result) -> Error {
    Error(format!("{context}：{result}"))
}

/// 选择哪一块 GPU。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Preference {
    /// 独立显卡（显存带宽高），没有时用第一块。
    Discrete,
    /// 集成显卡。
    Integrated,
}

struct Device {
    _entry: ash::Entry,
    instance: ash::Instance,
    physical: vk::PhysicalDevice,
    device: ash::Device,
    queue: vk::Queue,
    family: u32,
}

impl Drop for Device {
    fn drop(&mut self) {
        unsafe {
            let _ = self.device.device_wait_idle();
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}

/// 一块 GPU 与它的计算队列。
pub struct Gpu {
    device: Arc<Device>,
    name: String,
}

/// 显存中的缓冲区。
pub struct Buffer {
    device: Arc<Device>,
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    bytes: usize,
}

impl Drop for Buffer {
    fn drop(&mut self) {
        unsafe {
            self.device.device.destroy_buffer(self.buffer, None);
            self.device.device.free_memory(self.memory, None);
        }
    }
}

impl Buffer {
    pub fn bytes(&self) -> usize {
        self.bytes
    }
}

/// 创建好的计算管线。
pub struct Pipeline {
    device: Arc<Device>,
    module: vk::ShaderModule,
    set_layout: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    bindings: usize,
}

impl Drop for Pipeline {
    fn drop(&mut self) {
        unsafe {
            let device = &self.device.device;
            device.destroy_pipeline(self.pipeline, None);
            device.destroy_pipeline_layout(self.layout, None);
            device.destroy_descriptor_set_layout(self.set_layout, None);
            device.destroy_shader_module(self.module, None);
        }
    }
}

impl Gpu {
    /// 加载 Vulkan 并打开一块 GPU。macOS 上需要 MoltenVK 与 Vulkan loader（见 docs/gpu.md）。
    pub fn new(preference: Preference) -> Result<Gpu> {
        unsafe {
            let entry =
                ash::Entry::load().map_err(|error| Error(format!("加载 Vulkan：{error}")))?;
            let available = entry
                .enumerate_instance_extension_properties(None)
                .map_err(|e| error("列出实例扩展", e))?;
            let has = |name: &CStr| {
                available
                    .iter()
                    .any(|property| property.extension_name_as_c_str() == Ok(name))
            };
            // MoltenVK 等“可移植”实现只在请求了 portability enumeration 后才会被列出。
            let mut extensions = Vec::new();
            let mut flags = vk::InstanceCreateFlags::empty();
            if has(ash::khr::portability_enumeration::NAME) {
                extensions.push(ash::khr::portability_enumeration::NAME.as_ptr());
                flags |= vk::InstanceCreateFlags::ENUMERATE_PORTABILITY_KHR;
            }
            let application = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_3);
            let instance = entry
                .create_instance(
                    &vk::InstanceCreateInfo::default()
                        .application_info(&application)
                        .enabled_extension_names(&extensions)
                        .flags(flags),
                    None,
                )
                .map_err(|e| error("创建 Vulkan 实例", e))?;
            let devices = instance
                .enumerate_physical_devices()
                .map_err(|e| error("列出 GPU", e))?;
            let wanted = match preference {
                Preference::Discrete => vk::PhysicalDeviceType::DISCRETE_GPU,
                Preference::Integrated => vk::PhysicalDeviceType::INTEGRATED_GPU,
            };
            let Some(physical) = devices
                .iter()
                .copied()
                .find(|device| {
                    instance.get_physical_device_properties(*device).device_type == wanted
                })
                .or_else(|| devices.first().copied())
            else {
                instance.destroy_instance(None);
                return Err(Error("没有可用的 GPU".into()));
            };
            let properties = instance.get_physical_device_properties(physical);
            let name = CStr::from_ptr(properties.device_name.as_ptr())
                .to_string_lossy()
                .into_owned();
            let Some(family) = instance
                .get_physical_device_queue_family_properties(physical)
                .iter()
                .position(|family| family.queue_flags.contains(vk::QueueFlags::COMPUTE))
            else {
                instance.destroy_instance(None);
                return Err(Error(format!("{name} 没有计算队列")));
            };
            let family = family as u32;
            let device_extensions = instance
                .enumerate_device_extension_properties(physical)
                .map_err(|e| error("列出设备扩展", e))?;
            let mut enabled = Vec::new();
            if device_extensions.iter().any(|property| {
                property.extension_name_as_c_str() == Ok(ash::khr::portability_subset::NAME)
            }) {
                enabled.push(ash::khr::portability_subset::NAME.as_ptr());
            }
            // LLVM 生成的 SPIR-V 声明了 Int8 能力，设备支持时打开对应的特性。
            let mut supported = vk::PhysicalDeviceVulkan12Features::default();
            let mut query = vk::PhysicalDeviceFeatures2::default().push_next(&mut supported);
            instance.get_physical_device_features2(physical, &mut query);
            let mut features = vk::PhysicalDeviceVulkan12Features::default()
                .shader_int8(supported.shader_int8 == vk::TRUE)
                .storage_buffer8_bit_access(supported.storage_buffer8_bit_access == vk::TRUE);
            let priorities = [1.0];
            let queues = [vk::DeviceQueueCreateInfo::default()
                .queue_family_index(family)
                .queue_priorities(&priorities)];
            let device = instance
                .create_device(
                    physical,
                    &vk::DeviceCreateInfo::default()
                        .queue_create_infos(&queues)
                        .enabled_extension_names(&enabled)
                        .push_next(&mut features),
                    None,
                )
                .map_err(|e| error("创建逻辑设备", e))?;
            let queue = device.get_device_queue(family, 0);
            Ok(Gpu {
                device: Arc::new(Device {
                    _entry: entry,
                    instance,
                    physical,
                    device,
                    queue,
                    family,
                }),
                name,
            })
        }
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    fn allocate(&self, bytes: usize, host: bool) -> Result<(vk::Buffer, vk::DeviceMemory)> {
        unsafe {
            let device = &self.device.device;
            let usage = vk::BufferUsageFlags::STORAGE_BUFFER
                | vk::BufferUsageFlags::TRANSFER_SRC
                | vk::BufferUsageFlags::TRANSFER_DST;
            let buffer = device
                .create_buffer(
                    &vk::BufferCreateInfo::default()
                        .size(bytes.max(4) as u64)
                        .usage(usage),
                    None,
                )
                .map_err(|e| error("创建缓冲区", e))?;
            let requirements = device.get_buffer_memory_requirements(buffer);
            let memory_properties = self
                .device
                .instance
                .get_physical_device_memory_properties(self.device.physical);
            let wanted = if host {
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT
            } else {
                vk::MemoryPropertyFlags::DEVICE_LOCAL
            };
            let Some(index) = (0..memory_properties.memory_type_count).find(|index| {
                requirements.memory_type_bits & (1 << index) != 0
                    && memory_properties.memory_types[*index as usize]
                        .property_flags
                        .contains(wanted)
            }) else {
                device.destroy_buffer(buffer, None);
                return Err(Error("没有合适的内存类型".into()));
            };
            let memory = match device.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(requirements.size)
                    .memory_type_index(index),
                None,
            ) {
                Ok(memory) => memory,
                Err(e) => {
                    device.destroy_buffer(buffer, None);
                    return Err(error("分配显存", e));
                }
            };
            device
                .bind_buffer_memory(buffer, memory, 0)
                .map_err(|e| error("绑定显存", e))?;
            Ok((buffer, memory))
        }
    }

    /// 在显存中分配 `bytes` 字节（内容未定义）。
    pub fn buffer(&self, bytes: usize) -> Result<Buffer> {
        let (buffer, memory) = self.allocate(bytes, false)?;
        Ok(Buffer {
            device: self.device.clone(),
            buffer,
            memory,
            bytes,
        })
    }

    /// 经暂存区把数据复制到显存。
    pub fn upload(&self, data: &[u8]) -> Result<Buffer> {
        let target = self.buffer(data.len())?;
        let staging = self.staging(data.len())?;
        unsafe {
            let pointer = self
                .device
                .device
                .map_memory(
                    staging.memory,
                    0,
                    vk::WHOLE_SIZE,
                    vk::MemoryMapFlags::empty(),
                )
                .map_err(|e| error("映射暂存区", e))?;
            std::ptr::copy_nonoverlapping(data.as_ptr(), pointer.cast(), data.len());
            self.device.device.unmap_memory(staging.memory);
        }
        self.copy(&staging, &target, data.len())?;
        Ok(target)
    }

    /// 经暂存区把显存中的数据读回主机。
    pub fn download(&self, source: &Buffer) -> Result<Vec<u8>> {
        let staging = self.staging(source.bytes)?;
        self.copy(source, &staging, source.bytes)?;
        unsafe {
            let pointer = self
                .device
                .device
                .map_memory(
                    staging.memory,
                    0,
                    vk::WHOLE_SIZE,
                    vk::MemoryMapFlags::empty(),
                )
                .map_err(|e| error("映射暂存区", e))?;
            let data = std::slice::from_raw_parts(pointer.cast::<u8>(), source.bytes).to_vec();
            self.device.device.unmap_memory(staging.memory);
            Ok(data)
        }
    }

    fn staging(&self, bytes: usize) -> Result<Buffer> {
        let (buffer, memory) = self.allocate(bytes, true)?;
        Ok(Buffer {
            device: self.device.clone(),
            buffer,
            memory,
            bytes,
        })
    }

    /// 录制并提交一段命令，等它完成，返回从提交到完成的秒数。
    fn submit(&self, record: impl FnOnce(vk::CommandBuffer)) -> Result<f64> {
        unsafe {
            let device = &self.device.device;
            let pool = device
                .create_command_pool(
                    &vk::CommandPoolCreateInfo::default().queue_family_index(self.device.family),
                    None,
                )
                .map_err(|e| error("创建命令池", e))?;
            let result = (|| {
                let command = device
                    .allocate_command_buffers(
                        &vk::CommandBufferAllocateInfo::default()
                            .command_pool(pool)
                            .command_buffer_count(1),
                    )
                    .map_err(|e| error("分配命令缓冲", e))?[0];
                device
                    .begin_command_buffer(command, &vk::CommandBufferBeginInfo::default())
                    .map_err(|e| error("开始录制", e))?;
                record(command);
                device
                    .end_command_buffer(command)
                    .map_err(|e| error("结束录制", e))?;
                let fence = device
                    .create_fence(&vk::FenceCreateInfo::default(), None)
                    .map_err(|e| error("创建栅栏", e))?;
                let commands = [command];
                let started = Instant::now();
                let submitted = device
                    .queue_submit(
                        self.device.queue,
                        &[vk::SubmitInfo::default().command_buffers(&commands)],
                        fence,
                    )
                    .and_then(|_| device.wait_for_fences(&[fence], true, u64::MAX));
                let seconds = started.elapsed().as_secs_f64();
                device.destroy_fence(fence, None);
                submitted.map_err(|e| error("提交并等待", e))?;
                Ok(seconds)
            })();
            device.destroy_command_pool(pool, None);
            result
        }
    }

    fn copy(&self, source: &Buffer, target: &Buffer, bytes: usize) -> Result<()> {
        self.submit(|command| unsafe {
            self.device.device.cmd_copy_buffer(
                command,
                source.buffer,
                target.buffer,
                &[vk::BufferCopy::default().size(bytes as u64)],
            );
        })
        .map(|_| ())
    }

    /// 为内核创建计算管线，绑定 0..bindings 都是存储缓冲区。
    pub fn pipeline(&self, kernel: Kernel, bindings: usize) -> Result<Pipeline> {
        unsafe {
            let device = &self.device.device;
            let words: Vec<u32> = kernel
                .spirv
                .as_chunks::<4>()
                .0
                .iter()
                .map(|chunk| u32::from_le_bytes(*chunk))
                .collect();
            let module = device
                .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)
                .map_err(|e| error("创建着色器模块", e))?;
            let descriptor_bindings: Vec<_> = (0..bindings as u32)
                .map(|binding| {
                    vk::DescriptorSetLayoutBinding::default()
                        .binding(binding)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .descriptor_count(1)
                        .stage_flags(vk::ShaderStageFlags::COMPUTE)
                })
                .collect();
            let set_layout = device
                .create_descriptor_set_layout(
                    &vk::DescriptorSetLayoutCreateInfo::default().bindings(&descriptor_bindings),
                    None,
                )
                .map_err(|e| error("创建描述符布局", e))?;
            let set_layouts = [set_layout];
            let layout = device
                .create_pipeline_layout(
                    &vk::PipelineLayoutCreateInfo::default().set_layouts(&set_layouts),
                    None,
                )
                .map_err(|e| error("创建管线布局", e))?;
            let entry = CString::new(kernel.entry).expect("入口名不含 NUL");
            let stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .module(module)
                .name(&entry);
            let pipeline = device
                .create_compute_pipelines(
                    vk::PipelineCache::null(),
                    &[vk::ComputePipelineCreateInfo::default()
                        .stage(stage)
                        .layout(layout)],
                    None,
                )
                .map_err(|(_, e)| error("创建计算管线", e))?[0];
            Ok(Pipeline {
                device: self.device.clone(),
                module,
                set_layout,
                layout,
                pipeline,
                bindings,
            })
        }
    }

    /// 用 `buffers` 作为绑定 0..n 调度 `groups` 个工作组，重复 `repeat` 次（中间加内存屏障），
    /// 返回每次的平均秒数。
    pub fn dispatch(
        &self,
        pipeline: &Pipeline,
        buffers: &[&Buffer],
        groups: u32,
        repeat: u32,
    ) -> Result<f64> {
        assert_eq!(
            buffers.len(),
            pipeline.bindings,
            "缓冲区个数与管线的绑定数不同"
        );
        unsafe {
            let device = &self.device.device;
            let sizes = [vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(buffers.len() as u32)];
            let pool = device
                .create_descriptor_pool(
                    &vk::DescriptorPoolCreateInfo::default()
                        .max_sets(1)
                        .pool_sizes(&sizes),
                    None,
                )
                .map_err(|e| error("创建描述符池", e))?;
            let set_layouts = [pipeline.set_layout];
            let result = (|| {
                let set = device
                    .allocate_descriptor_sets(
                        &vk::DescriptorSetAllocateInfo::default()
                            .descriptor_pool(pool)
                            .set_layouts(&set_layouts),
                    )
                    .map_err(|e| error("分配描述符集", e))?[0];
                let infos: Vec<[vk::DescriptorBufferInfo; 1]> = buffers
                    .iter()
                    .map(|buffer| {
                        [vk::DescriptorBufferInfo::default()
                            .buffer(buffer.buffer)
                            .range(vk::WHOLE_SIZE)]
                    })
                    .collect();
                let writes: Vec<_> = infos
                    .iter()
                    .enumerate()
                    .map(|(binding, info)| {
                        vk::WriteDescriptorSet::default()
                            .dst_set(set)
                            .dst_binding(binding as u32)
                            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                            .buffer_info(info)
                    })
                    .collect();
                device.update_descriptor_sets(&writes, &[]);
                let seconds = self.submit(|command| {
                    device.cmd_bind_pipeline(
                        command,
                        vk::PipelineBindPoint::COMPUTE,
                        pipeline.pipeline,
                    );
                    device.cmd_bind_descriptor_sets(
                        command,
                        vk::PipelineBindPoint::COMPUTE,
                        pipeline.layout,
                        0,
                        &[set],
                        &[],
                    );
                    for _ in 0..repeat {
                        device.cmd_dispatch(command, groups, 1, 1);
                        let barrier = vk::MemoryBarrier::default()
                            .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                            .dst_access_mask(
                                vk::AccessFlags::SHADER_READ | vk::AccessFlags::TRANSFER_READ,
                            );
                        device.cmd_pipeline_barrier(
                            command,
                            vk::PipelineStageFlags::COMPUTE_SHADER,
                            vk::PipelineStageFlags::COMPUTE_SHADER
                                | vk::PipelineStageFlags::TRANSFER,
                            vk::DependencyFlags::empty(),
                            &[barrier],
                            &[],
                            &[],
                        );
                    }
                })?;
                Ok(seconds / repeat.max(1) as f64)
            })();
            device.destroy_descriptor_pool(pool, None);
            result
        }
    }
}

fn bytes_of<T: Copy>(values: &[T]) -> &[u8] {
    // 只用于 f32、u32 这样没有填充字节的类型。
    unsafe { std::slice::from_raw_parts(values.as_ptr().cast(), std::mem::size_of_val(values)) }
}

/// 显存中的 INT8 分块矩阵（每 64 个元素一块），用于 y = W·x。
pub struct Q8Matvec<'a> {
    gpu: &'a Gpu,
    pipeline: Pipeline,
    codes: Buffer,
    descales: Buffer,
    input: Buffer,
    output: Buffer,
    params: Buffer,
    rows: usize,
    columns: usize,
}

impl<'a> Q8Matvec<'a> {
    /// `codes` 为 rows × columns 个 int8（行优先），`descales` 为 rows × columns/64 个还原系数。
    /// columns 必须是 64 的倍数且不超过 1024。
    pub fn new(
        gpu: &'a Gpu,
        rows: usize,
        columns: usize,
        codes: &[i8],
        descales: &[f32],
    ) -> Result<Self> {
        if rows == 0 || columns == 0 || !columns.is_multiple_of(64) || columns > 1024 {
            return Err(Error(format!("不支持的形状 {rows}×{columns}")));
        }
        if codes.len() != rows * columns || descales.len() != rows * columns / 64 {
            return Err(Error("码或还原系数的个数与形状不符".into()));
        }
        let codes_bytes: Vec<u8> = codes.iter().map(|code| *code as u8).collect();
        Ok(Q8Matvec {
            gpu,
            pipeline: gpu.pipeline(Q8_MATVEC, 5)?,
            codes: gpu.upload(&codes_bytes)?,
            descales: gpu.upload(bytes_of(descales))?,
            input: gpu.buffer(columns * 4)?,
            output: gpu.buffer(rows * 4)?,
            params: gpu.upload(bytes_of(&[rows as u32, columns as u32]))?,
            rows,
            columns,
        })
    }

    /// y = W·x。
    pub fn run(&self, x: &[f32]) -> Result<Vec<f32>> {
        assert_eq!(x.len(), self.columns, "x 的长度与列数不同");
        let staged = self.gpu.upload(bytes_of(x))?;
        self.gpu.copy(&staged, &self.input, x.len() * 4)?;
        self.time(1)?;
        let bytes = self.gpu.download(&self.output)?;
        Ok(bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|chunk| f32::from_le_bytes(*chunk))
            .collect())
    }

    /// 用当前输入重复计算 `repeat` 次，返回每次的平均秒数。
    pub fn time(&self, repeat: u32) -> Result<f64> {
        let buffers = [
            &self.codes,
            &self.descales,
            &self.input,
            &self.output,
            &self.params,
        ];
        let groups = (self.rows as u32).div_ceil(8);
        self.gpu.dispatch(&self.pipeline, &buffers, groups, repeat)
    }

    /// 每次计算要读的权重字节数。
    pub fn weight_bytes(&self) -> usize {
        self.rows * self.columns + self.rows * self.columns / 64 * 4
    }
}

/// 与 `q8_matvec` 内核完全相同的运算顺序（每行 64 个 lane 各自累加，再按 lane 顺序求和），
/// 用来逐位核对 GPU 的结果。
pub fn q8_matvec_reference(
    codes: &[i8],
    descales: &[f32],
    x: &[f32],
    rows: usize,
    columns: usize,
) -> Vec<f32> {
    let blocks = columns / 64;
    (0..rows)
        .map(|row| {
            let mut total = 0.0f32;
            for lane in 0..64 {
                let mut partial = 0.0f32;
                let mut word = lane;
                while word < columns / 4 {
                    let column = word * 4;
                    let code = |k: usize| codes[row * columns + column + k] as f32;
                    let dot = code(0) * x[column]
                        + code(1) * x[column + 1]
                        + code(2) * x[column + 2]
                        + code(3) * x[column + 3];
                    partial += dot * descales[row * blocks + word / 16];
                    word += 64;
                }
                total += partial;
            }
            total
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 没有 Vulkan 时跳过；设置 NNCOSS_GPU_REQUIRED=1（CI 用 Mesa lavapipe）时改为失败。
    fn gpu() -> Option<Gpu> {
        match Gpu::new(Preference::Discrete) {
            Ok(gpu) => {
                eprintln!("GPU：{}", gpu.name());
                Some(gpu)
            }
            Err(error)
                if std::env::var_os("NNCOSS_GPU_REQUIRED").is_some_and(|value| value == "1") =>
            {
                panic!("NNCOSS_GPU_REQUIRED=1 但没有可用的 Vulkan 设备：{error}")
            }
            Err(error) => {
                eprintln!("跳过：{error}");
                None
            }
        }
    }

    #[test]
    fn vector_add_matches_the_cpu_bit_for_bit() {
        let Some(gpu) = gpu() else { return };
        let count = 10_000usize;
        let a: Vec<f32> = (0..count).map(|i| i as f32 * 0.25 - 7.0).collect();
        let b: Vec<f32> = (0..count).map(|i| (i % 77) as f32 * 0.125).collect();
        let buffers = [
            gpu.upload(bytes_of(&a)).unwrap(),
            gpu.upload(bytes_of(&b)).unwrap(),
            gpu.buffer(count * 4).unwrap(),
            gpu.upload(bytes_of(&[count as u32])).unwrap(),
        ];
        let pipeline = gpu.pipeline(VECTOR_ADD, 4).unwrap();
        let references: Vec<&Buffer> = buffers.iter().collect();
        gpu.dispatch(
            &pipeline,
            &references,
            (count as u32).div_ceil(VECTOR_ADD.threads),
            1,
        )
        .unwrap();
        let out = gpu.download(&buffers[2]).unwrap();
        for (index, chunk) in out.as_chunks::<4>().0.iter().enumerate() {
            let value = f32::from_le_bytes(*chunk);
            assert_eq!(
                value.to_bits(),
                (a[index] + b[index]).to_bits(),
                "第 {index} 个"
            );
        }
    }

    #[test]
    fn q8_matvec_matches_the_reference() {
        let Some(gpu) = gpu() else { return };
        // 行数不是 8 的倍数，覆盖最后一组不满的情况。
        let (rows, columns) = (203usize, 320usize);
        let codes: Vec<i8> = (0..rows * columns)
            .map(|i| ((i * 37 + 11) % 255) as i32 as i8)
            .collect();
        let descales: Vec<f32> = (0..rows * columns / 64)
            .map(|i| (i % 13) as f32 * 1e-3 + 1e-4)
            .collect();
        let x: Vec<f32> = (0..columns).map(|i| (i % 19) as f32 * 0.1 - 0.9).collect();
        let matvec = Q8Matvec::new(&gpu, rows, columns, &codes, &descales).unwrap();
        let actual = matvec.run(&x).unwrap();
        let expected = q8_matvec_reference(&codes, &descales, &x, rows, columns);
        let peak = expected
            .iter()
            .fold(0.0f32, |peak, value| peak.max(value.abs()));
        for (row, (actual, expected)) in actual.iter().zip(&expected).enumerate() {
            // Metal 的快速数学可能把乘加合并，逐位一致只在关闭时成立（见 docs/gpu.md），这里允许舍入误差。
            assert!(
                (actual - expected).abs() <= peak * 1e-5,
                "第 {row} 行：{actual} 与 {expected}"
            );
        }
    }

    #[test]
    fn q8_matvec_rejects_unsupported_shapes() {
        let Some(gpu) = gpu() else { return };
        assert!(Q8Matvec::new(&gpu, 4, 100, &[0; 400], &[0.0; 4]).is_err());
        assert!(Q8Matvec::new(&gpu, 4, 2048, &[0; 8192], &[0.0; 128]).is_err());
    }
}
