//! Vulkan 设备、缓冲区、计算管线与预先录制的命令缓冲。

use std::collections::HashMap;
use std::ffi::{CStr, CString};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use ash::vk;

use crate::{Error, Kernel, Result};

fn error(context: &str, result: vk::Result) -> Error {
    Error(format!("{context}：{result}"))
}

/// 选择哪一块 GPU。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Preference {
    /// 独立显卡（显存带宽高），没有时用第一块。
    #[default]
    Discrete,
    /// 集成显卡。
    Integrated,
}

/// 对浮点结果的要求。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Precision {
    /// 除法与开方必须正确舍入：设备自己的运算不满足时用整数运算修正，修正后仍不满足则返回错误。
    #[default]
    Exact,
    /// 接受设备自己的除法、开方与乘加，不作任何修正：结果只保证与 CPU 接近，生成的 token 可能不同。
    Approximate,
}

/// 复用的临时传输命令池与栅栏，避免每次 upload／zeroed 都反复创建销毁。
struct Transfer {
    pool: vk::CommandPool,
    command: vk::CommandBuffer,
    fence: vk::Fence,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct PipelineKey {
    entry: &'static str,
    exact: bool,
    rounding: Option<i32>,
}

// 管线本身强持有 Device。缓存由 Gpu 及仍可执行的命令持有，避免 Device 经缓存持有自己。
type SharedPipelines = Arc<Mutex<HashMap<PipelineKey, Arc<Pipeline>>>>;

pub(crate) struct Device {
    memory_properties: vk::PhysicalDeviceMemoryProperties,
    local_bytes: Arc<AtomicU64>,
    device: ash::Device,
    queue: vk::Queue,
    family: u32,
    max_storage_buffer_range: u32,
    pipeline_cache: vk::PipelineCache,
    transfer: Mutex<Transfer>,
    /// vkQueueSubmit 要求同一个队列的提交互斥（多个线程共用一块 GPU 时）。
    submit: Mutex<()>,
}

impl Device {
    /// 依次提交命令缓冲（与其他线程的提交互斥），不等待完成。
    fn submit(
        &self,
        commands: &[vk::CommandBuffer],
        fence: vk::Fence,
    ) -> std::result::Result<(), vk::Result> {
        let _guard = self
            .submit
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        unsafe {
            self.device.queue_submit(
                self.queue,
                &[vk::SubmitInfo::default().command_buffers(commands)],
                fence,
            )
        }
    }
}

impl Drop for Device {
    fn drop(&mut self) {
        unsafe {
            let _ = self.device.device_wait_idle();
            if let Ok(transfer) = self.transfer.lock() {
                self.device.destroy_fence(transfer.fence, None);
                self.device.destroy_command_pool(transfer.pool, None);
            }
            if self.pipeline_cache != vk::PipelineCache::null() {
                self.device
                    .destroy_pipeline_cache(self.pipeline_cache, None);
            }
            self.device.destroy_device(None);
        }
    }
}

/// 整个进程共用一个 Vulkan 实例，建立后不销毁：销毁实例时 Vulkan loader 可能卸载驱动的动态库，
/// 而驱动的后台线程（如 lavapipe）还在运行，进程会崩溃。
struct Vulkan {
    _entry: ash::Entry,
    instance: ash::Instance,
    // Independent logical devices can refer to the same physical heap.
    local_bytes: Mutex<HashMap<vk::PhysicalDevice, Arc<AtomicU64>>>,
}

static VULKAN: std::sync::OnceLock<std::result::Result<Vulkan, String>> =
    std::sync::OnceLock::new();

fn vulkan() -> Result<&'static Vulkan> {
    VULKAN
        .get_or_init(|| unsafe { create_instance() })
        .as_ref()
        .map_err(|message| Error(message.clone()))
}

unsafe fn create_instance() -> std::result::Result<Vulkan, String> {
    unsafe {
        let entry = ash::Entry::load().map_err(|error| format!("加载 Vulkan：{error}"))?;
        let available = entry
            .enumerate_instance_extension_properties(None)
            .map_err(|e| format!("列出实例扩展：{e}"))?;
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
        // MoltenVK 默认按需打开 Metal 的快速数学，除法与开方不再正确舍入；经 VK_EXT_layer_settings
        // 关掉它（与环境变量 MVK_CONFIG_FAST_MATH_ENABLED=0 相同）。
        let never = 0u32.to_le_bytes();
        let mut fast_math = vk::LayerSettingEXT::default()
            .layer_name(c"MoltenVK")
            .setting_name(c"MVK_CONFIG_FAST_MATH_ENABLED")
            .ty(vk::LayerSettingTypeEXT::UINT32)
            .values(&never);
        // ash 的 values 按字节数设置个数，这里是一个 u32。
        fast_math.value_count = 1;
        let settings = [fast_math];
        let mut layer_settings = vk::LayerSettingsCreateInfoEXT::default().settings(&settings);
        let has_settings = has(ash::ext::layer_settings::NAME);
        if has_settings {
            extensions.push(ash::ext::layer_settings::NAME.as_ptr());
        }
        let application = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_3);
        let mut create = vk::InstanceCreateInfo::default()
            .application_info(&application)
            .enabled_extension_names(&extensions)
            .flags(flags);
        if has_settings {
            create = create.push_next(&mut layer_settings);
        }
        let instance = entry
            .create_instance(&create, None)
            .map_err(|e| format!("创建 Vulkan 实例：{e}"))?;
        Ok(Vulkan {
            _entry: entry,
            instance,
            local_bytes: Mutex::new(HashMap::new()),
        })
    }
}

/// 一块 GPU 与它的计算队列。克隆共享同一个设备。
#[derive(Clone)]
pub struct Gpu {
    device: Arc<Device>,
    pipelines: SharedPipelines,
    name: String,
    /// 设备会把乘与加合并成一次舍入的乘加：创建管线前给内核加上 NoContraction。
    exact: bool,
    /// 设备的除法或开方不是正确舍入：创建管线前换成用整数修正的实现。值是加在设备近似值上的
    /// 偏移，除测试外都是 0。
    rounding: Option<i32>,
    /// 浮点精度模式（精确 0-ULP 或近似快速归约）。
    precision: Precision,
    /// 作了上面的改写之后，各种运算与 CPU 逐位相同。
    bit_exact: bool,
    /// 设备显式启用了 Vulkan shaderFloat64，允许含双精度运算的可选内核。
    shader_float64: bool,
    /// 设备支持打包的 4×8 位整数点积（创建设备时已打开）。
    dot_supported: bool,
    /// INT8 内核用整数点积指令的版本：默认在设备有硬件加速时使用，Intel 的设备支持就使用。
    dot: bool,
}

/// 缓冲区放在哪种内存里。
#[derive(Clone, Copy, PartialEq, Eq)]
enum Placement {
    /// 显存。
    Device,
    /// 非本地的主机内存，由 GPU 访问，CPU 不映射。
    Shared,
    /// 主机写、GPU 读。
    Upload,
    /// GPU 写、主机读：尽量用带 CPU 缓存的内存，没有时与 Upload 相同。独立显卡上不带缓存的
    /// 主机可见内存写得快，但 CPU 逐字读很慢。
    Readback,
}

/// [`Gpu::probe`] 的结果：各类运算是否与 CPU 逐位相同。
struct Probe {
    /// 除法与开方。
    rounded: bool,
    /// 乘加与 exp。
    arithmetic: bool,
}

/// GPU 可访问的缓冲区。只有上传和回读暂存区常驻映射。
pub struct Buffer {
    device: Arc<Device>,
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    local_bytes: u64,
    bytes: usize,
    mapped: *mut u8,
}

// 映射的指针只在 &mut self／&self 的方法里使用，与 Vulkan 句柄一样可以跨线程移动。
unsafe impl Send for Buffer {}
unsafe impl Sync for Buffer {}

impl Drop for Buffer {
    fn drop(&mut self) {
        unsafe {
            if !self.mapped.is_null() {
                self.device.device.unmap_memory(self.memory);
            }
            self.device.device.destroy_buffer(self.buffer, None);
            self.device.device.free_memory(self.memory, None);
        }
        if self.local_bytes != 0 {
            self.device
                .local_bytes
                .fetch_sub(self.local_bytes, Ordering::Relaxed);
        }
    }
}

impl Buffer {
    pub fn bytes(&self) -> usize {
        self.bytes
    }

    /// 写入主机可见的缓冲区。GPU 正在使用时不能调用。
    pub fn write(&mut self, offset: usize, data: &[u8]) {
        // SAFETY: `&mut self` 保证无其他 CPU 线程并发访问此缓冲区。
        unsafe { self.write_shared(offset, data) }
    }

    /// 在调用方已保证跨线程与 GPU 独占访问时，写入主机可见缓冲区。
    ///
    /// # Safety
    /// 调用期间不得有其他 CPU 线程并发读写或 GPU 正在访问 `offset..offset + data.len()`。
    pub(crate) unsafe fn write_shared(&self, offset: usize, data: &[u8]) {
        assert!(!self.mapped.is_null(), "只能写主机可见的缓冲区");
        assert!(
            offset
                .checked_add(data.len())
                .is_some_and(|end| end <= self.bytes),
            "写入越界"
        );
        unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr(), self.mapped.add(offset), data.len())
        };
    }

    /// 读取主机可见的缓冲区。GPU 正在使用时不能调用。
    pub fn read(&self, offset: usize, data: &mut [u8]) {
        assert!(!self.mapped.is_null(), "只能读主机可见的缓冲区");
        assert!(
            offset
                .checked_add(data.len())
                .is_some_and(|end| end <= self.bytes),
            "读取越界"
        );
        unsafe {
            std::ptr::copy_nonoverlapping(self.mapped.add(offset), data.as_mut_ptr(), data.len())
        };
    }

    /// 直接把主机可见缓冲区按小端 f32 读入 `dst`，避免中间字节缓冲的分配与二次复制。
    pub fn read_f32(&self, offset: usize, dst: &mut [f32]) {
        let bytes = std::mem::size_of_val(dst);
        assert!(!self.mapped.is_null(), "只能读主机可见的缓冲区");
        assert!(
            offset
                .checked_add(bytes)
                .is_some_and(|end| end <= self.bytes),
            "读取越界"
        );
        #[cfg(target_endian = "little")]
        unsafe {
            std::ptr::copy_nonoverlapping(self.mapped.add(offset), dst.as_mut_ptr().cast(), bytes);
        }
        #[cfg(not(target_endian = "little"))]
        for (index, slot) in dst.iter_mut().enumerate() {
            let mut raw = [0u8; 4];
            self.read(offset + index * 4, &mut raw);
            *slot = f32::from_le_bytes(raw);
        }
    }

    pub(crate) fn raw(&self) -> vk::Buffer {
        self.buffer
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

impl Pipeline {
    pub fn bindings(&self) -> usize {
        self.bindings
    }
}

/// 栅栏已重置并不等于命令已提交。只有提交成功后才有需要等待的工作。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum Flight {
    #[default]
    Idle,
    Fence,
    /// 合并提交的第一条命令没有自己的完成栅栏。正常路径中由第二条命令同步完成，
    /// 仅在等待失败后重试或析构时，才需要通过队列等待，避免借用另一条命令的栅栏。
    Paired,
}

impl Flight {
    fn submit(
        &mut self,
        first: Option<&mut Self>,
        submit: impl FnOnce() -> Result<()>,
    ) -> Result<()> {
        if *self != Self::Idle || first.as_deref().is_some_and(|s| *s != Self::Idle) {
            return Err(Error("命令仍在执行，请先等待上次提交完成".into()));
        }
        submit()?;
        *self = Self::Fence;
        if let Some(first) = first {
            *first = Self::Paired;
        }
        Ok(())
    }

    fn finish(
        &mut self,
        first: Option<&mut Self>,
        wait: impl FnOnce(Self) -> Result<()>,
    ) -> Result<()> {
        if *self != Self::Idle {
            wait(*self)?;
            *self = Self::Idle;
            if let Some(first) = first {
                *first = Self::Idle;
            }
        }
        Ok(())
    }

    fn wait(&mut self, device: &Device, fence: vk::Fence, first: Option<&mut Self>) -> Result<()> {
        self.finish(first, |flight| unsafe {
            match flight {
                Self::Idle => unreachable!(),
                Self::Fence => device.device.wait_for_fences(&[fence], true, u64::MAX),
                Self::Paired => {
                    let _guard = device.submit.lock().unwrap_or_else(|p| p.into_inner());
                    device.device.queue_wait_idle(device.queue)
                }
            }
            .map_err(|e| error("等待 GPU 命令", e))
        })
    }
}

/// 复用的临时计算批次资源：避免 `Context::flush` 每次提交都反复创建销毁命令池、描述符池与栅栏。
pub(crate) struct TransientBatch {
    device: Arc<Device>,
    _pipelines: SharedPipelines,
    pool: vk::CommandPool,
    command: vk::CommandBuffer,
    descriptors: vk::DescriptorPool,
    capacity: usize,
    fence: vk::Fence,
    flight: Flight,
}

impl Drop for TransientBatch {
    fn drop(&mut self) {
        let _ = self.flight.wait(&self.device, self.fence, None);
        unsafe {
            let device = &self.device.device;
            device.destroy_fence(self.fence, None);
            device.destroy_descriptor_pool(self.descriptors, None);
            device.destroy_command_pool(self.pool, None);
        }
    }
}

/// 录制好的一串命令，可以反复提交。引用的缓冲区与管线必须比它活得久。
pub struct Recording {
    device: Arc<Device>,
    _pipelines: SharedPipelines,
    pool: vk::CommandPool,
    command: vk::CommandBuffer,
    descriptors: vk::DescriptorPool,
    fence: vk::Fence,
    /// 录制时没有使用 SIMULTANEOUS_USE。对同一命令的重置、提交和等待须互斥。
    flight: Mutex<Flight>,
    dispatches: usize,
}

impl Drop for Recording {
    fn drop(&mut self) {
        let flight = self.flight.get_mut().unwrap_or_else(|p| p.into_inner());
        let _ = flight.wait(&self.device, self.fence, None);
        unsafe {
            let device = &self.device.device;
            device.destroy_fence(self.fence, None);
            device.destroy_descriptor_pool(self.descriptors, None);
            device.destroy_command_pool(self.pool, None);
        }
    }
}

impl Recording {
    fn lock(&self) -> std::sync::MutexGuard<'_, Flight> {
        self.flight.lock().unwrap_or_else(|p| p.into_inner())
    }

    /// 录制的调度次数。
    pub fn dispatches(&self) -> usize {
        self.dispatches
    }
}

/// [`Gpu::record`] 中的录制器：每次调度之后自动加一道内存屏障。
pub struct Recorder<'a> {
    device: &'a ash::Device,
    command: vk::CommandBuffer,
    descriptors: vk::DescriptorPool,
    dispatches: usize,
    barriers: bool,
    last_pipeline: vk::Pipeline,
}

impl Recorder<'_> {
    /// 用 `buffers` 作为绑定 0..n 调度 groups 个工作组。
    pub fn dispatch(
        &mut self,
        pipeline: &Pipeline,
        buffers: &[&Buffer],
        groups: [u32; 3],
    ) -> Result<()> {
        assert_eq!(
            buffers.len(),
            pipeline.bindings,
            "缓冲区个数与管线的绑定数不同"
        );
        assert!(
            buffers.len() <= MAX_BINDINGS as usize,
            "绑定数超出 MAX_BINDINGS"
        );
        unsafe {
            let set_layouts = [pipeline.set_layout];
            let set = self
                .device
                .allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(self.descriptors)
                        .set_layouts(&set_layouts),
                )
                .map_err(|e| error("分配描述符集", e))?[0];
            let mut infos = [vk::DescriptorBufferInfo::default(); MAX_BINDINGS as usize];
            for (slot, buffer) in infos.iter_mut().zip(buffers) {
                *slot = vk::DescriptorBufferInfo::default()
                    .buffer(buffer.buffer)
                    .range(vk::WHOLE_SIZE);
            }
            let mut writes = [vk::WriteDescriptorSet::default(); MAX_BINDINGS as usize];
            for binding in 0..buffers.len() {
                writes[binding] = vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(binding as u32)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(std::slice::from_ref(&infos[binding]));
            }
            self.device
                .update_descriptor_sets(&writes[..buffers.len()], &[]);
            if self.last_pipeline != pipeline.pipeline {
                self.device.cmd_bind_pipeline(
                    self.command,
                    vk::PipelineBindPoint::COMPUTE,
                    pipeline.pipeline,
                );
                self.last_pipeline = pipeline.pipeline;
            }
            self.device.cmd_bind_descriptor_sets(
                self.command,
                vk::PipelineBindPoint::COMPUTE,
                pipeline.layout,
                0,
                &[set],
                &[],
            );
            self.device
                .cmd_dispatch(self.command, groups[0], groups[1], groups[2]);
            if self.barriers {
                self.barrier(Access::COMPUTE, Access::COMPUTE);
            }
        }
        self.dispatches += 1;
        Ok(())
    }

    /// 显式插入一道计算阶段内存屏障（配合 [`dispatch_unordered`] 按数据依赖按需同步）。
    pub(crate) fn compute_barrier(&self) {
        self.barrier(Access::COMPUTE, Access::COMPUTE);
    }

    /// 与 [`Recorder::dispatch`] 相同，但之后不加内存屏障（只用于测量）。
    pub fn dispatch_unordered(
        &mut self,
        pipeline: &Pipeline,
        buffers: &[&Buffer],
        groups: [u32; 3],
    ) -> Result<()> {
        let barrier = std::mem::replace(&mut self.barriers, false);
        let result = self.dispatch(pipeline, buffers, groups);
        self.barriers = barrier;
        result
    }

    /// 复制 `bytes` 字节。
    pub fn copy(&mut self, source: &Buffer, target: &Buffer, bytes: usize) {
        self.copy_region(source, 0, target, 0, bytes);
    }

    /// 从 source 的第 source_offset 字节起复制 `bytes` 字节到 target 的第 target_offset 字节。
    pub fn copy_region(
        &mut self,
        source: &Buffer,
        source_offset: usize,
        target: &Buffer,
        target_offset: usize,
        bytes: usize,
    ) {
        assert!(
            source_offset
                .checked_add(bytes)
                .is_some_and(|end| end <= source.bytes)
                && target_offset
                    .checked_add(bytes)
                    .is_some_and(|end| end <= target.bytes),
            "缓冲区复制越界"
        );
        self.barrier(Access::COMPUTE, Access::TRANSFER);
        unsafe {
            self.device.cmd_copy_buffer(
                self.command,
                source.buffer,
                target.buffer,
                &[vk::BufferCopy::default()
                    .src_offset(source_offset as u64)
                    .dst_offset(target_offset as u64)
                    .size(bytes as u64)],
            );
        }
        self.barrier(Access::TRANSFER, Access::COMPUTE.and(Access::TRANSFER));
    }

    /// Copy disjoint destination regions in one command. Either buffer can be
    /// a previous transfer's destination or a compute shader's output.
    pub(crate) fn copy_regions(
        &mut self,
        source: &Buffer,
        target: &Buffer,
        regions: &[vk::BufferCopy],
    ) {
        self.barrier(Access::COMPUTE.and(Access::TRANSFER), Access::TRANSFER);
        // All byte ranges are checked against both logical lengths before enqueue.
        unsafe {
            self.device
                .cmd_copy_buffer(self.command, source.buffer, target.buffer, regions);
        }
        self.barrier(Access::TRANSFER, Access::COMPUTE.and(Access::TRANSFER));
    }

    fn barrier(&self, before: Access, after: Access) {
        barrier(self.device, self.command, before, after);
    }
}

/// 内存屏障：`before` 的写入对 `after` 的读写可见。调度之间只同步计算阶段，复制与主机访问
/// 只在用到的地方同步，驱动不必每次都刷新主机可见的缓存。
fn barrier(device: &ash::Device, command: vk::CommandBuffer, before: Access, after: Access) {
    let barrier = vk::MemoryBarrier::default()
        .src_access_mask(before.writes)
        .dst_access_mask(after.reads | after.writes);
    unsafe {
        device.cmd_pipeline_barrier(
            command,
            before.stages,
            after.stages,
            vk::DependencyFlags::empty(),
            &[barrier],
            &[],
            &[],
        );
    }
}

/// 命令缓冲的末尾：所有写入对主机与之后提交的命令可见。
fn release(device: &ash::Device, command: vk::CommandBuffer) {
    let written = Access::COMPUTE.and(Access::TRANSFER);
    barrier(device, command, written, written.and(Access::HOST));
}

/// 屏障一侧的阶段与访问方式。
#[derive(Clone, Copy)]
struct Access {
    stages: vk::PipelineStageFlags,
    reads: vk::AccessFlags,
    writes: vk::AccessFlags,
}

impl Access {
    const COMPUTE: Access = Access {
        stages: vk::PipelineStageFlags::COMPUTE_SHADER,
        reads: vk::AccessFlags::SHADER_READ,
        writes: vk::AccessFlags::SHADER_WRITE,
    };
    const TRANSFER: Access = Access {
        stages: vk::PipelineStageFlags::TRANSFER,
        reads: vk::AccessFlags::TRANSFER_READ,
        writes: vk::AccessFlags::TRANSFER_WRITE,
    };
    /// 主机只读结果；主机的写入在提交时自动对设备可见。
    const HOST: Access = Access {
        stages: vk::PipelineStageFlags::HOST,
        reads: vk::AccessFlags::HOST_READ,
        writes: vk::AccessFlags::empty(),
    };

    fn and(self, other: Access) -> Access {
        Access {
            stages: self.stages | other.stages,
            reads: self.reads | other.reads,
            writes: self.writes | other.writes,
        }
    }
}

/// Intel 的 PCI 厂商编号。UHD 630 没有报告硬件加速，但用浮点乘加的 GEMM 极慢（256 个 token 的 prefill
/// 触发 GPU 超时），用整数点积的版本可以正常运行，所以 Intel 的设备只要支持就使用。
const INTEL: u32 = 0x8086;

/// 每个描述符集最多的绑定数。
const MAX_BINDINGS: u32 = 8;

fn upload_end(offset: usize, len: usize) -> Result<usize> {
    len.max(16)
        .checked_next_multiple_of(16)
        .and_then(|bytes| offset.checked_add(bytes))
        .ok_or_else(|| Error("批量上传暂存区大小溢出".into()))
}

fn shared_type(ty: &vk::MemoryType, heap: &vk::MemoryHeap) -> bool {
    let coherent = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
    ty.property_flags.contains(coherent)
        && !ty
            .property_flags
            .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
        && !heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL)
}

/// A heap with several mappable memory types is still a single capacity.
pub(crate) fn memory_heap_sizes(properties: &vk::PhysicalDeviceMemoryProperties) -> (usize, usize) {
    let types = &properties.memory_types[..properties.memory_type_count as usize];
    let heaps = &properties.memory_heaps[..properties.memory_heap_count as usize];
    let (mut local, mut shared) = (0usize, 0usize);
    for (index, heap) in heaps.iter().enumerate() {
        let bytes = usize::try_from(heap.size).unwrap_or(usize::MAX);
        if heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL) {
            local = local.saturating_add(bytes);
        } else if types
            .iter()
            .any(|ty| ty.heap_index as usize == index && shared_type(ty, heap))
        {
            shared = shared.saturating_add(bytes);
        }
    }
    (local, shared)
}

impl Gpu {
    /// 加载 Vulkan 并打开一块 GPU。macOS 上需要 MoltenVK 与 Vulkan loader（见 docs/gpu.md）。
    /// 等同于 [`Precision::Exact`] 的 [`Gpu::with_precision`]。
    pub fn new(preference: Preference) -> Result<Gpu> {
        Gpu::with_precision(preference, Precision::Exact)
    }

    /// 打开一块 GPU，并指定对浮点结果的要求。
    pub fn with_precision(preference: Preference, precision: Precision) -> Result<Gpu> {
        unsafe {
            let vulkan = vulkan()?;
            let instance = &vulkan.instance;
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
                return Err(Error("没有可用的 GPU".into()));
            };
            let properties = instance.get_physical_device_properties(physical);
            let name = CStr::from_ptr(properties.device_name.as_ptr())
                .to_string_lossy()
                .into_owned();
            let queue_families = instance.get_physical_device_queue_family_properties(physical);
            let Some(family) = queue_families
                .iter()
                .position(|family| family.queue_flags.contains(vk::QueueFlags::COMPUTE))
            else {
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
            // attention 内核的下标计算用到 64 位整数（Int64 能力）；整数点积是 Vulkan 1.3 的特性，
            // 有没有硬件加速另由属性报告。
            let (mut dot_supported, mut dot_accelerated) = (false, false);
            if properties.api_version >= vk::API_VERSION_1_3 {
                let mut features = vk::PhysicalDeviceVulkan13Features::default();
                let mut query = vk::PhysicalDeviceFeatures2::default().push_next(&mut features);
                instance.get_physical_device_features2(physical, &mut query);
                dot_supported = features.shader_integer_dot_product == vk::TRUE;
                let mut limits = vk::PhysicalDeviceVulkan13Properties::default();
                let mut query = vk::PhysicalDeviceProperties2::default().push_next(&mut limits);
                instance.get_physical_device_properties2(physical, &mut query);
                dot_accelerated = dot_supported
                    && (limits.integer_dot_product4x8_bit_packed_signed_accelerated == vk::TRUE
                        || properties.vendor_id == INTEL);
            }
            let shader_float64 = query.features.shader_float64 == vk::TRUE;
            let core = vk::PhysicalDeviceFeatures::default()
                .shader_int64(query.features.shader_int64 == vk::TRUE)
                .shader_float64(shader_float64);
            let mut features = vk::PhysicalDeviceVulkan12Features::default()
                .shader_int8(supported.shader_int8 == vk::TRUE)
                .storage_buffer8_bit_access(supported.storage_buffer8_bit_access == vk::TRUE);
            let mut features13 = vk::PhysicalDeviceVulkan13Features::default()
                .shader_integer_dot_product(dot_supported);
            let priorities = [1.0];
            let queues = [vk::DeviceQueueCreateInfo::default()
                .queue_family_index(family)
                .queue_priorities(&priorities)];
            let mut create = vk::DeviceCreateInfo::default()
                .queue_create_infos(&queues)
                .enabled_extension_names(&enabled)
                .enabled_features(&core)
                .push_next(&mut features);
            // 不支持 Vulkan 1.3 的设备不认识这个结构。
            if dot_supported {
                create = create.push_next(&mut features13);
            }
            let device = instance
                .create_device(physical, &create, None)
                .map_err(|e| error("创建逻辑设备", e))?;
            let queue = device.get_device_queue(family, 0);
            let pipeline_cache = device
                .create_pipeline_cache(&vk::PipelineCacheCreateInfo::default(), None)
                .unwrap_or(vk::PipelineCache::null());
            let transfer_pool = device
                .create_command_pool(
                    &vk::CommandPoolCreateInfo::default()
                        .queue_family_index(family)
                        .flags(vk::CommandPoolCreateFlags::TRANSIENT),
                    None,
                )
                .map_err(|e| {
                    if pipeline_cache != vk::PipelineCache::null() {
                        device.destroy_pipeline_cache(pipeline_cache, None);
                    }
                    device.destroy_device(None);
                    error("创建传输命令池", e)
                })?;
            let transfer_command = device
                .allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(transfer_pool)
                        .command_buffer_count(1),
                )
                .map_err(|e| {
                    device.destroy_command_pool(transfer_pool, None);
                    if pipeline_cache != vk::PipelineCache::null() {
                        device.destroy_pipeline_cache(pipeline_cache, None);
                    }
                    device.destroy_device(None);
                    error("分配传输命令缓冲", e)
                })?[0];
            let transfer_fence = device
                .create_fence(&vk::FenceCreateInfo::default(), None)
                .map_err(|e| {
                    device.destroy_command_pool(transfer_pool, None);
                    if pipeline_cache != vk::PipelineCache::null() {
                        device.destroy_pipeline_cache(pipeline_cache, None);
                    }
                    device.destroy_device(None);
                    error("创建传输栅栏", e)
                })?;
            let mut gpu = Gpu {
                device: Arc::new(Device {
                    memory_properties: instance.get_physical_device_memory_properties(physical),
                    local_bytes: vulkan
                        .local_bytes
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .entry(physical)
                        .or_default()
                        .clone(),
                    device,
                    queue,
                    family,
                    max_storage_buffer_range: properties.limits.max_storage_buffer_range,
                    pipeline_cache,
                    transfer: Mutex::new(Transfer {
                        pool: transfer_pool,
                        command: transfer_command,
                        fence: transfer_fence,
                    }),
                    submit: Mutex::new(()),
                }),
                pipelines: Arc::new(Mutex::new(HashMap::new())),
                name,
                exact: false,
                rounding: None,
                precision,
                bit_exact: false,
                shader_float64,
                dot_supported,
                dot: dot_accelerated,
            };
            let mut probe = gpu.probe()?;
            if precision == Precision::Exact && !(probe.rounded && probe.arithmetic) {
                gpu.exact = !probe.arithmetic;
                gpu.rounding = (!probe.rounded).then_some(0);
                probe = gpu.probe()?;
                if !probe.rounded {
                    return Err(Error(format!(
                        "{} 的除法或开方用整数修正后仍不是正确舍入，无法与 CPU 逐位相同。已验证的平台见 \
                         docs/gpu.md；可以接受近似结果时用 Gpu::with_precision 的 Precision::Approximate\
                         （llm 示例的 --approximate）",
                        gpu.name
                    )));
                }
            }
            gpu.bit_exact = probe.rounded && probe.arithmetic;
            Ok(gpu)
        }
    }

    /// 在设备上核对浮点运算（用当前的改写设置）：除法与开方是否正确舍入，乘加（a × b + a）与
    /// nncoss-llm 的 exp 是否与 CPU 逐位相同。
    fn probe(&self) -> Result<Probe> {
        let mut state = 0x2545_f491_4f6c_dd1du64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            ((state >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 8.0
        };
        let count = 4096usize;
        let a: Vec<f32> = (0..count).map(|_| next()).collect();
        let b: Vec<f32> = (0..count).map(|_| next() + 9.0).collect();
        let buffers = [
            self.upload(bytes_of(&a))?,
            self.upload(bytes_of(&b))?,
            self.buffer(count * 12 * 4)?,
            self.upload(bytes_of(&[count as u32]))?,
        ];
        let pipeline = self.pipeline(crate::PROBE_MATH)?;
        let references: Vec<&Buffer> = buffers.iter().collect();
        self.dispatch(
            &pipeline,
            &references,
            [(count as u32).div_ceil(64), 1, 1],
            1,
        )?;
        let out = floats(&self.download(&buffers[2])?);
        let (mut rounded, mut arithmetic) = (true, true);
        for index in 0..count {
            let (x, y) = (a[index], b[index]);
            let at = |slot: usize| out[index * 12 + slot].to_bits();
            rounded &= at(0) == (x / y).to_bits() && at(1) == x.abs().sqrt().to_bits();
            // 分子是常量的除法，驱动可能另外优化。
            rounded &= at(2) == (1.0 / x).to_bits() && at(9) == (127.0 / x).to_bits();
            arithmetic &= at(10) == (x * y + x).to_bits();
            arithmetic &= at(3) == nncoss_core::math::exp(x).to_bits();
        }
        Ok(Probe {
            rounded,
            arithmetic,
        })
    }

    /// 打开设备时请求的浮点精度模式（`Precision::Exact` 或 `Precision::Approximate`）。
    pub fn precision(&self) -> Precision {
        self.precision
    }

    /// 结果是否与 CPU 逐位相同：除法、开方正确舍入，乘加与 exp 也相同（必要时作了改写）。
    /// 不相同的设备上，以及 [`Precision::Approximate`] 下，结果只是接近。
    pub fn bit_exact(&self) -> bool {
        self.bit_exact
    }

    /// 是否给内核加了 NoContraction（设备会合并乘加时）。
    pub fn exact(&self) -> bool {
        self.exact
    }

    /// 是否把内核中的除法与开方换成了用整数修正的实现（设备自己的不是正确舍入时）。
    pub fn corrects_rounding(&self) -> bool {
        self.rounding.is_some()
    }

    /// 当前逻辑设备是否支持着色器中的 f64 算术。
    pub fn float64(&self) -> bool {
        self.shader_float64
    }

    /// INT8 内核是否用整数点积指令。默认在设备报告有硬件加速时使用（Intel 的设备支持就使用），
    /// 结果与不用时逐位相同。
    pub fn integer_dot(&self) -> bool {
        self.dot
    }

    /// 打开或关闭整数点积指令，影响之后创建的 [`crate::GpuModel`]。设备不支持时不能打开；
    /// 返回设置之后的状态。
    pub fn set_integer_dot(&mut self, enabled: bool) -> bool {
        self.dot = enabled && self.dot_supported;
        self.dot
    }

    /// 测试用：不论设备是否需要都修正除法与开方，并给设备的近似值加上 `estimate_offset` 个 ULP，
    /// 模拟误差更大的设备。
    #[doc(hidden)]
    pub fn force_corrected_rounding(&mut self, estimate_offset: i32) {
        self.rounding = Some(estimate_offset);
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub(crate) fn max_storage_buffer_range(&self) -> usize {
        self.device.max_storage_buffer_range as usize
    }

    pub(crate) fn memory_heaps(&self) -> (usize, usize) {
        memory_heap_sizes(&self.device.memory_properties)
    }

    pub(crate) fn device_allocated_bytes(&self) -> usize {
        usize::try_from(self.device.local_bytes.load(Ordering::Relaxed)).unwrap_or(usize::MAX)
    }

    pub(crate) fn shared_buffer(&self, bytes: usize) -> Result<Buffer> {
        if bytes == 0 || bytes > self.memory_heaps().1 {
            return Err(Error("没有足够的非本地主机可见一致内存".into()));
        }
        self.allocate(bytes, Placement::Shared)
    }

    fn allocate(&self, bytes: usize, placement: Placement) -> Result<Buffer> {
        unsafe {
            let device = &self.device.device;
            let usage = vk::BufferUsageFlags::STORAGE_BUFFER
                | vk::BufferUsageFlags::TRANSFER_SRC
                | vk::BufferUsageFlags::TRANSFER_DST;
            let buffer_size = if placement == Placement::Shared {
                bytes
            } else {
                bytes.max(16)
            };
            let buffer = device
                .create_buffer(
                    &vk::BufferCreateInfo::default()
                        .size(buffer_size as u64)
                        .usage(usage),
                    None,
                )
                .map_err(|e| error("创建缓冲区", e))?;
            let requirements = device.get_buffer_memory_requirements(buffer);
            let memory_properties = &self.device.memory_properties;
            let coherent =
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
            let find = |wanted: vk::MemoryPropertyFlags| {
                (0..memory_properties.memory_type_count).find(|index| {
                    requirements.memory_type_bits & (1 << index) != 0
                        && memory_properties.memory_types[*index as usize]
                            .property_flags
                            .contains(wanted)
                })
            };
            let nonlocal = || {
                (0..memory_properties.memory_type_count).find(|&index| {
                    let ty = &memory_properties.memory_types[index as usize];
                    let heap = &memory_properties.memory_heaps[ty.heap_index as usize];
                    requirements.memory_type_bits & (1 << index) != 0
                        && requirements.size <= heap.size
                        && shared_type(ty, heap)
                })
            };
            let index = match placement {
                Placement::Device => find(vk::MemoryPropertyFlags::DEVICE_LOCAL),
                Placement::Shared => nonlocal(),
                // Staging buffers mirror a device allocation. Do not consume
                // the same local heap twice on a resizable-BAR adapter.
                Placement::Upload => nonlocal().or_else(|| find(coherent)),
                Placement::Readback => {
                    find(coherent | vk::MemoryPropertyFlags::HOST_CACHED).or_else(|| find(coherent))
                }
            };
            let Some(index) = index else {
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
            // Charge the actual allocation, including alignment and any mapped
            // staging memory backed by a device-local heap. The Buffer guard
            // also reverses this on a subsequent bind/map error.
            let heap = memory_properties.memory_types[index as usize].heap_index;
            let local_bytes = if memory_properties.memory_heaps[heap as usize]
                .flags
                .contains(vk::MemoryHeapFlags::DEVICE_LOCAL)
            {
                self.device
                    .local_bytes
                    .fetch_add(requirements.size, Ordering::Relaxed);
                requirements.size
            } else {
                0
            };
            let mut result = Buffer {
                device: self.device.clone(),
                buffer,
                memory,
                local_bytes,
                bytes,
                mapped: std::ptr::null_mut(),
            };
            device
                .bind_buffer_memory(buffer, memory, 0)
                .map_err(|e| error("绑定显存", e))?;
            if matches!(placement, Placement::Upload | Placement::Readback) {
                result.mapped = device
                    .map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())
                    .map_err(|e| error("映射内存", e))?
                    .cast();
            }
            Ok(result)
        }
    }

    /// 在显存中分配 `bytes` 字节（内容未定义）。
    pub fn buffer(&self, bytes: usize) -> Result<Buffer> {
        self.allocate(bytes, Placement::Device)
    }

    /// 分配主机可见、常驻映射的缓冲区，用 [`Buffer::write`]／[`Buffer::read`] 访问。
    pub fn host_buffer(&self, bytes: usize) -> Result<Buffer> {
        self.allocate(bytes, Placement::Upload)
    }

    /// 与 [`Gpu::host_buffer`] 相同，但用于主机读取 GPU 的结果：尽量用带 CPU 缓存的内存。
    pub fn readback_buffer(&self, bytes: usize) -> Result<Buffer> {
        self.allocate(bytes, Placement::Readback)
    }

    /// 在显存中分配 `bytes` 字节并清零。
    pub fn zeroed(&self, bytes: usize) -> Result<Buffer> {
        let buffer = self.buffer(bytes)?;
        self.submit(|command| unsafe {
            self.device
                .device
                .cmd_fill_buffer(command, buffer.buffer, 0, vk::WHOLE_SIZE, 0);
        })?;
        Ok(buffer)
    }

    /// 批量分配并在单次命令提交内清零多块显存缓冲，避免大量串行栅栏等待（WDDM 每次提交约 0.4 ms）。
    pub fn zeroed_many(&self, sizes: &[usize]) -> Result<Vec<Buffer>> {
        if sizes.is_empty() {
            return Ok(Vec::new());
        }
        let mut buffers = Vec::with_capacity(sizes.len());
        for &bytes in sizes {
            buffers.push(self.buffer(bytes)?);
        }
        self.submit(|command| unsafe {
            for buffer in &buffers {
                self.device
                    .device
                    .cmd_fill_buffer(command, buffer.buffer, 0, vk::WHOLE_SIZE, 0);
            }
        })?;
        Ok(buffers)
    }

    /// 经暂存区把数据复制到显存。
    pub fn upload(&self, data: &[u8]) -> Result<Buffer> {
        let target = self.buffer(data.len())?;
        let mut staging = self.host_buffer(data.len())?;
        staging.write(0, data);
        self.copy(&staging, &target, data.len())?;
        Ok(target)
    }

    /// 经单次暂存区与单次队列提交批量上传多块数据（例如参数常量缓冲），消除上百次往返栅栏等待。
    pub fn upload_many(&self, slices: &[&[u8]]) -> Result<Vec<Buffer>> {
        if slices.is_empty() {
            return Ok(Vec::new());
        }
        let mut targets = Vec::with_capacity(slices.len());
        let mut offsets = Vec::with_capacity(slices.len());
        let mut total = 0usize;
        for slice in slices {
            offsets.push(total);
            total = upload_end(total, slice.len())?;
            targets.push(self.buffer(slice.len())?);
        }
        let mut staging = self.host_buffer(total.max(16))?;
        for (slice, &offset) in slices.iter().zip(&offsets) {
            if !slice.is_empty() {
                staging.write(offset, slice);
            }
        }
        self.submit(|command| unsafe {
            for ((slice, &offset), target) in slices.iter().zip(&offsets).zip(&targets) {
                if !slice.is_empty() {
                    self.device.device.cmd_copy_buffer(
                        command,
                        staging.buffer,
                        target.buffer,
                        &[vk::BufferCopy::default()
                            .src_offset(offset as u64)
                            .size(slice.len() as u64)],
                    );
                }
            }
        })?;
        Ok(targets)
    }

    /// 经单次暂存区与单次队列提交成对上传两块权重缓冲（如 codes+descales 或 nibbles+meta），减半上传往返。
    pub fn upload_pair(&self, a: &[u8], b: &[u8]) -> Result<(Buffer, Buffer)> {
        let target_a = self.buffer(a.len())?;
        let target_b = self.buffer(b.len())?;
        let off_b = a.len().next_multiple_of(16);
        let total = off_b
            .checked_add(b.len())
            .ok_or_else(|| Error("成对上传暂存区大小溢出".into()))?;
        let mut staging = self.host_buffer(total)?;
        if !a.is_empty() {
            staging.write(0, a);
        }
        if !b.is_empty() {
            staging.write(off_b, b);
        }
        self.submit(|command| unsafe {
            if !a.is_empty() {
                self.device.device.cmd_copy_buffer(
                    command,
                    staging.buffer,
                    target_a.buffer,
                    &[vk::BufferCopy::default().size(a.len() as u64)],
                );
            }
            if !b.is_empty() {
                self.device.device.cmd_copy_buffer(
                    command,
                    staging.buffer,
                    target_b.buffer,
                    &[vk::BufferCopy::default()
                        .src_offset(off_b as u64)
                        .size(b.len() as u64)],
                );
            }
        })?;
        Ok((target_a, target_b))
    }

    /// 经暂存区把显存中的数据读回主机。
    pub fn download(&self, source: &Buffer) -> Result<Vec<u8>> {
        let staging = self.readback_buffer(source.bytes)?;
        self.copy(source, &staging, source.bytes)?;
        let mut data = vec![0; source.bytes];
        staging.read(0, &mut data);
        Ok(data)
    }

    /// 录制并提交一段命令，复用设备上的传输命令池与栅栏，返回从提交到完成的秒数。
    fn submit(&self, record: impl FnOnce(vk::CommandBuffer)) -> Result<f64> {
        let transfer = self
            .device
            .transfer
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        unsafe {
            let device = &self.device.device;
            device
                .reset_command_pool(transfer.pool, vk::CommandPoolResetFlags::empty())
                .map_err(|e| error("重置命令池", e))?;
            device
                .reset_fences(&[transfer.fence])
                .map_err(|e| error("重置栅栏", e))?;
            device
                .begin_command_buffer(
                    transfer.command,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .map_err(|e| error("开始录制", e))?;
            record(transfer.command);
            release(device, transfer.command);
            device
                .end_command_buffer(transfer.command)
                .map_err(|e| error("结束录制", e))?;
            let started = Instant::now();
            self.device
                .submit(&[transfer.command], transfer.fence)
                .and_then(|_| device.wait_for_fences(&[transfer.fence], true, u64::MAX))
                .map_err(|e| error("提交并等待", e))?;
            Ok(started.elapsed().as_secs_f64())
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

    /// 从设备缓存获取计算管线（首次按需编译，多模型／通用层共享同一份管线）。
    pub fn cached_pipeline(&self, kernel: Kernel) -> Result<Arc<Pipeline>> {
        let key = PipelineKey {
            entry: kernel.entry,
            exact: self.exact,
            rounding: self.rounding,
        };
        if let Some(pipeline) = self
            .pipelines
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&key)
        {
            return Ok(Arc::clone(pipeline));
        }
        let pipeline = Arc::new(self.pipeline(kernel)?);
        let mut cache = self.pipelines.lock().unwrap_or_else(|e| e.into_inner());
        Ok(Arc::clone(cache.entry(key).or_insert(pipeline)))
    }

    /// 同一块物理／逻辑设备的句柄指针（供上层核对缓存是否属于同一设备）。
    pub fn device_id(&self) -> usize {
        Arc::as_ptr(&self.device) as usize
    }

    /// 为内核创建计算管线，绑定 0..kernel.bindings 都是存储缓冲区。
    pub fn pipeline(&self, kernel: Kernel) -> Result<Pipeline> {
        unsafe {
            let device = &self.device.device;
            let mut words: Vec<u32> = kernel
                .spirv
                .as_chunks::<4>()
                .0
                .iter()
                .map(|chunk| u32::from_le_bytes(*chunk))
                .collect();
            if let Some(offset) = self.rounding {
                words = nncoss_gpuc::correct_rounding(&words, offset).map_err(Error)?;
            }
            if self.exact {
                words = nncoss_gpuc::forbid_contraction(&words).map_err(Error)?;
            }
            let module = device
                .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)
                .map_err(|e| error("创建着色器模块", e))?;
            let descriptor_bindings: Vec<_> = (0..kernel.bindings as u32)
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
                    self.device.pipeline_cache,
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
                bindings: kernel.bindings,
            })
        }
    }

    /// 录制一串命令（最多 `capacity` 次调度），之后用 [`Gpu::run`] 反复提交。
    pub fn record(
        &self,
        capacity: usize,
        record: impl FnOnce(&mut Recorder<'_>) -> Result<()>,
    ) -> Result<Recording> {
        unsafe {
            let device = &self.device.device;
            let pool = device
                .create_command_pool(
                    &vk::CommandPoolCreateInfo::default().queue_family_index(self.device.family),
                    None,
                )
                .map_err(|e| error("创建命令池", e))?;
            let sizes = [vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(capacity.max(1) as u32 * MAX_BINDINGS)];
            let descriptors = match device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(capacity.max(1) as u32)
                    .pool_sizes(&sizes),
                None,
            ) {
                Ok(descriptors) => descriptors,
                Err(e) => {
                    device.destroy_command_pool(pool, None);
                    return Err(error("创建描述符池", e));
                }
            };
            let fence = device
                .create_fence(
                    &vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED),
                    None,
                )
                .map_err(|e| error("创建栅栏", e));
            let fence = match fence {
                Ok(fence) => fence,
                Err(e) => {
                    device.destroy_descriptor_pool(descriptors, None);
                    device.destroy_command_pool(pool, None);
                    return Err(e);
                }
            };
            let mut recording = Recording {
                device: self.device.clone(),
                _pipelines: self.pipelines.clone(),
                pool,
                command: vk::CommandBuffer::null(),
                descriptors,
                fence,
                flight: Mutex::new(Flight::Idle),
                dispatches: 0,
            };
            recording.command = device
                .allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(pool)
                        .command_buffer_count(1),
                )
                .map_err(|e| error("分配命令缓冲", e))?[0];
            device
                .begin_command_buffer(recording.command, &vk::CommandBufferBeginInfo::default())
                .map_err(|e| error("开始录制", e))?;
            let mut recorder = Recorder {
                device,
                command: recording.command,
                descriptors,
                dispatches: 0,
                barriers: true,
                last_pipeline: vk::Pipeline::null(),
            };
            record(&mut recorder)?;
            release(device, recording.command);
            recording.dispatches = recorder.dispatches;
            device
                .end_command_buffer(recording.command)
                .map_err(|e| error("结束录制", e))?;
            Ok(recording)
        }
    }

    /// 复用持久命令池、描述符池与栅栏录制并同步执行一批动态命令（专供 `nn::Context::flush` 消除每帧创建销毁开销）。
    pub(crate) fn run_transient(
        &self,
        slot: &mut Option<TransientBatch>,
        capacity: usize,
        record: impl FnOnce(&mut Recorder<'_>) -> Result<()>,
    ) -> Result<()> {
        let wanted = capacity.max(64).next_power_of_two();
        unsafe {
            let device = &self.device.device;
            if slot.is_none() {
                let pool = device
                    .create_command_pool(
                        &vk::CommandPoolCreateInfo::default()
                            .queue_family_index(self.device.family)
                            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                        None,
                    )
                    .map_err(|e| error("创建复用命令池", e))?;
                let sizes = [vk::DescriptorPoolSize::default()
                    .ty(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(wanted as u32 * MAX_BINDINGS)];
                let descriptors = match device.create_descriptor_pool(
                    &vk::DescriptorPoolCreateInfo::default()
                        .max_sets(wanted as u32)
                        .pool_sizes(&sizes),
                    None,
                ) {
                    Ok(descriptors) => descriptors,
                    Err(e) => {
                        device.destroy_command_pool(pool, None);
                        return Err(error("创建复用描述符池", e));
                    }
                };
                let fence = match device.create_fence(
                    &vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED),
                    None,
                ) {
                    Ok(fence) => fence,
                    Err(e) => {
                        device.destroy_descriptor_pool(descriptors, None);
                        device.destroy_command_pool(pool, None);
                        return Err(error("创建复用栅栏", e));
                    }
                };
                let command = match device.allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(pool)
                        .command_buffer_count(1),
                ) {
                    Ok(cmds) => cmds[0],
                    Err(e) => {
                        device.destroy_fence(fence, None);
                        device.destroy_descriptor_pool(descriptors, None);
                        device.destroy_command_pool(pool, None);
                        return Err(error("分配复用命令缓冲", e));
                    }
                };
                *slot = Some(TransientBatch {
                    device: self.device.clone(),
                    _pipelines: self.pipelines.clone(),
                    pool,
                    command,
                    descriptors,
                    capacity: wanted,
                    fence,
                    flight: Flight::Idle,
                });
            }
            let batch = slot.as_mut().expect("TransientBatch 已初始化");
            if capacity > batch.capacity {
                let sizes = [vk::DescriptorPoolSize::default()
                    .ty(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(wanted as u32 * MAX_BINDINGS)];
                let new_pool = device
                    .create_descriptor_pool(
                        &vk::DescriptorPoolCreateInfo::default()
                            .max_sets(wanted as u32)
                            .pool_sizes(&sizes),
                        None,
                    )
                    .map_err(|e| error("扩容描述符池", e))?;
                device.destroy_descriptor_pool(batch.descriptors, None);
                batch.descriptors = new_pool;
                batch.capacity = wanted;
            } else {
                device
                    .reset_descriptor_pool(batch.descriptors, vk::DescriptorPoolResetFlags::empty())
                    .map_err(|e| error("重置描述符池", e))?;
            }
            device
                .reset_command_buffer(batch.command, vk::CommandBufferResetFlags::empty())
                .map_err(|e| error("重置命令缓冲", e))?;
            device
                .begin_command_buffer(
                    batch.command,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .map_err(|e| error("开始复用录制", e))?;
            let mut recorder = Recorder {
                device,
                command: batch.command,
                descriptors: batch.descriptors,
                dispatches: 0,
                barriers: true,
                last_pipeline: vk::Pipeline::null(),
            };
            if let Err(err) = record(&mut recorder) {
                *slot = None;
                return Err(err);
            }
            release(device, batch.command);
            if let Err(e) = device.end_command_buffer(batch.command) {
                *slot = None;
                return Err(error("结束复用录制", e));
            }
            let result = batch
                .flight
                .submit(None, || self.submit_commands(&[batch.command], batch.fence))
                .and_then(|()| batch.flight.wait(&self.device, batch.fence, None));
            if result.is_err() {
                // 提交失败时不等待未触发的栅栏。等待失败时由批次析构重试。
                *slot = None;
            }
            result
        }
    }

    /// 非阻塞提交录制好的命令缓冲，供调用方在 GPU 执行期间并行推进 CPU 计算，随后调用 [`Gpu::wait`]。
    pub fn submit_async(&self, recording: &Recording) -> Result<()> {
        self.lock_recording(recording)?.submit(None, || {
            self.submit_commands(&[recording.command], recording.fence)
        })
    }

    fn lock_recording<'a>(
        &self,
        recording: &'a Recording,
    ) -> Result<std::sync::MutexGuard<'a, Flight>> {
        if !Arc::ptr_eq(&self.device, &recording.device) {
            return Err(Error("录制命令属于另一台设备".into()));
        }
        Ok(recording.lock())
    }

    fn submit_commands(&self, commands: &[vk::CommandBuffer], fence: vk::Fence) -> Result<()> {
        unsafe {
            let device = &self.device.device;
            device
                .reset_fences(&[fence])
                .map_err(|e| error("重置栅栏", e))?;
            self.device
                .submit(commands, fence)
                .map_err(|e| error("提交命令", e))
        }
    }

    /// 同一会话的两个已录制命令按顺序在一个队列提交中执行。第一段末尾的
    /// `release` 已包含计算和传输屏障，第二段可直接使用其输出；一次栅栏等待覆盖两段。
    pub(crate) fn run_pair(&self, first: &Recording, last: &Recording) -> Result<()> {
        // 按固定地址顺序取得两把锁，直至等待结束，避免反向提交死锁及另一线程复用第一段。
        let (mut first_flight, mut last_flight) = match std::ptr::from_ref(first)
            .cmp(&std::ptr::from_ref(last))
        {
            std::cmp::Ordering::Less => (self.lock_recording(first)?, self.lock_recording(last)?),
            std::cmp::Ordering::Greater => {
                let b = self.lock_recording(last)?;
                (self.lock_recording(first)?, b)
            }
            std::cmp::Ordering::Equal => return Err(Error("不能重复提交同一条命令".into())),
        };
        last_flight.submit(Some(&mut first_flight), || {
            self.submit_commands(&[first.command, last.command], last.fence)
        })?;
        last_flight.wait(&self.device, last.fence, Some(&mut first_flight))
    }

    /// 等待先前经 [`Gpu::submit_async`] 提交的命令缓冲执行完毕。
    pub fn wait(&self, recording: &Recording) -> Result<()> {
        self.lock_recording(recording)?
            .wait(&self.device, recording.fence, None)
    }

    /// 提交录制好的命令并等它完成，返回从提交到完成的秒数。
    pub fn run(&self, recording: &Recording) -> Result<f64> {
        let started = Instant::now();
        let mut flight = self.lock_recording(recording)?;
        flight.submit(None, || {
            self.submit_commands(&[recording.command], recording.fence)
        })?;
        flight.wait(&self.device, recording.fence, None)?;
        Ok(started.elapsed().as_secs_f64())
    }

    /// 一次性调度：用 `buffers` 作为绑定 0..n 调度 `groups` 个工作组，重复 `repeat` 次，
    /// 返回每次的平均秒数。
    pub fn dispatch(
        &self,
        pipeline: &Pipeline,
        buffers: &[&Buffer],
        groups: [u32; 3],
        repeat: u32,
    ) -> Result<f64> {
        let recording = self.record(repeat as usize, |recorder| {
            for _ in 0..repeat {
                recorder.dispatch(pipeline, buffers, groups)?;
            }
            Ok(())
        })?;
        Ok(self.run(&recording)? / repeat.max(1) as f64)
    }
}

/// 把 f32、u32 这样没有填充字节的值看作字节。
pub fn bytes_of<T: Copy>(values: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(values.as_ptr().cast(), std::mem::size_of_val(values)) }
}

/// 小端字节转成 f32。
pub fn floats(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| f32::from_le_bytes(*chunk))
        .collect()
}

/// 小端字节转成 u32。
pub fn words(bytes: &[u8]) -> Vec<u32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| u32::from_le_bytes(*chunk))
        .collect()
}

#[cfg(test)]
mod flight_tests {
    use super::*;

    #[test]
    fn cached_pipelines_live_through_recordings_and_release_the_device() {
        let gpu = match Gpu::new(Preference::Discrete) {
            Ok(gpu) => gpu,
            Err(e) if std::env::var_os("NNCOSS_GPU_REQUIRED").is_some_and(|v| v == "1") => {
                panic!("没有可用的 Vulkan 设备：{e}")
            }
            Err(_) => return,
        };
        let device = Arc::downgrade(&gpu.device);
        let clone = gpu.clone();
        let pipeline = gpu.cached_pipeline(crate::PROBE_MATH).unwrap();
        let weak = Arc::downgrade(&pipeline);
        drop(pipeline);
        drop(gpu);
        let pipeline = clone.cached_pipeline(crate::PROBE_MATH).unwrap();
        assert!(Arc::ptr_eq(&weak.upgrade().unwrap(), &pipeline));
        let x = clone.upload(bytes_of(&[1.0f32])).unwrap();
        let y = clone.upload(bytes_of(&[2.0f32])).unwrap();
        let output = clone.buffer(12 * 4).unwrap();
        let n = clone.upload(bytes_of(&[1u32])).unwrap();
        let recording = clone
            .record(1, |r| {
                r.dispatch(&pipeline, &[&x, &y, &output, &n], [1, 1, 1])
            })
            .unwrap();
        drop(pipeline);
        clone.run(&recording).unwrap();
        drop(clone);
        assert!(weak.upgrade().is_some());
        drop(recording);
        assert!(weak.upgrade().is_none());
        drop((x, y, output, n));
        assert!(device.upgrade().is_none());
    }

    #[test]
    fn upload_offsets_align_and_reject_overflow() {
        assert_eq!(upload_end(0, 0).unwrap(), 16);
        assert_eq!(upload_end(16, 16).unwrap(), 32);
        assert_eq!(upload_end(32, 17).unwrap(), 64);
        assert!(upload_end(0, usize::MAX).is_err());
        assert!(upload_end(usize::MAX - 15, 1).is_err());
    }

    #[test]
    fn failed_submit_does_not_wait_for_an_unsignaled_fence() {
        let mut first = Flight::Idle;
        let mut last = Flight::Idle;
        let fail = || Err(Error("重置后提交失败".into()));
        assert!(last.submit(None, fail).is_err());
        assert!(last.submit(Some(&mut first), fail).is_err());
        for flight in [&mut first, &mut last] {
            flight
                .finish(None, |_| panic!("提交失败时不应等待"))
                .unwrap();
            // 出错后仍可提交，成功且尚未等待时禁止再次重置。
            flight.submit(None, || Ok(())).unwrap();
            assert!(flight.submit(None, || panic!("重复重置")).is_err());
            flight.finish(None, |_| Ok(())).unwrap();
            assert_eq!(*flight, Flight::Idle);
        }
    }

    #[test]
    fn paired_commands_share_completion_and_preserve_failed_wait() {
        let mut first = Flight::Idle;
        let mut last = Flight::Idle;
        last.submit(Some(&mut first), || Ok(())).unwrap();
        assert!(
            last.finish(Some(&mut first), |_| Err(Error("等待失败".into())))
                .is_err()
        );
        assert_eq!(first, Flight::Paired);
        assert_eq!(last, Flight::Fence);
        assert!(first.submit(None, || panic!("第一段仍在执行")).is_err());
        last.finish(Some(&mut first), |flight| {
            assert_eq!(flight, Flight::Fence);
            Ok(())
        })
        .unwrap();
        assert_eq!((first, last), (Flight::Idle, Flight::Idle));
    }

    #[test]
    fn recordings_exclude_resubmission_and_lock_in_both_orders() {
        let gpu = match Gpu::new(Preference::Discrete) {
            Ok(gpu) => gpu,
            Err(e) if std::env::var_os("NNCOSS_GPU_REQUIRED").is_some_and(|v| v == "1") => {
                panic!("没有可用的 Vulkan 设备：{e}");
            }
            Err(_) => return,
        };
        let first = gpu.record(1, |_| Ok(())).unwrap();
        let last = gpu.record(1, |_| Ok(())).unwrap();
        assert!(gpu.run_pair(&first, &first).is_err());
        gpu.submit_async(&first).unwrap();
        assert!(gpu.submit_async(&first).is_err());
        assert!(gpu.run_pair(&first, &last).is_err());
        assert!(gpu.run_pair(&last, &first).is_err());
        gpu.wait(&first).unwrap();
        std::thread::scope(|scope| {
            scope.spawn(|| gpu.run_pair(&first, &last).unwrap());
            gpu.run_pair(&last, &first).unwrap();
        });
        gpu.run(&first).unwrap();
        gpu.run(&last).unwrap();
    }
}
