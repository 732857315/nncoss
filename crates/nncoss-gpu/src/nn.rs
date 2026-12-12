//! nncoss-nn 各种层的 GPU 执行：激活放在显存里（[`DeviceArray`]），每个运算是一次调度，按顺序
//! 记进队列，读回结果（[`Context::download`]）时才录制成一个命令缓冲提交，中间结果不回到主机。
//!
//! 显存按大小分档复用（[`Context`] 的缓冲池）：数组不再被引用、且用到它的命令已经完成时回到池中。
//! 队列中的命令太多或新分配的显存太多时先提交一次，限制峰值占用。内核见 nncoss-gpu-kernels 的
//! `nn` 模块，与 nncoss-nn 在 CPU 上逐位相同（除法、开方与乘加逐位相同的设备上）。

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::sync::{Arc, Mutex, Weak};

use crate::{
    Buffer, Error, Gpu, Kernel, NN_ADD, NN_ADD_SCALED, NN_ATTENTION, NN_CLAMP, NN_CONV1D_SINGLE,
    NN_DEPTHWISE1D, NN_GATED_GELU, NN_GATED_GELU_TANH, NN_GATED_RELU, NN_GATED_SILU, NN_GELU,
    NN_GELU_TANH, NN_GEMM, NN_GEMM_CONV1D, NN_GEMM_CONV2D, NN_LAYER_NORM, NN_OVERLAP_ADD, NN_RELU,
    NN_RMS_NORM, NN_ROPE, NN_SILU, NN_SNAKE, Pipeline, Result, bytes_of,
};

/// 队列中最多的调度次数，以及两次提交之间最多新分配的显存，超过时先提交。
const MAX_PENDING: usize = 512;
const MAX_PENDING_BYTES: usize = 512 << 20;
/// 一维调度最多的组数。
const MAX_GROUPS: usize = 65535;
/// 归一化一行、注意力一个位置看到的范围的上限（内核的共享内存）。
pub const MAX_ROW: usize = 4096;

/// 缓冲区放在哪里。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Place {
    Device,
    Upload,
    Readback,
}

/// 按（位置, 大小档）存放空闲的缓冲区。
#[derive(Default)]
struct Pool {
    free: Mutex<HashMap<(Place, usize), Vec<Buffer>>>,
}

/// 大小档：不小于 256 字节，2 的幂之间再分 4 档（最多多用 25%）。
fn size_class(bytes: usize) -> usize {
    let bytes = bytes.max(256);
    let power = bytes.next_power_of_two();
    let quarter = power / 8;
    bytes.div_ceil(quarter) * quarter
}

/// 一块缓冲区。来自池的在丢弃时回到池中。
struct Block {
    buffer: Option<Buffer>,
    place: Place,
    class: usize,
    pool: Option<Weak<Pool>>,
}

impl Block {
    fn buffer(&self) -> &Buffer {
        self.buffer.as_ref().expect("丢弃前一直存在")
    }
}

impl Drop for Block {
    fn drop(&mut self) {
        if let (Some(buffer), Some(pool)) = (self.buffer.take(), self.pool.as_ref())
            && let Some(pool) = pool.upgrade()
        {
            let mut free = pool.free.lock().unwrap_or_else(|e| e.into_inner());
            free.entry((self.place, self.class))
                .or_default()
                .push(buffer);
        }
    }
}

/// 显存中的 f32 数组（也可以装 u32 的位）。克隆共享同一块显存。
#[derive(Clone)]
pub struct DeviceArray {
    block: Arc<Block>,
    len: usize,
    context: Arc<Context>,
}

impl fmt::Debug for DeviceArray {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "DeviceArray({} 个)", self.len)
    }
}

impl DeviceArray {
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn context(&self) -> &Arc<Context> {
        &self.context
    }

    /// 读回主机（提交队列中的命令并等待）。
    pub fn download(&self) -> Result<Vec<f32>> {
        self.context.download(self)
    }

    /// 零拷贝截短到前 `len` 个元素（复用同一块显存）。
    pub fn truncate(&self, len: usize) -> Self {
        assert!(len <= self.len, "truncate 超出长度");
        Self {
            block: self.block.clone(),
            len,
            context: self.context.clone(),
        }
    }
}

/// 队列中的一条命令。
enum Op {
    Dispatch {
        pipeline: Arc<Pipeline>,
        buffers: Vec<Arc<Block>>,
        groups: [u32; 3],
    },
    Copy {
        source: Arc<Block>,
        source_offset: usize,
        target: Arc<Block>,
        target_offset: usize,
        bytes: usize,
    },
}

#[derive(Default)]
struct Queue {
    ops: Vec<Op>,
    dispatches: usize,
    /// 上次提交以来新分配的字节数。
    allocated: usize,
}

/// 一块 GPU 上运行各种层的环境：管线、缓冲池与命令队列。多个线程可以同时使用。
pub struct Context {
    gpu: Gpu,
    pipelines: Mutex<HashMap<&'static str, Arc<Pipeline>>>,
    pool: Arc<Pool>,
    queue: Mutex<Queue>,
    /// 提交时持有：一次提交完成之前不开始下一次（相邻两次提交之间没有屏障，后一次可能读到
    /// 前一次还没写完的结果）。
    flushing: Mutex<()>,
    /// 不用的绑定。
    dummy: Mutex<Option<Arc<Block>>>,
    me: Weak<Context>,
}

/// 矩阵乘的 A：行主序，或一维、二维卷积的隐式 im2col。
#[derive(Clone, Copy, Debug)]
pub enum Input {
    /// 第 offset 行起的行主序矩阵（每行 k 个）。
    Rows { offset: usize },
    /// 一维卷积：输出第 offset + row 个时刻，column = 抽头 × inputs + 通道。
    Conv1d {
        offset: usize,
        frames: usize,
        inputs: usize,
        stride: usize,
        dilation: usize,
        left: usize,
    },
    /// 二维卷积：row = y × 输出宽 + x，column = (i × kw + j) × inputs + 通道。
    Conv2d {
        height: usize,
        width: usize,
        out_width: usize,
        inputs: usize,
        kw: usize,
        stride: (usize, usize),
        padding: (usize, usize),
        dilation: (usize, usize),
    },
}

/// 逐元素的激活函数（与 nncoss-nn 的 `Activation` 对应，恒等不需要内核）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Activation {
    Relu,
    Gelu,
    GeluTanh,
    Silu,
}

/// RoPE 的配对方式。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RopePairs {
    HalfSplit,
    Interleaved,
}

fn u32_of(value: usize, what: &str) -> Result<u32> {
    u32::try_from(value).map_err(|_| Error(format!("{what} {value} 超出 GPU 内核的范围")))
}

impl Context {
    pub fn new(gpu: Gpu) -> Arc<Context> {
        Arc::new_cyclic(|me| Context {
            gpu,
            pipelines: Mutex::new(HashMap::new()),
            pool: Arc::new(Pool::default()),
            queue: Mutex::new(Queue::default()),
            flushing: Mutex::new(()),
            dummy: Mutex::new(None),
            me: me.clone(),
        })
    }

    pub fn gpu(&self) -> &Gpu {
        &self.gpu
    }

    fn me(&self) -> Arc<Context> {
        self.me.upgrade().expect("Context 只经 Arc 使用")
    }

    fn pipeline(&self, kernel: Kernel) -> Result<Arc<Pipeline>> {
        let mut pipelines = self.pipelines.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(pipeline) = pipelines.get(kernel.entry) {
            return Ok(pipeline.clone());
        }
        let pipeline = self.gpu.cached_pipeline(kernel)?;
        pipelines.insert(kernel.entry, pipeline.clone());
        Ok(pipeline)
    }

    /// 从池中取一块（没有时分配）。
    fn block(&self, bytes: usize, place: Place) -> Result<Arc<Block>> {
        let class = size_class(bytes);
        let reused = {
            let mut free = self.pool.free.lock().unwrap_or_else(|e| e.into_inner());
            free.get_mut(&(place, class)).and_then(Vec::pop)
        };
        let buffer = match reused {
            Some(buffer) => buffer,
            None => {
                let buffer = match place {
                    Place::Device => self.gpu.buffer(class),
                    Place::Upload => self.gpu.host_buffer(class),
                    Place::Readback => self.gpu.readback_buffer(class),
                };
                let buffer = match buffer {
                    Ok(buffer) => buffer,
                    Err(_) => {
                        // 显存不够时先完成队列中的命令、放掉池中的空闲缓冲区再试一次。
                        self.flush()?;
                        self.trim();
                        match place {
                            Place::Device => self.gpu.buffer(class)?,
                            Place::Upload => self.gpu.host_buffer(class)?,
                            Place::Readback => self.gpu.readback_buffer(class)?,
                        }
                    }
                };
                self.queue
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .allocated += class;
                buffer
            }
        };
        Ok(Arc::new(Block {
            buffer: Some(buffer),
            place,
            class,
            pool: Some(Arc::downgrade(&self.pool)),
        }))
    }

    /// 放掉池中所有空闲的缓冲区。
    pub fn trim(&self) {
        self.pool
            .free
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
    }

    fn array(&self, block: Arc<Block>, len: usize) -> DeviceArray {
        DeviceArray {
            block,
            len,
            context: self.me(),
        }
    }

    /// 新的显存数组（内容未定义，由随后的命令写入）。
    fn output(&self, len: usize) -> Result<DeviceArray> {
        Ok(self.array(self.block(len.max(1) * 4, Place::Device)?, len))
    }

    fn dummy(&self) -> Result<Arc<Block>> {
        let mut dummy = self.dummy.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(block) = dummy.as_ref() {
            return Ok(block.clone());
        }
        let block = Arc::new(Block {
            buffer: Some(self.gpu.zeroed(256)?),
            place: Place::Device,
            class: 256,
            pool: None,
        });
        *dummy = Some(block.clone());
        Ok(block)
    }

    fn push(&self, op: Op) -> Result<()> {
        let full = {
            let mut queue = self.queue.lock().unwrap_or_else(|e| e.into_inner());
            if matches!(op, Op::Dispatch { .. }) {
                queue.dispatches += 1;
            }
            queue.ops.push(op);
            queue.dispatches >= MAX_PENDING || queue.allocated >= MAX_PENDING_BYTES
        };
        if full { self.flush() } else { Ok(()) }
    }

    /// 记一次调度：`buffers` 为绑定 0..n−1（None 为不用的绑定），参数作为最后一个绑定。
    fn dispatch(
        &self,
        kernel: Kernel,
        buffers: &[Option<&Arc<Block>>],
        params: &[u32],
        groups: [u32; 3],
    ) -> Result<()> {
        let pipeline = self.pipeline(kernel)?;
        let parameters = self.block(params.len() * 4, Place::Upload)?;
        parameters.buffer().write(0, bytes_of(params));
        let dummy = self.dummy()?;
        let mut bound: Vec<Arc<Block>> = buffers
            .iter()
            .map(|buffer| buffer.cloned().unwrap_or_else(|| dummy.clone()))
            .collect();
        bound.push(parameters);
        assert_eq!(bound.len(), kernel.bindings, "{} 的绑定数", kernel.entry);
        self.push(Op::Dispatch {
            pipeline,
            buffers: bound,
            groups,
        })
    }

    /// 提交队列中的命令并等待完成。
    pub fn flush(&self) -> Result<()> {
        let _flushing = self.flushing.lock().unwrap_or_else(|e| e.into_inner());
        let ops = {
            let mut queue = self.queue.lock().unwrap_or_else(|e| e.into_inner());
            queue.dispatches = 0;
            queue.allocated = 0;
            std::mem::take(&mut queue.ops)
        };
        if ops.is_empty() {
            return Ok(());
        }
        let dispatches = ops
            .iter()
            .filter(|op| matches!(op, Op::Dispatch { .. }))
            .count();
        let recording = self.gpu.record(dispatches, |r| {
            // 按缓冲区数据依赖插入 COMPUTE→COMPUTE 屏障：互不冲突的调度（如 Q/K/V、gate/up）
            // 无需串行等待，提升 GPU 并行度；每个 nn 内核的输出固定在倒数第二个绑定。
            let mut dirty: HashSet<ash::vk::Buffer> = HashSet::new();
            for op in &ops {
                match op {
                    Op::Dispatch {
                        pipeline,
                        buffers,
                        groups,
                    } => {
                        let mut refs = [buffers[0].buffer(); 8];
                        for (slot, block) in refs.iter_mut().zip(buffers.iter()) {
                            *slot = block.buffer();
                        }
                        let bound = &refs[..buffers.len()];
                        let output_index = buffers.len().saturating_sub(2);
                        let hazard = bound
                            .iter()
                            .take(output_index + 1)
                            .any(|buffer| dirty.contains(&buffer.raw()));
                        if hazard {
                            r.compute_barrier();
                            dirty.clear();
                        }
                        r.dispatch_unordered(pipeline, bound, *groups)?;
                        dirty.insert(bound[output_index].raw());
                    }
                    Op::Copy {
                        source,
                        source_offset,
                        target,
                        target_offset,
                        bytes,
                    } => {
                        r.copy_region(
                            source.buffer(),
                            *source_offset,
                            target.buffer(),
                            *target_offset,
                            *bytes,
                        );
                        dirty.clear();
                    }
                }
            }
            Ok(())
        })?;
        self.gpu.run(&recording)?;
        Ok(())
    }

    /// 把主机的数据复制到显存（经队列，不等待）。
    pub fn upload(&self, data: &[f32]) -> Result<DeviceArray> {
        self.upload_bytes(bytes_of(data), data.len())
    }

    /// 同 [`Context::upload`]，数据为 u32（例如注意力的范围）。
    pub fn upload_u32(&self, data: &[u32]) -> Result<DeviceArray> {
        self.upload_bytes(bytes_of(data), data.len())
    }

    fn upload_bytes(&self, bytes: &[u8], len: usize) -> Result<DeviceArray> {
        let target = self.output(len)?;
        if !bytes.is_empty() {
            let staging = self.block(bytes.len(), Place::Upload)?;
            staging.buffer().write(0, bytes);
            self.push(Op::Copy {
                source: staging,
                source_offset: 0,
                target: target.block.clone(),
                target_offset: 0,
                bytes: bytes.len(),
            })?;
        }
        Ok(target)
    }

    /// 常驻显存的数据（权重）：经队列批量上传，不进缓冲池，避免加载时逐张量同步等待。
    pub fn constant(&self, data: &[f32]) -> Result<DeviceArray> {
        let bytes = bytes_of(data);
        let target = Arc::new(Block {
            buffer: Some(if bytes.is_empty() {
                self.gpu.zeroed(4)?
            } else {
                self.gpu.buffer(bytes.len())?
            }),
            place: Place::Device,
            class: 0,
            pool: None,
        });
        if !bytes.is_empty() {
            let staging = self.block(bytes.len(), Place::Upload)?;
            staging.buffer().write(0, bytes);
            self.push(Op::Copy {
                source: staging,
                source_offset: 0,
                target: target.clone(),
                target_offset: 0,
                bytes: bytes.len(),
            })?;
        }
        Ok(self.array(target, data.len()))
    }

    /// 读回主机：提交队列并等待，直接读入目标 Vec<f32>，无中间字节复制。
    pub fn download(&self, array: &DeviceArray) -> Result<Vec<f32>> {
        if array.len == 0 {
            return Ok(Vec::new());
        }
        let bytes = array.len * 4;
        let staging = self.block(bytes, Place::Readback)?;
        self.push(Op::Copy {
            source: array.block.clone(),
            source_offset: 0,
            target: staging.clone(),
            target_offset: 0,
            bytes,
        })?;
        self.flush()?;
        let mut data = vec![0.0_f32; array.len];
        staging.buffer().read_f32(0, &mut data);
        Ok(data)
    }

    /// 第 offset 个起的 len 个（复制）。
    pub fn slice(&self, array: &DeviceArray, offset: usize, len: usize) -> Result<DeviceArray> {
        assert!(offset + len <= array.len, "slice 越界");
        if offset == 0 && len == array.len {
            return Ok(array.clone());
        }
        let target = self.output(len)?;
        if len > 0 {
            self.push(Op::Copy {
                source: array.block.clone(),
                source_offset: offset * 4,
                target: target.block.clone(),
                target_offset: 0,
                bytes: len * 4,
            })?;
        }
        Ok(target)
    }

    /// 依次接起来。
    pub fn concat(&self, arrays: &[&DeviceArray]) -> Result<DeviceArray> {
        let total = arrays.iter().map(|array| array.len).sum();
        let target = self.output(total)?;
        let mut offset = 0;
        for array in arrays {
            if array.len > 0 {
                self.push(Op::Copy {
                    source: array.block.clone(),
                    source_offset: 0,
                    target: target.block.clone(),
                    target_offset: offset * 4,
                    bytes: array.len * 4,
                })?;
            }
            offset += array.len;
        }
        Ok(target)
    }

    /// 线程总数为 `count`、每组 `per` 个时的组数：[groups_x, 行数, 1] 与 groups_x。
    fn grid(count: usize, per: usize) -> ([u32; 3], u32) {
        let groups = count.div_ceil(per).max(1);
        let x = groups.min(MAX_GROUPS);
        ([x as u32, groups.div_ceil(x) as u32, 1], x as u32)
    }

    /// C (m × n) = A · Bᵀ（+ 偏置）：B 为 [n][k] 行主序（线性层与卷积的权重）。
    pub fn gemm(
        &self,
        a: &DeviceArray,
        input: Input,
        weight: &DeviceArray,
        bias: Option<&DeviceArray>,
        (m, n, k): (usize, usize, usize),
    ) -> Result<DeviceArray> {
        let output = self.output(m * n)?;
        self.gemm_into(a, input, weight, bias, (m, n, k), &output, 0)?;
        Ok(output)
    }

    /// 同 [`Context::gemm`]，写进 `output` 的第 c_offset 行起。
    #[allow(clippy::too_many_arguments)]
    fn gemm_into(
        &self,
        a: &DeviceArray,
        input: Input,
        weight: &DeviceArray,
        bias: Option<&DeviceArray>,
        (m, n, k): (usize, usize, usize),
        output: &DeviceArray,
        c_offset: usize,
    ) -> Result<()> {
        if m == 0 || n == 0 {
            return Ok(());
        }
        assert!(k > 0 && weight.len >= n * k, "gemm 的权重太小");
        assert!(output.len >= (c_offset + m) * n, "gemm 的输出太小");
        let mut params = vec![
            u32_of(m, "行数")?,
            u32_of(n, "列数")?,
            u32_of(k, "k")?,
            0,
            u32_of(c_offset, "输出的起点")?,
            u32::from(bias.is_some()),
        ];
        let kernel = match input {
            Input::Rows { offset } => {
                params[3] = u32_of(offset, "输入的起点")?;
                NN_GEMM
            }
            Input::Conv1d {
                offset,
                frames,
                inputs,
                stride,
                dilation,
                left,
            } => {
                params[3] = u32_of(offset, "输入的起点")?;
                for value in [frames, inputs, stride, dilation, left] {
                    params.push(u32_of(value, "卷积参数")?);
                }
                NN_GEMM_CONV1D
            }
            Input::Conv2d {
                height,
                width,
                out_width,
                inputs,
                kw,
                stride,
                padding,
                dilation,
            } => {
                for value in [
                    height, width, out_width, inputs, kw, stride.0, stride.1, padding.0, padding.1,
                    dilation.0, dilation.1,
                ] {
                    params.push(u32_of(value, "卷积参数")?);
                }
                NN_GEMM_CONV2D
            }
        };
        // 下标都在 u32 内。
        u32_of(a.len.max((c_offset + m) * n).max(n * k), "数组长度")?;
        let groups = [
            u32_of(n.div_ceil(64), "组数")?,
            u32_of(m.div_ceil(64), "组数")?,
            1,
        ];
        if groups[1] as usize > MAX_GROUPS {
            return Err(Error(format!("gemm 的行数 {m} 太多")));
        }
        self.dispatch(
            kernel,
            &[
                Some(&a.block),
                Some(&weight.block),
                bias.map(|bias| &bias.block),
                Some(&output.block),
            ],
            &params,
            groups,
        )
    }

    /// LayerNorm（weight、bias 可选）或 RMSNorm（rms 为 true，需要 weight）：每行 width 个。
    pub fn norm(
        &self,
        x: &DeviceArray,
        width: usize,
        weight: Option<&DeviceArray>,
        bias: Option<&DeviceArray>,
        epsilon: f32,
        rms: bool,
    ) -> Result<DeviceArray> {
        assert!(
            width > 0 && width <= MAX_ROW,
            "归一化的宽度 {width} 超出范围"
        );
        let rows = x.len / width;
        let output = self.output(x.len)?;
        if rows == 0 {
            return Ok(output);
        }
        let (groups, groups_x) = Self::grid(rows, 1);
        let flags = u32::from(weight.is_some()) | (u32::from(bias.is_some()) << 1);
        self.dispatch(
            if rms { NN_RMS_NORM } else { NN_LAYER_NORM },
            &[
                Some(&x.block),
                weight.map(|w| &w.block),
                bias.map(|b| &b.block),
                Some(&output.block),
            ],
            &[
                u32_of(rows, "行数")?,
                width as u32,
                epsilon.to_bits(),
                flags,
                groups_x,
            ],
            groups,
        )?;
        Ok(output)
    }

    fn elementwise(
        &self,
        kernel: Kernel,
        a: &DeviceArray,
        b: Option<&DeviceArray>,
        c: Option<&DeviceArray>,
        period: usize,
        extra: [u32; 2],
    ) -> Result<DeviceArray> {
        let output = self.output(a.len)?;
        if a.len == 0 {
            return Ok(output);
        }
        let (groups, groups_x) = Self::grid(a.len, 256);
        self.dispatch(
            kernel,
            &[
                Some(&a.block),
                b.map(|b| &b.block),
                c.map(|c| &c.block),
                Some(&output.block),
            ],
            &[
                u32_of(a.len, "元素个数")?,
                groups_x,
                u32_of(period.max(1), "周期")?,
                extra[0],
                extra[1],
            ],
            groups,
        )?;
        Ok(output)
    }

    pub fn activation(&self, x: &DeviceArray, activation: Activation) -> Result<DeviceArray> {
        let kernel = match activation {
            Activation::Relu => NN_RELU,
            Activation::Gelu => NN_GELU,
            Activation::GeluTanh => NN_GELU_TANH,
            Activation::Silu => NN_SILU,
        };
        self.elementwise(kernel, x, None, None, 1, [0, 0])
    }

    /// 激活(gate) × up。
    pub fn gated(
        &self,
        gate: &DeviceArray,
        up: &DeviceArray,
        activation: Activation,
    ) -> Result<DeviceArray> {
        assert_eq!(gate.len, up.len, "gate 与 up 的长度不同");
        let kernel = match activation {
            Activation::Relu => NN_GATED_RELU,
            Activation::Gelu => NN_GATED_GELU,
            Activation::GeluTanh => NN_GATED_GELU_TANH,
            Activation::Silu => NN_GATED_SILU,
        };
        self.elementwise(kernel, gate, Some(up), None, 1, [0, 0])
    }

    /// a[i] + b[i % b.len()]（b 与 a 等长时为逐元素相加，较短时按行重复）。
    pub fn add(&self, a: &DeviceArray, b: &DeviceArray) -> Result<DeviceArray> {
        self.elementwise(NN_ADD, a, Some(b), None, b.len, [0, 0])
    }

    /// target + scale ⊙ update（scale 按行重复）。
    pub fn add_scaled(
        &self,
        target: &DeviceArray,
        update: &DeviceArray,
        scale: &DeviceArray,
    ) -> Result<DeviceArray> {
        assert_eq!(target.len, update.len, "残差与更新的长度不同");
        self.elementwise(
            NN_ADD_SCALED,
            target,
            Some(update),
            Some(scale),
            scale.len,
            [0, 0],
        )
    }

    /// Snake：x + inverse_beta ⊙ sin²(x ⊙ alpha)（逐通道）。
    pub fn snake(
        &self,
        x: &DeviceArray,
        alpha: &DeviceArray,
        inverse_beta: &DeviceArray,
    ) -> Result<DeviceArray> {
        self.elementwise(
            NN_SNAKE,
            x,
            Some(alpha),
            Some(inverse_beta),
            alpha.len,
            [0, 0],
        )
    }

    /// 限制在 [low, high] 之间。
    pub fn clamp(&self, x: &DeviceArray, low: f32, high: f32) -> Result<DeviceArray> {
        self.elementwise(NN_CLAMP, x, None, None, 1, [low.to_bits(), high.to_bits()])
    }

    /// RoPE：x 为 [位置][width]，table 为 [位置][head_dim / 2] 个 (cos, sin)。
    pub fn rope(
        &self,
        x: &DeviceArray,
        table: &DeviceArray,
        width: usize,
        head_dim: usize,
        pairs: RopePairs,
    ) -> Result<DeviceArray> {
        let rows = x.len / width;
        let output = self.output(x.len)?;
        if rows == 0 {
            return Ok(output);
        }
        assert!(table.len >= rows * head_dim, "RoPE 表比序列短");
        let (groups, groups_x) = Self::grid(rows * width / 2, 256);
        self.dispatch(
            NN_ROPE,
            &[Some(&x.block), Some(&table.block), Some(&output.block)],
            &[
                u32_of(rows, "行数")?,
                width as u32,
                head_dim as u32,
                u32::from(pairs == RopePairs::Interleaved),
                groups_x,
            ],
            groups,
        )?;
        Ok(output)
    }

    /// 多头注意力（Q/K/V 投影之后）：q 为 [位置][heads × head_dim]，k、v 为
    /// [位置][kv_heads × head_dim]，ranges 为每个位置看到的 [first, end)（span 不超过
    /// [`MAX_ROW`]）。返回 [位置][heads × head_dim]。
    #[allow(clippy::too_many_arguments)]
    pub fn attention(
        &self,
        q: &DeviceArray,
        k: &DeviceArray,
        v: &DeviceArray,
        ranges: &[(usize, usize)],
        heads: usize,
        kv_heads: usize,
        head_dim: usize,
        scale: f32,
    ) -> Result<DeviceArray> {
        let frames = ranges.len();
        let output = self.output(frames * heads * head_dim)?;
        if frames == 0 {
            return Ok(output);
        }
        if frames > MAX_GROUPS {
            return Err(Error(format!("注意力的位置数 {frames} 太多")));
        }
        let mut bounds = Vec::with_capacity(frames * 2);
        for (first, end) in ranges {
            assert!(end - first <= MAX_ROW, "注意力的范围超出 {MAX_ROW}");
            bounds.push(u32_of(*first, "位置")?);
            bounds.push(u32_of(*end, "位置")?);
        }
        let bounds = self.upload_u32(&bounds)?;
        self.dispatch(
            NN_ATTENTION,
            &[
                Some(&q.block),
                Some(&k.block),
                Some(&v.block),
                Some(&bounds.block),
                Some(&output.block),
            ],
            &[
                heads as u32,
                kv_heads as u32,
                head_dim as u32,
                scale.to_bits(),
            ],
            [heads as u32, frames as u32, 1],
        )?;
        Ok(output)
    }

    /// 只有一个输出通道的一维卷积：x 为 [frames][inputs]，weight 为 [kernel][inputs]。
    #[allow(clippy::too_many_arguments)]
    pub fn conv1d_single(
        &self,
        x: &DeviceArray,
        weight: &DeviceArray,
        bias: Option<&DeviceArray>,
        (frames, inputs, kernel): (usize, usize, usize),
        (stride, dilation, left): (usize, usize, usize),
        count: usize,
    ) -> Result<DeviceArray> {
        let output = self.output(count)?;
        if count == 0 {
            return Ok(output);
        }
        let (groups, groups_x) = Self::grid(count, 256);
        self.dispatch(
            NN_CONV1D_SINGLE,
            &[
                Some(&x.block),
                Some(&weight.block),
                bias.map(|b| &b.block),
                Some(&output.block),
            ],
            &[
                u32_of(count, "输出个数")?,
                groups_x,
                u32_of(frames, "帧数")?,
                inputs as u32,
                kernel as u32,
                stride as u32,
                dilation as u32,
                left as u32,
                u32::from(bias.is_some()),
            ],
            groups,
        )?;
        Ok(output)
    }

    /// 深度可分离的一维卷积：x 为 [frames][channels]，weight 为 [kernel][channels]。
    #[allow(clippy::too_many_arguments)]
    pub fn depthwise1d(
        &self,
        x: &DeviceArray,
        weight: &DeviceArray,
        bias: Option<&DeviceArray>,
        (frames, channels, kernel): (usize, usize, usize),
        (stride, dilation, left): (usize, usize, usize),
        count: usize,
    ) -> Result<DeviceArray> {
        let output = self.output(count * channels)?;
        if count == 0 {
            return Ok(output);
        }
        let (groups, groups_x) = Self::grid(count * channels, 256);
        self.dispatch(
            NN_DEPTHWISE1D,
            &[
                Some(&x.block),
                Some(&weight.block),
                bias.map(|b| &b.block),
                Some(&output.block),
            ],
            &[
                u32_of(count * channels, "输出个数")?,
                groups_x,
                u32_of(frames, "帧数")?,
                channels as u32,
                kernel as u32,
                stride as u32,
                dilation as u32,
                left as u32,
                u32::from(bias.is_some()),
            ],
            groups,
        )?;
        Ok(output)
    }

    /// 一维转置卷积：x 为 [frames][inputs]，weight 为 [kernel × outputs][inputs]（CPU 的
    /// [inputs][kernel × outputs] 转置），从完整输出的第 trim 个起取 length 个时刻。乘积按块计算，
    /// 每块最多约 `MAX_PENDING_BYTES / 4` 字节。
    #[allow(clippy::too_many_arguments)]
    pub fn conv_transpose1d(
        &self,
        x: &DeviceArray,
        weight: &DeviceArray,
        bias: Option<&DeviceArray>,
        (frames, inputs, outputs, kernel, stride): (usize, usize, usize, usize, usize),
        trim: usize,
        length: usize,
    ) -> Result<DeviceArray> {
        let output = self.output(length * outputs)?;
        if length == 0 || frames == 0 {
            return Ok(output);
        }
        let width = kernel * outputs;
        let reach = kernel.div_ceil(stride) - 1;
        // 每块的时刻数：乘积不超过约 128 MB。
        let per_block = ((MAX_PENDING_BYTES / 4 / 4) / width).max(reach + 1).max(1);
        let (first_time, end_time) = (trim / stride, (trim + length).div_ceil(stride));
        let mut time = first_time;
        while time < end_time {
            let stop_time = (time + per_block).min(end_time);
            let source_first = time.saturating_sub(reach).min(frames);
            let source_end = stop_time.min(frames);
            let span = source_end.saturating_sub(source_first);
            // 这一块的时刻对应的输出 [n_first, n_end)。
            let n_first = (time * stride).saturating_sub(trim);
            let n_end = (stop_time * stride).saturating_sub(trim).min(length);
            if n_end > n_first {
                let products = self.output((span * width).max(1))?;
                if span > 0 {
                    self.gemm_into(
                        x,
                        Input::Rows {
                            offset: source_first,
                        },
                        weight,
                        None,
                        (span, width, inputs),
                        &products,
                        0,
                    )?;
                }
                let count = (n_end - n_first) * outputs;
                let (groups, groups_x) = Self::grid(count, 256);
                self.dispatch(
                    NN_OVERLAP_ADD,
                    &[
                        Some(&products.block),
                        bias.map(|b| &b.block),
                        Some(&output.block),
                    ],
                    &[
                        u32_of(count, "输出个数")?,
                        groups_x,
                        u32_of(n_first, "时刻")?,
                        outputs as u32,
                        kernel as u32,
                        stride as u32,
                        u32_of(trim, "裁剪")?,
                        u32_of(frames, "帧数")?,
                        u32_of(source_first, "帧")?,
                        u32::from(bias.is_some()),
                    ],
                    groups,
                )?;
            }
            time = stop_time;
        }
        Ok(output)
    }
}
