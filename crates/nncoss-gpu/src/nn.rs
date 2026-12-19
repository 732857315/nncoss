//! nncoss-nn 各种层的 GPU 执行：激活放在显存里（[`DeviceArray`]），每个运算是一次调度，按顺序
//! 记进队列，读回结果（[`Context::download`]）时才录制成一个命令缓冲提交，中间结果不回到主机。
//!
//! 显存按大小分档复用（[`Context`] 的缓冲池）：数组不再被引用、且用到它的命令已经完成时回到池中。
//! 队列中的命令太多或新分配的显存太多时先提交一次，限制峰值占用。内核见 nncoss-gpu-kernels 的
//! `nn` 模块，与 nncoss-nn 在 CPU 上逐位相同（除法、开方与乘加逐位相同的设备上）。

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, Weak};

use crate::{
    BF16_MATVEC, Buffer, Error, GEMM_Q4, GEMM_Q4_DOT, GEMM32, GEMM32_DOT, GEMM64, GEMM64_DOT, Gpu,
    Kernel, MATVEC_LOADED, MATVEC_LOADED_DOT, MATVEC_LOADED32, MATVEC_LOADED32_DOT,
    MATVEC_Q4_LOADED, MATVEC_Q4_LOADED_DOT, NN_ADD, NN_ADD_SCALED, NN_ATTENTION, NN_AVG_POOL2D,
    NN_CLAMP, NN_CONV1D_SINGLE, NN_DEPTHWISE1D, NN_DEPTHWISE2D, NN_GATED_GELU, NN_GATED_GELU_TANH,
    NN_GATED_IDENTITY, NN_GATED_RELU, NN_GATED_SIGMOID, NN_GATED_SILU, NN_GELU, NN_GELU_TANH,
    NN_GEMM, NN_GEMM_CONV1D, NN_GEMM_CONV2D, NN_GLOBAL_AVG_POOL2D, NN_GROUP_NORM,
    NN_GROUPED_RMS_NORM, NN_LAYER_NORM, NN_MATVEC_Q4K, NN_MATVEC_Q5K, NN_MATVEC_Q6K, NN_MAX_POOL2D,
    NN_OVERLAP_ADD, NN_RELU, NN_RMS_NORM, NN_ROI_ALIGN2D, NN_ROPE, NN_SCATTER_CHANNELS, NN_SIGMOID,
    NN_SILU, NN_SLICE_CHANNELS, NN_SNAKE, NN_UPSAMPLE2D, Pipeline, QUANTIZE_ROWS_Q4,
    QUANTIZE_ROWS_Q8, QUANTIZE_ROWS_Q8K, Recording, Result, SWIGLU_ROWS, bytes_of,
};

/// 队列中最多的调度次数，以及两次提交之间最多新分配的显存，超过时先提交。
const MAX_PENDING: usize = 512;
const MAX_PENDING_BYTES: usize = 512 << 20;
/// 一维调度最多的组数。
const MAX_GROUPS: usize = 65535;
/// 归一化一行、注意力一个位置看到的范围的上限（内核的共享内存）。
pub const MAX_ROW: usize = 4096;
/// Q4 权重块的行数（与内核 `q4` 及 `llm` 共用）。
pub(crate) const Q4_BLOCK_ROWS: usize = 64;

/// bf16 表改排成分块布局（与内核 `tiled_bf16_word` 相同）：每 32 行一组，组内按 16 列一步，
/// 每步 32 行 × 16 个 bf16 连续存放；行数补齐到 32 的倍数，补齐的行为零。
pub(crate) fn tile_bf16(bits: &[u16], rows: usize, columns: usize) -> Vec<u16> {
    let steps = columns / 16;
    let mut tiled = vec![0u16; rows.div_ceil(32) * 32 * columns];
    for row in 0..rows {
        let (group, slot) = (row / 32, row % 32);
        for step in 0..steps {
            let target = ((group * steps + step) * 32 + slot) * 16;
            let source = row * columns + step * 16;
            tiled[target..target + 16].copy_from_slice(&bits[source..source + 16]);
        }
    }
    tiled
}

/// INT8 矩阵按“每线程一行”改排（与内核 `prefill::gemm` 相同），码加 128 存为无符号字节。
pub(crate) fn pack_q8_rows(
    codes: &[i8],
    descales: &[f32],
    rows: usize,
    width: usize,
    block: usize,
) -> (Vec<u8>, Vec<f32>) {
    let blocks = width / block;
    let vectors = block / 16;
    let groups = rows.div_ceil(64);
    let mut packed = vec![128u8; groups * 64 * width];
    let mut packed_descales = vec![0.0f32; groups * blocks * 64];
    let packed_ptr = nncoss_core::pool::SharedPtr(packed.as_mut_ptr());
    let desc_ptr = nncoss_core::pool::SharedPtr(packed_descales.as_mut_ptr());
    let run_group = |group: usize| {
        let base_row = group * 64;
        let end_row = (base_row + 64).min(rows);
        for row in base_row..end_row {
            let slot = row - base_row;
            for index in 0..blocks {
                unsafe {
                    *desc_ptr.get().add((group * blocks + index) * 64 + slot) =
                        descales[row * blocks + index];
                }
                for part in 0..vectors {
                    let unit = ((group * blocks + index) * vectors + part) * 64 + slot;
                    let source = row * width + index * block + part * 16;
                    for k in 0..16 {
                        unsafe {
                            *packed_ptr.get().add(unit * 16 + k) =
                                (codes[source + k] as i16 + 128) as u8;
                        }
                    }
                }
            }
        }
    };
    if groups >= 4 && rows * width >= 65_536 {
        nncoss_core::pool::parallel_for(groups, &run_group);
    } else {
        for group in 0..groups {
            run_group(group);
        }
    }
    (packed, packed_descales)
}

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

/// 常驻显存的量化线性层权重（与 `nncoss_core::Weight` 的 Q4 / BF16 / Q8 一一对应）。
#[derive(Clone)]
pub struct QuantWeight(Arc<QuantWeightKind>);

#[derive(Clone)]
enum QuantWeightKind {
    Q4 {
        nibbles: Arc<Block>,
        meta: Arc<Block>,
        scale_offset: usize,
        rows: usize,
        columns: usize,
        groups: usize,
    },
    Bf16 {
        tiled: Option<Arc<Block>>,
        rows: usize,
        columns: usize,
    },
    Q8 {
        codes: Arc<Block>,
        descales: Arc<Block>,
        rows: usize,
        columns: usize,
        block: usize,
        blocks: usize,
    },
    KQuant {
        ty: nncoss_core::GgmlType,
        weights: Arc<Block>,
        rows: usize,
        columns: usize,
        n_blocks: usize,
    },
}

impl fmt::Debug for QuantWeight {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.0.as_ref() {
            QuantWeightKind::Q4 { rows, columns, .. } => {
                write!(formatter, "QuantWeight::Q4({rows}×{columns})")
            }
            QuantWeightKind::Bf16 { rows, columns, .. } => {
                write!(formatter, "QuantWeight::Bf16({rows}×{columns})")
            }
            QuantWeightKind::Q8 {
                rows,
                columns,
                block,
                ..
            } => write!(
                formatter,
                "QuantWeight::Q8({rows}×{columns}, block={block})"
            ),
            QuantWeightKind::KQuant {
                ty, rows, columns, ..
            } => write!(formatter, "QuantWeight::{}({rows}×{columns})", ty.name()),
        }
    }
}

/// 队列中的一条命令。
enum Op {
    Dispatch {
        pipeline: Arc<Pipeline>,
        buffers: Vec<Arc<Block>>,
        /// 写入绑定位掩码（第 i 位为 1 表示该绑定被内核写入，用于精确插入屏障）。
        outputs: u8,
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

static NEXT_CONTEXT_ID: AtomicU64 = AtomicU64::new(1);

/// 一块 GPU 上运行各种层的环境：管线、缓冲池与命令队列。多个线程可以同时使用。
pub struct Context {
    id: u64,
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

/// 逐元素的激活函数（与 nncoss-nn 的 `Activation` 一一对应）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Activation {
    Identity,
    Relu,
    Gelu,
    GeluTanh,
    Silu,
    Sigmoid,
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
        let id = NEXT_CONTEXT_ID.fetch_add(1, Ordering::Relaxed);
        Arc::new_cyclic(|me| Context {
            id,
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

    /// 进程内单调递增的唯一上下文编号，用于缓存键（避免复用已释放地址导致 ABA）。
    pub fn id(&self) -> u64 {
        self.id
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

    /// 记一次调度：`buffers` 为绑定 0..n−1（None 为不用的绑定），参数作为最后一个绑定；
    /// 默认倒数第二个绑定为输出。
    fn dispatch(
        &self,
        kernel: Kernel,
        buffers: &[Option<&Arc<Block>>],
        params: &[u32],
        groups: [u32; 3],
    ) -> Result<()> {
        let output_index = buffers.len().saturating_sub(1);
        self.dispatch_with_outputs(kernel, buffers, 1u8 << output_index, params, groups)
    }

    /// 同 [`dispatch`](Self::dispatch)，显式指定写入绑定位掩码（支持多输出或非末尾输出内核）。
    fn dispatch_with_outputs(
        &self,
        kernel: Kernel,
        buffers: &[Option<&Arc<Block>>],
        outputs: u8,
        params: &[u32],
        groups: [u32; 3],
    ) -> Result<()> {
        let pipeline = self.pipeline(kernel)?;
        let parameters = self.block(params.len() * 4, Place::Upload)?;
        // SAFETY: `parameters` 刚从池/分配器独占取出，尚未入队或共享给 GPU。
        unsafe { parameters.buffer().write_shared(0, bytes_of(params)) };
        let dummy = self.dummy()?;
        let mut bound: Vec<Arc<Block>> = buffers
            .iter()
            .map(|buffer| buffer.cloned().unwrap_or_else(|| dummy.clone()))
            .collect();
        bound.push(parameters);
        assert_eq!(bound.len(), kernel.bindings, "{} 的绑定数", kernel.entry);
        assert!(bound.len() <= 8, "{} 的绑定数超过上限 8", kernel.entry);
        self.push(Op::Dispatch {
            pipeline,
            buffers: bound,
            outputs,
            groups,
        })
    }

    /// 显式给出完整绑定列表（含 params 与尾随 dummy/step）与写入掩码的调度。
    fn dispatch_bound(
        &self,
        kernel: Kernel,
        bound: Vec<Arc<Block>>,
        outputs: u8,
        groups: [u32; 3],
    ) -> Result<()> {
        let pipeline = self.pipeline(kernel)?;
        assert_eq!(bound.len(), kernel.bindings, "{} 的绑定数", kernel.entry);
        assert!(bound.len() <= 8, "{} 的绑定数超过上限 8", kernel.entry);
        self.push(Op::Dispatch {
            pipeline,
            buffers: bound,
            outputs,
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
            // 无需串行等待，提升 GPU 并行度。
            let mut dirty: HashSet<ash::vk::Buffer> = HashSet::new();
            for op in &ops {
                match op {
                    Op::Dispatch {
                        pipeline,
                        buffers,
                        outputs,
                        groups,
                    } => {
                        let mut refs = [buffers[0].buffer(); 8];
                        for (slot, block) in refs.iter_mut().zip(buffers.iter()) {
                            *slot = block.buffer();
                        }
                        let bound = &refs[..buffers.len()];
                        let hazard = bound
                            .iter()
                            .take(buffers.len().saturating_sub(1))
                            .any(|buffer| dirty.contains(&buffer.raw()));
                        if hazard {
                            r.compute_barrier();
                            dirty.clear();
                        }
                        r.dispatch_unordered(pipeline, bound, *groups)?;
                        for (index, buffer) in bound.iter().enumerate() {
                            if (outputs & (1u8 << index)) != 0 {
                                dirty.insert(buffer.raw());
                            }
                        }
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
            // SAFETY: `staging` 刚独占取出，尚未入队或共享给 GPU。
            unsafe { staging.buffer().write_shared(0, bytes) };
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

    /// 常驻显存的原始字节（权重）：经队列批量上传，不进缓冲池。
    fn constant_bytes(&self, bytes: &[u8]) -> Result<Arc<Block>> {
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
            // SAFETY: `staging` 刚独占取出，尚未入队或共享给 GPU。
            unsafe { staging.buffer().write_shared(0, bytes) };
            self.push(Op::Copy {
                source: staging,
                source_offset: 0,
                target: target.clone(),
                target_offset: 0,
                bytes: bytes.len(),
            })?;
        }
        Ok(target)
    }

    /// 常驻显存的数据（权重）：经队列批量上传，不进缓冲池，避免加载时逐张量同步等待。
    pub fn constant(&self, data: &[f32]) -> Result<DeviceArray> {
        let target = self.constant_bytes(bytes_of(data))?;
        Ok(self.array(target, data.len()))
    }

    /// 上传 Q4 权重到显存（64 行一块布局，复用预编译 `MATVEC_Q4_LOADED` 与 `GEMM_Q4`）。
    pub fn upload_q4(&self, matrix: &nncoss_core::Q4Matrix) -> Result<QuantWeight> {
        let (nibbles, meta, scale_offset) = pack_q4_rows(matrix, 0..matrix.rows);
        Ok(QuantWeight(Arc::new(QuantWeightKind::Q4 {
            nibbles: self.constant_bytes(&nibbles)?,
            meta: self.constant_bytes(&meta)?,
            scale_offset,
            rows: matrix.rows,
            columns: matrix.columns,
            groups: matrix.groups(),
        })))
    }

    /// 上传 BF16 权重到显存（列数为 16 的倍数时按 32×16 分块，复用 `BF16_MATVEC`）。
    pub fn upload_bf16(
        &self,
        values: &[nncoss_core::Bf16],
        rows: usize,
        columns: usize,
    ) -> Result<QuantWeight> {
        let tiled = if columns > 0 && columns.is_multiple_of(16) {
            let bits: Vec<u16> = values.iter().map(|value| value.to_bits()).collect();
            let packed = tile_bf16(&bits, rows, columns);
            Some(self.constant_bytes(bytes_of(&packed))?)
        } else {
            None
        };
        Ok(QuantWeight(Arc::new(QuantWeightKind::Bf16 {
            tiled,
            rows,
            columns,
        })))
    }

    /// 上传 Q8 权重到显存（每线程一行布局，复用预编译 `GEMM64`/`GEMM32`）。
    pub fn upload_q8(&self, matrix: &nncoss_core::Q8Matrix) -> Result<QuantWeight> {
        let (rows, columns, block, blocks) =
            (matrix.rows, matrix.columns, matrix.block(), matrix.blocks());
        let width = blocks * block;
        let (row_codes, row_descales) = matrix.row_major();
        let (codes, descales) = pack_q8_rows(&row_codes, &row_descales, rows, width, block);
        Ok(QuantWeight(Arc::new(QuantWeightKind::Q8 {
            codes: self.constant_bytes(&codes)?,
            descales: self.constant_bytes(bytes_of(&descales))?,
            rows,
            columns,
            block,
            blocks,
        })))
    }

    /// 上传原生 GGUF K-Quant 权重（`Q4_K` / `Q5_K` / `Q6_K`）到显存，保留原始压缩字节，
    /// 不再有损重定量化为 Q8(32)。超出 `u32` 字节寻址或非 K-Quant 时返回 `Ok(None)`。
    pub fn upload_kquant(&self, matrix: &nncoss_core::GgufMatrix) -> Result<Option<QuantWeight>> {
        if !matches!(
            matrix.ty,
            nncoss_core::GgmlType::Q4K | nncoss_core::GgmlType::Q5K | nncoss_core::GgmlType::Q6K
        ) || !matrix.columns.is_multiple_of(256)
            || matrix.columns == 0
            || matrix.rows == 0
        {
            return Ok(None);
        }
        let padded_len = matrix.bytes.len().next_multiple_of(4);
        if u32::try_from(padded_len).is_err() {
            return Ok(None);
        }
        let weights = if padded_len == matrix.bytes.len() {
            self.constant_bytes(&matrix.bytes)?
        } else {
            let mut buf = Vec::with_capacity(padded_len);
            buf.extend_from_slice(&matrix.bytes);
            buf.resize(padded_len, 0);
            self.constant_bytes(&buf)?
        };
        Ok(Some(QuantWeight(Arc::new(QuantWeightKind::KQuant {
            ty: matrix.ty,
            weights,
            rows: matrix.rows,
            columns: matrix.columns,
            n_blocks: matrix.columns / 256,
        }))))
    }

    /// 量化线性层 `out = x · Wᵀ (+ bias)`，与 CPU `nncoss_core::q4::linear_many` 逐位一致。
    /// 若当前形状超出预编译内核范围则返回 `Ok(None)`，由调用方回退到 CPU 路径。
    pub fn quant_linear(
        &self,
        x: &DeviceArray,
        weight: &QuantWeight,
        bias: Option<&DeviceArray>,
    ) -> Result<Option<DeviceArray>> {
        match weight.0.as_ref() {
            QuantWeightKind::Q4 {
                nibbles,
                meta,
                scale_offset,
                rows,
                columns,
                groups,
            } => {
                let tokens = x.len / *columns;
                if tokens == 0 || *rows == 0 {
                    return Ok(Some(self.output(0)?));
                }
                let q_groups = groups.div_ceil(64);
                let g_rows = rows.div_ceil(16);
                let g_tokens = tokens.div_ceil(16);
                if q_groups > MAX_GROUPS
                    || tokens > MAX_GROUPS
                    || g_rows > MAX_GROUPS
                    || g_tokens > MAX_GROUPS
                {
                    return Ok(None);
                }
                let Some(words_len) = tokens.checked_mul(*groups).and_then(|v| v.checked_mul(8))
                else {
                    return Ok(None);
                };
                let Some(out_len) = tokens.checked_mul(*rows) else {
                    return Ok(None);
                };
                if u32::try_from(out_len.max(words_len) + 1).is_err() {
                    return Ok(None);
                }
                let words = self.output(words_len)?;
                let scales = self.output(tokens * *groups)?;
                self.dispatch_with_outputs(
                    QUANTIZE_ROWS_Q4,
                    &[Some(&x.block), Some(&words.block), Some(&scales.block)],
                    (1u8 << 1) | (1u8 << 2),
                    &[*columns as u32, *groups as u32, *columns as u32],
                    [q_groups as u32, tokens as u32, 1],
                )?;
                // 单 token 解码优先直走专用 MATVEC_Q4_LOADED（与 CPU 逐位一致，免 16-token GEMM 瓦片浪费）
                let row_blocks = rows.div_ceil(Q4_BLOCK_ROWS);
                if tokens == 1 && *groups <= 192 && row_blocks <= MAX_GROUPS {
                    let output = self.output(*rows)?;
                    let kernel = if self.gpu.integer_dot() {
                        MATVEC_Q4_LOADED_DOT
                    } else {
                        MATVEC_Q4_LOADED
                    };
                    let params = [
                        *rows as u32,
                        *scale_offset as u32,
                        *groups as u32,
                        5u32,
                        u32::from(bias.is_some()),
                        *columns as u32,
                        0,
                        0,
                        0,
                    ];
                    let parameters = self.block(params.len() * 4, Place::Upload)?;
                    // SAFETY: `parameters` 刚独占取出，尚未入队或共享给 GPU。
                    unsafe { parameters.buffer().write_shared(0, bytes_of(&params)) };
                    let dummy = self.dummy()?;
                    let bound = vec![
                        nibbles.clone(),
                        meta.clone(),
                        words.block.clone(),
                        scales.block.clone(),
                        output.block.clone(),
                        bias.map_or_else(|| dummy.clone(), |b| b.block.clone()),
                        parameters,
                        dummy,
                    ];
                    self.dispatch_bound(kernel, bound, 1u8 << 4, [row_blocks as u32, 1, 1])?;
                    return Ok(Some(output));
                }
                let output = self.output(out_len + 1)?;
                let kernel = if self.gpu.integer_dot() {
                    GEMM_Q4_DOT
                } else {
                    GEMM_Q4
                };
                self.dispatch_with_outputs(
                    kernel,
                    &[
                        Some(nibbles),
                        Some(meta),
                        Some(&words.block),
                        Some(&scales.block),
                        Some(&output.block),
                        bias.map(|b| &b.block),
                    ],
                    1u8 << 4,
                    &[
                        *rows as u32,
                        *scale_offset as u32,
                        *groups as u32,
                        u32::from(bias.is_some()),
                        tokens as u32,
                        *rows as u32,
                        out_len as u32,
                    ],
                    [g_rows as u32, g_tokens as u32, 1],
                )?;
                Ok(Some(output.truncate(out_len)))
            }
            QuantWeightKind::Bf16 {
                tiled,
                rows,
                columns,
            } => {
                let tokens = x.len / *columns;
                if tokens == 0 || *rows == 0 {
                    return Ok(Some(self.output(0)?));
                }
                let Some(tiled) = tiled else {
                    return Ok(None);
                };
                let groups_x = rows.div_ceil(32);
                if tokens != 1 || groups_x > MAX_GROUPS {
                    return Ok(None);
                }
                let output = self.output(*rows)?;
                self.dispatch(
                    BF16_MATVEC,
                    &[Some(tiled), Some(&x.block), Some(&output.block)],
                    &[*rows as u32, *columns as u32],
                    [groups_x as u32, 1, 1],
                )?;
                if let Some(bias) = bias {
                    Ok(Some(self.add(&output, bias)?))
                } else {
                    Ok(Some(output))
                }
            }
            QuantWeightKind::Q8 {
                codes,
                descales,
                rows,
                columns,
                block,
                blocks,
            } => {
                let tokens = x.len / *columns;
                if tokens == 0 || *rows == 0 {
                    return Ok(Some(self.output(0)?));
                }
                if *block != 32 && *block != 64 {
                    return Ok(None);
                }
                let g_rows = rows.div_ceil(64);
                let g_tokens = tokens.div_ceil(16);
                let g_cols = columns.div_ceil(64);
                if g_rows > MAX_GROUPS
                    || g_tokens > MAX_GROUPS
                    || g_cols > MAX_GROUPS
                    || tokens > MAX_GROUPS
                {
                    return Ok(None);
                }
                let width = *blocks * *block;
                let Some(out_len) = tokens.checked_mul(*rows) else {
                    return Ok(None);
                };
                let Some(val_len) = tokens.checked_mul(width) else {
                    return Ok(None);
                };
                if u32::try_from(out_len.max(val_len) + 1).is_err() {
                    return Ok(None);
                }
                let shift = if *block == 64 { 6u32 } else { 5u32 };
                let values_gpu = self.output(val_len)?;
                let sums_gpu = self.output(tokens * *blocks)?;
                let scales_gpu = self.output(tokens * *blocks)?;
                self.dispatch_with_outputs(
                    QUANTIZE_ROWS_Q8,
                    &[
                        Some(&x.block),
                        None,
                        Some(&values_gpu.block),
                        Some(&sums_gpu.block),
                        Some(&scales_gpu.block),
                    ],
                    (1u8 << 2) | (1u8 << 3) | (1u8 << 4),
                    &[*columns as u32, 0, shift, width as u32],
                    [g_cols as u32, tokens as u32, 1],
                )?;
                let output = self.output(out_len + 1)?;
                let kernel = match (*block, self.gpu.integer_dot()) {
                    (64, true) => GEMM64_DOT,
                    (64, false) => GEMM64,
                    (32, true) => GEMM32_DOT,
                    _ => GEMM32,
                };
                self.dispatch_with_outputs(
                    kernel,
                    &[
                        Some(codes),
                        Some(descales),
                        Some(&values_gpu.block),
                        Some(&sums_gpu.block),
                        Some(&scales_gpu.block),
                        Some(&output.block),
                        bias.map(|b| &b.block),
                    ],
                    1u8 << 5,
                    &[
                        *rows as u32,
                        *blocks as u32,
                        u32::from(bias.is_some()),
                        tokens as u32,
                        width as u32,
                        *rows as u32,
                        out_len as u32,
                    ],
                    [g_rows as u32, g_tokens as u32, 1],
                )?;
                Ok(Some(output.truncate(out_len)))
            }
            QuantWeightKind::KQuant {
                ty,
                weights,
                rows,
                columns,
                n_blocks,
            } => {
                let tokens = x.len / *columns;
                if tokens == 0 || *rows == 0 {
                    return Ok(Some(self.output(0)?));
                }
                let g_blk = n_blocks.div_ceil(64);
                let g_rows = rows.div_ceil(64);
                if g_blk > MAX_GROUPS || g_rows > MAX_GROUPS || tokens > MAX_GROUPS {
                    return Ok(None);
                }
                let Some(total_blocks) = tokens.checked_mul(*n_blocks) else {
                    return Ok(None);
                };
                let Some(qs_words) = total_blocks.checked_mul(64) else {
                    return Ok(None);
                };
                let Some(out_len) = tokens.checked_mul(*rows) else {
                    return Ok(None);
                };
                if u32::try_from(qs_words.max(out_len).max(total_blocks * 256)).is_err() {
                    return Ok(None);
                }
                let qs = self.output(qs_words)?;
                let bsums = self.output(total_blocks * 8)?;
                let d_act = self.output(total_blocks)?;
                self.dispatch_with_outputs(
                    QUANTIZE_ROWS_Q8K,
                    &[
                        Some(&x.block),
                        Some(&qs.block),
                        Some(&bsums.block),
                        Some(&d_act.block),
                    ],
                    (1u8 << 1) | (1u8 << 2) | (1u8 << 3),
                    &[*n_blocks as u32],
                    [g_blk as u32, tokens as u32, 1],
                )?;
                let output = self.output(out_len)?;
                let kernel = match ty {
                    nncoss_core::GgmlType::Q4K => NN_MATVEC_Q4K,
                    nncoss_core::GgmlType::Q5K => NN_MATVEC_Q5K,
                    nncoss_core::GgmlType::Q6K => NN_MATVEC_Q6K,
                    _ => return Ok(None),
                };
                self.dispatch_with_outputs(
                    kernel,
                    &[
                        Some(weights),
                        Some(&qs.block),
                        Some(&bsums.block),
                        Some(&d_act.block),
                        Some(&output.block),
                        bias.map(|b| &b.block),
                    ],
                    1u8 << 4,
                    &[
                        *rows as u32,
                        *n_blocks as u32,
                        u32::from(bias.is_some()),
                        *rows as u32,
                    ],
                    [g_rows as u32, tokens as u32, 1],
                )?;
                Ok(Some(output))
            }
        }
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

    /// 分组 RMSNorm：每 `group_size` 个元素为一组独立归一化，权重长度须为 `group_size` 的正整数倍。
    pub fn grouped_rms_norm(
        &self,
        x: &DeviceArray,
        group_size: usize,
        weight: &DeviceArray,
        epsilon: f32,
    ) -> Result<DeviceArray> {
        assert!(
            group_size > 0 && group_size <= MAX_ROW,
            "分组归一化的宽度 {group_size} 超出范围"
        );
        assert!(
            weight.len > 0 && weight.len.is_multiple_of(group_size),
            "分组归一化权重长度 {} 不是组宽 {group_size} 的整数倍",
            weight.len
        );
        let groups_per_row = weight.len / group_size;
        let rows = x.len / group_size;
        let output = self.output(x.len)?;
        if rows == 0 {
            return Ok(output);
        }
        let (grid, groups_x) = Self::grid(rows, 1);
        self.dispatch(
            NN_GROUPED_RMS_NORM,
            &[
                Some(&x.block),
                Some(&weight.block),
                None,
                Some(&output.block),
            ],
            &[
                u32_of(rows, "分组行数")?,
                group_size as u32,
                epsilon.to_bits(),
                u32_of(groups_per_row, "每行分组数")?,
                groups_x,
            ],
            grid,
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
            Activation::Identity => return Ok(x.clone()),
            Activation::Relu => NN_RELU,
            Activation::Gelu => NN_GELU,
            Activation::GeluTanh => NN_GELU_TANH,
            Activation::Silu => NN_SILU,
            Activation::Sigmoid => NN_SIGMOID,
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
            Activation::Identity => NN_GATED_IDENTITY,
            Activation::Relu => NN_GATED_RELU,
            Activation::Gelu => NN_GATED_GELU,
            Activation::GeluTanh => NN_GATED_GELU_TANH,
            Activation::Silu => NN_GATED_SILU,
            Activation::Sigmoid => NN_GATED_SIGMOID,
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

    /// 深度可分离二维卷积：`x` 为 `[H][W][C]`，`weight` 为 `[kh][kw][C]`。
    #[allow(clippy::too_many_arguments)]
    pub fn depthwise2d(
        &self,
        x: &DeviceArray,
        weight: &DeviceArray,
        bias: Option<&DeviceArray>,
        (height, width, channels): (usize, usize, usize),
        kernel: (usize, usize),
        (out_height, out_width): (usize, usize),
        stride: (usize, usize),
        padding: (usize, usize),
        dilation: (usize, usize),
    ) -> Result<DeviceArray> {
        let count = out_height * out_width * channels;
        let output = self.output(count)?;
        if count == 0 {
            return Ok(output);
        }
        let (groups, groups_x) = Self::grid(count, 256);
        self.dispatch(
            NN_DEPTHWISE2D,
            &[
                Some(&x.block),
                Some(&weight.block),
                bias.map(|b| &b.block),
                Some(&output.block),
            ],
            &[
                u32_of(count, "输出个数")?,
                groups_x,
                height as u32,
                width as u32,
                channels as u32,
                kernel.0 as u32,
                kernel.1 as u32,
                out_height as u32,
                out_width as u32,
                stride.0 as u32,
                stride.1 as u32,
                padding.0 as u32,
                padding.1 as u32,
                dilation.0 as u32,
                dilation.1 as u32,
                u32::from(bias.is_some()),
            ],
            groups,
        )?;
        Ok(output)
    }

    /// 二维最大池化（`[H][W][C]` → `[oh][ow][C]`）。
    #[allow(clippy::too_many_arguments)]
    pub fn max_pool2d(
        &self,
        x: &DeviceArray,
        (height, width, channels): (usize, usize, usize),
        kernel: (usize, usize),
        (out_height, out_width): (usize, usize),
        stride: (usize, usize),
        padding: (usize, usize),
    ) -> Result<DeviceArray> {
        let count = out_height * out_width * channels;
        let output = self.output(count)?;
        if count == 0 {
            return Ok(output);
        }
        let (groups, groups_x) = Self::grid(count, 256);
        self.dispatch(
            NN_MAX_POOL2D,
            &[Some(&x.block), Some(&output.block)],
            &[
                u32_of(count, "输出个数")?,
                groups_x,
                height as u32,
                width as u32,
                channels as u32,
                kernel.0 as u32,
                kernel.1 as u32,
                out_width as u32,
                stride.0 as u32,
                stride.1 as u32,
                padding.0 as u32,
                padding.1 as u32,
            ],
            groups,
        )?;
        Ok(output)
    }

    /// 二维平均池化（`[H][W][C]` → `[oh][ow][C]`）。
    #[allow(clippy::too_many_arguments)]
    pub fn avg_pool2d(
        &self,
        x: &DeviceArray,
        (height, width, channels): (usize, usize, usize),
        kernel: (usize, usize),
        (out_height, out_width): (usize, usize),
        stride: (usize, usize),
        padding: (usize, usize),
        count_include_pad: bool,
    ) -> Result<DeviceArray> {
        let count = out_height * out_width * channels;
        let output = self.output(count)?;
        if count == 0 {
            return Ok(output);
        }
        let (groups, groups_x) = Self::grid(count, 256);
        self.dispatch(
            NN_AVG_POOL2D,
            &[Some(&x.block), Some(&output.block)],
            &[
                u32_of(count, "输出个数")?,
                groups_x,
                height as u32,
                width as u32,
                channels as u32,
                kernel.0 as u32,
                kernel.1 as u32,
                out_width as u32,
                stride.0 as u32,
                stride.1 as u32,
                padding.0 as u32,
                padding.1 as u32,
                u32::from(count_include_pad),
            ],
            groups,
        )?;
        Ok(output)
    }

    /// 二维全局平均池化（`[spatial][channels]` → `[channels]`）。
    pub fn global_avg_pool2d(
        &self,
        x: &DeviceArray,
        spatial: usize,
        channels: usize,
    ) -> Result<DeviceArray> {
        let output = self.output(channels)?;
        if channels == 0 {
            return Ok(output);
        }
        let (groups, groups_x) = Self::grid(channels, 256);
        self.dispatch(
            NN_GLOBAL_AVG_POOL2D,
            &[Some(&x.block), Some(&output.block)],
            &[
                u32_of(channels, "通道数")?,
                groups_x,
                u32_of(spatial, "空间数")?,
            ],
            groups,
        )?;
        Ok(output)
    }

    /// 二维最近邻整数倍上采样（`[H][W][C]` → `[H*sh][W*sw][C]`）。
    pub fn upsample2d(
        &self,
        x: &DeviceArray,
        (height, width, channels): (usize, usize, usize),
        scale: (usize, usize),
    ) -> Result<DeviceArray> {
        let (oh, ow) = (height * scale.0, width * scale.1);
        let count = oh * ow * channels;
        let output = self.output(count)?;
        if count == 0 {
            return Ok(output);
        }
        let (groups, groups_x) = Self::grid(count, 256);
        self.dispatch(
            NN_UPSAMPLE2D,
            &[Some(&x.block), Some(&output.block)],
            &[
                u32_of(count, "输出个数")?,
                groups_x,
                width as u32,
                channels as u32,
                ow as u32,
                scale.0 as u32,
                scale.1 as u32,
            ],
            groups,
        )?;
        Ok(output)
    }

    /// 标准对齐版 RoIAlign（`rois` 按 `[R][4]` 的 `[x1, y1, x2, y2]` 上传）。
    #[allow(clippy::too_many_arguments)]
    pub fn roi_align2d(
        &self,
        feature: &DeviceArray,
        (height, width, channels): (usize, usize, usize),
        rois: &[f32],
        (out_h, out_w): (usize, usize),
        sampling_ratio: usize,
    ) -> Result<DeviceArray> {
        let num_rois = rois.len() / 4;
        let count = num_rois * out_h * out_w * channels;
        let output = self.output(count)?;
        if count == 0 || height == 0 || width == 0 {
            return Ok(output);
        }
        let rois_gpu = self.upload(rois)?;
        let (groups, groups_x) = Self::grid(count, 256);
        self.dispatch(
            NN_ROI_ALIGN2D,
            &[
                Some(&feature.block),
                Some(&rois_gpu.block),
                Some(&output.block),
            ],
            &[
                u32_of(count, "输出个数")?,
                groups_x,
                height as u32,
                width as u32,
                channels as u32,
                out_h as u32,
                out_w as u32,
                sampling_ratio as u32,
            ],
            groups,
        )?;
        Ok(output)
    }

    /// 通道切片：`[rows][src_c]` → `[rows][dst_c]`（从 `src_offset` 起）。
    pub fn slice_channels(
        &self,
        x: &DeviceArray,
        rows: usize,
        src_c: usize,
        dst_c: usize,
        src_offset: usize,
    ) -> Result<DeviceArray> {
        let count = rows * dst_c;
        let output = self.output(count)?;
        if count == 0 {
            return Ok(output);
        }
        let (groups, groups_x) = Self::grid(count, 256);
        self.dispatch(
            NN_SLICE_CHANNELS,
            &[Some(&x.block), Some(&output.block)],
            &[
                u32_of(count, "输出个数")?,
                groups_x,
                src_c as u32,
                dst_c as u32,
                src_offset as u32,
            ],
            groups,
        )?;
        Ok(output)
    }

    /// 通道拼接：将多个同空间行数 `[rows][C_i]` 的显存数组拼接为 `[rows][Σ C_i]`。
    pub fn concat_channels(
        &self,
        inputs: &[(&DeviceArray, usize)],
        rows: usize,
    ) -> Result<DeviceArray> {
        let total_c: usize = inputs.iter().map(|(_, c)| *c).sum();
        let output = self.output(rows * total_c)?;
        if rows == 0 || total_c == 0 {
            return Ok(output);
        }
        let mut offset = 0usize;
        for &(arr, src_c) in inputs {
            let count = rows * src_c;
            if count > 0 {
                let (groups, groups_x) = Self::grid(count, 256);
                self.dispatch(
                    NN_SCATTER_CHANNELS,
                    &[Some(&arr.block), Some(&output.block)],
                    &[
                        u32_of(count, "输出个数")?,
                        groups_x,
                        src_c as u32,
                        total_c as u32,
                        offset as u32,
                    ],
                    groups,
                )?;
            }
            offset += src_c;
        }
        Ok(output)
    }

    /// 通用 GroupNorm（`[spatial][channels]`，支持任意空间尺寸，64 路归约与 CPU 逐位一致）。
    #[allow(clippy::too_many_arguments)]
    pub fn group_norm(
        &self,
        x: &DeviceArray,
        spatial: usize,
        channels: usize,
        groups: usize,
        weight: Option<&DeviceArray>,
        bias: Option<&DeviceArray>,
        eps: f32,
    ) -> Result<DeviceArray> {
        let output = self.output(spatial * channels)?;
        if spatial == 0 || channels == 0 {
            return Ok(output);
        }
        assert!(
            groups > 0 && channels.is_multiple_of(groups),
            "GroupNorm 分组无效"
        );
        assert!(groups <= MAX_GROUPS, "GroupNorm 分组数超出上限");
        let flags = u32::from(weight.is_some()) | (u32::from(bias.is_some()) << 1);
        self.dispatch(
            NN_GROUP_NORM,
            &[
                Some(&x.block),
                weight.map(|w| &w.block),
                bias.map(|b| &b.block),
                Some(&output.block),
            ],
            &[
                u32_of(spatial, "空间数")?,
                channels as u32,
                (channels / groups) as u32,
                eps.to_bits(),
                flags,
            ],
            [groups as u32, 1, 1],
        )?;
        Ok(output)
    }
}

/// 将 `Q4Matrix` 的 `rows` 行区间改排为 64 行一块的 GPU 布局（供 `MATVEC_Q4_LOADED` 与 `GEMM_Q4` 共用）。
pub(crate) fn pack_q4_rows(
    matrix: &nncoss_core::Q4Matrix,
    rows: std::ops::Range<usize>,
) -> (Vec<u8>, Vec<u8>, usize) {
    let count = rows.len();
    let groups = matrix.groups();
    let padded = count.div_ceil(Q4_BLOCK_ROWS) * Q4_BLOCK_ROWS;
    let n_blocks = padded / Q4_BLOCK_ROWS;
    let items = n_blocks * groups;
    let mut nibbles = vec![0x88u8; items * Q4_BLOCK_ROWS * 16];
    let mut meta = vec![0u8; (items * Q4_BLOCK_ROWS).next_multiple_of(4)];
    let mut scales = vec![0.0f32; padded];
    let nib_ptr = nncoss_core::pool::SharedPtr(nibbles.as_mut_ptr());
    let meta_ptr = nncoss_core::pool::SharedPtr(meta.as_mut_ptr());
    let scale_ptr = nncoss_core::pool::SharedPtr(scales.as_mut_ptr());
    let run_block = |block: usize| {
        let base_local = block * Q4_BLOCK_ROWS;
        let end_local = (base_local + Q4_BLOCK_ROWS).min(count);
        for local_row in base_local..end_local {
            let src_row = rows.start + local_row;
            let slot = local_row - base_local;
            let (row_codes, row_nibbles) = (matrix.row_codes(src_row), matrix.row_nibbles(src_row));
            for group in 0..groups {
                let item = block * groups + group;
                let target = (item * Q4_BLOCK_ROWS + slot) * 16;
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        row_nibbles[group * 16..].as_ptr(),
                        nib_ptr.get().add(target),
                        16,
                    );
                    *meta_ptr.get().add(item * Q4_BLOCK_ROWS + slot) = row_codes[group];
                }
            }
            unsafe {
                *scale_ptr.get().add(local_row) = matrix.row_scale(src_row);
            }
        }
    };
    if n_blocks >= 4 && count * groups >= 2048 {
        nncoss_core::pool::parallel_for(n_blocks, &run_block);
    } else {
        for block in 0..n_blocks {
            run_block(block);
        }
    }
    let scale_offset = meta.len() / 4;
    meta.extend_from_slice(bytes_of(&scales));
    (nibbles, meta, scale_offset)
}

/// 预录制单 token GPU 运行器复用的激活量化临时缓冲（受 `Mutex` 保护，零逐 token 堆分配）。
#[derive(Default)]
struct RunnerScratch {
    act: nncoss_core::q8::Activation8,
    values: Vec<f32>,
    sums: Vec<f32>,
}

/// 异步在途 GPU 执行句柄（RAII）：持有运行器锁并在 `collect` 或提前 `Drop` 时确保栅栏完成，
/// 从类型系统杜绝命令缓冲并发重用，同时允许调用方在 `launch_async` 与 `collect` 之间满载执行 CPU 计算。
pub struct PendingGpu<'a> {
    gpu: &'a Gpu,
    recording: &'a Recording,
    output_host: &'a Buffer,
    out_len: usize,
    _guard: std::sync::MutexGuard<'a, RunnerScratch>,
    finished: bool,
}

impl PendingGpu<'_> {
    /// 等待 GPU 完成并将结果读入 `dst`（长度须等于运行器输出行数）。
    pub fn collect(mut self, dst: &mut [f32]) -> Result<()> {
        assert_eq!(dst.len(), self.out_len, "PendingGpu::collect 输出长度不符");
        self.gpu.wait(self.recording)?;
        self.finished = true;
        self.output_host.read_f32(0, dst);
        Ok(())
    }
}

impl Drop for PendingGpu<'_> {
    fn drop(&mut self) {
        if !self.finished {
            let _ = self.gpu.wait(self.recording);
        }
    }
}

enum MatvecInputKind {
    Q4 {
        x_host: Buffer,
    },
    Q8 {
        block: usize,
        values_host: Buffer,
        scales_host: Buffer,
    },
}

/// 预录制单 token GPU 矩阵乘向量运行器（支持 `Q4` 与 `Q8(32|64)`，零逐 token 录制与分配开销）。
///
/// 专为 CPU + GPU 协同设计：一次 `launch_async` 仅写几 KiB 主机映射缓冲并提交预录制命令缓冲
/// （约数十微秒），随后 CPU 可立即满核并行计算另一半行或另一路投影，最后 `collect` 取回结果。
pub struct GpuMatvecRunner {
    gpu: Gpu,
    rows: usize,
    columns: usize,
    input: MatvecInputKind,
    output_host: Buffer,
    recording: Recording,
    /// 保持录制命令引用的常驻显存资源存活。
    _resources: Vec<Buffer>,
    _pipelines: Vec<Arc<Pipeline>>,
    scratch: Mutex<RunnerScratch>,
}

impl GpuMatvecRunner {
    /// 为 `Q4Matrix` 的 `rows` 行区间构造预录制异步 GPU 运行器（`QUANTIZE_ROWS_Q4 + MATVEC_Q4_LOADED`）。
    pub fn from_q4_rows(
        gpu: &Gpu,
        matrix: &nncoss_core::Q4Matrix,
        rows: std::ops::Range<usize>,
        bias: Option<&[f32]>,
    ) -> Result<Self> {
        let count = rows.len();
        let columns = matrix.columns;
        let groups = matrix.groups();
        let row_blocks = count.div_ceil(Q4_BLOCK_ROWS);
        if count == 0 || columns == 0 || groups > 192 || row_blocks > MAX_GROUPS {
            return Err(Error("GpuMatvecRunner(Q4)：维度超出预编译内核范围".into()));
        }
        let (nibbles_bytes, meta_bytes, scale_offset) = pack_q4_rows(matrix, rows.clone());
        let (nibbles, meta) = gpu.upload_pair(&nibbles_bytes, &meta_bytes)?;
        let x_host = gpu.host_buffer(columns * 4)?;
        let x_dev = gpu.buffer(columns * 4)?;
        let words_dev = gpu.buffer(groups * 8 * 4)?;
        let scales_dev = gpu.buffer(groups * 4)?;
        let out_dev = gpu.buffer(count * 4)?;
        let output_host = gpu.readback_buffer(count * 4)?;
        let dummy = gpu.zeroed(16)?;
        let bias_buf = match bias {
            Some(b) => Some(gpu.upload(bytes_of(&b[rows]))?),
            None => None,
        };
        let q_params = gpu.upload(bytes_of(&[columns as u32, groups as u32, columns as u32]))?;
        let mv_params = gpu.upload(bytes_of(&[
            count as u32,
            scale_offset as u32,
            groups as u32,
            5u32,
            u32::from(bias_buf.is_some()),
            columns as u32,
            0,
            0,
            0,
        ]))?;
        let p_quant = gpu.cached_pipeline(QUANTIZE_ROWS_Q4)?;
        let p_mv = gpu.cached_pipeline(if gpu.integer_dot() {
            MATVEC_Q4_LOADED_DOT
        } else {
            MATVEC_Q4_LOADED
        })?;
        let bias_ref = bias_buf.as_ref().unwrap_or(&dummy);
        let recording = gpu.record(2, |r| {
            r.copy(&x_host, &x_dev, columns * 4);
            r.dispatch(
                &p_quant,
                &[&x_dev, &words_dev, &scales_dev, &q_params],
                [groups.div_ceil(64) as u32, 1, 1],
            )?;
            r.dispatch(
                &p_mv,
                &[
                    &nibbles,
                    &meta,
                    &words_dev,
                    &scales_dev,
                    &out_dev,
                    bias_ref,
                    &mv_params,
                    &dummy,
                ],
                [row_blocks as u32, 1, 1],
            )?;
            r.copy(&out_dev, &output_host, count * 4);
            Ok(())
        })?;
        let mut resources = vec![
            nibbles, meta, x_dev, words_dev, scales_dev, out_dev, dummy, q_params, mv_params,
        ];
        if let Some(b) = bias_buf {
            resources.push(b);
        }
        Ok(Self {
            gpu: gpu.clone(),
            rows: count,
            columns,
            input: MatvecInputKind::Q4 { x_host },
            output_host,
            recording,
            _resources: resources,
            _pipelines: vec![p_quant, p_mv],
            scratch: Mutex::new(RunnerScratch::default()),
        })
    }

    /// 为 `Q8Matrix` 的 `rows` 行区间构造预录制异步 GPU 运行器（`MATVEC_LOADED32/64`，与 CPU 逐位一致）。
    pub fn from_q8_rows(
        gpu: &Gpu,
        matrix: &nncoss_core::Q8Matrix,
        rows: std::ops::Range<usize>,
        bias: Option<&[f32]>,
    ) -> Result<Self> {
        let count = rows.len();
        let columns = matrix.columns;
        let block = matrix.block();
        let blocks = matrix.blocks();
        let width = blocks * block;
        let (all_codes, all_descales) = matrix.row_major();
        let slice_codes = &all_codes[rows.start * width..rows.end * width];
        let slice_descales = &all_descales[rows.start * blocks..rows.end * blocks];
        let slice_bias = bias.map(|b| &b[rows]);
        Self::from_q8_raw(
            gpu,
            slice_codes,
            slice_descales,
            count,
            columns,
            block,
            slice_bias,
        )
    }

    /// 由行主序 INT8 `(codes, descales)` 构造预录制异步 GPU 运行器（支持 `GgufMatrix` 实时无损转 `Q8(32)`）。
    pub fn from_q8_raw(
        gpu: &Gpu,
        codes: &[i8],
        descales: &[f32],
        rows: usize,
        columns: usize,
        block: usize,
        bias: Option<&[f32]>,
    ) -> Result<Self> {
        if rows == 0 || columns == 0 || (block != 32 && block != 64) {
            return Err(Error("GpuMatvecRunner(Q8)：维度或块长不受支持".into()));
        }
        let blocks = columns.div_ceil(block);
        let width = blocks * block;
        let group_rows = crate::llm::rows_per_group(blocks);
        if group_rows * blocks > 2048 || width > 6144 {
            return Err(Error("GpuMatvecRunner(Q8)：列宽超出预编译内核上限".into()));
        }
        let padded_rows = rows.div_ceil(group_rows) * group_rows;
        let row_shift = group_rows.trailing_zeros();
        let groups_x = padded_rows >> row_shift;
        if groups_x > MAX_GROUPS {
            return Err(Error("GpuMatvecRunner(Q8)：行数超出最大网格限制".into()));
        }
        let (tiled_codes, tiled_descales) =
            crate::llm::tile_int8_raw(codes, descales, rows, width, block, group_rows);
        let (codes_dev, descales_dev) = gpu.upload_pair(&tiled_codes, bytes_of(&tiled_descales))?;
        let values_host = gpu.host_buffer(width * 4)?;
        let scales_host = gpu.host_buffer(blocks * 4)?;
        let values_dev = gpu.buffer(width * 4)?;
        let scales_dev = gpu.buffer(blocks * 4)?;
        let out_dev = gpu.buffer(rows * 4)?;
        let output_host = gpu.readback_buffer(rows * 4)?;
        let dummy = gpu.zeroed(16)?;
        let bias_buf = match bias {
            Some(b) => Some(gpu.upload(bytes_of(b))?),
            None => None,
        };
        let mv_params = gpu.upload(bytes_of(&[
            rows as u32,
            row_shift,
            blocks as u32,
            block.trailing_zeros(),
            u32::from(bias_buf.is_some()),
            columns as u32,
            0,
            0,
            0,
        ]))?;
        let kernel = match (block, gpu.integer_dot()) {
            (32, true) => MATVEC_LOADED32_DOT,
            (32, false) => MATVEC_LOADED32,
            (64, true) => MATVEC_LOADED_DOT,
            _ => MATVEC_LOADED,
        };
        let p_mv = gpu.cached_pipeline(kernel)?;
        let bias_ref = bias_buf.as_ref().unwrap_or(&dummy);
        let recording = gpu.record(1, |r| {
            r.copy(&values_host, &values_dev, width * 4);
            r.copy(&scales_host, &scales_dev, blocks * 4);
            r.dispatch(
                &p_mv,
                &[
                    &codes_dev,
                    &descales_dev,
                    &values_dev,
                    &scales_dev,
                    &out_dev,
                    bias_ref,
                    &mv_params,
                    &dummy,
                ],
                [groups_x as u32, 1, 1],
            )?;
            r.copy(&out_dev, &output_host, rows * 4);
            Ok(())
        })?;
        let mut resources = vec![
            codes_dev,
            descales_dev,
            values_dev,
            scales_dev,
            out_dev,
            dummy,
            mv_params,
        ];
        if let Some(b) = bias_buf {
            resources.push(b);
        }
        Ok(Self {
            gpu: gpu.clone(),
            rows,
            columns,
            input: MatvecInputKind::Q8 {
                block,
                values_host,
                scales_host,
            },
            output_host,
            recording,
            _resources: resources,
            _pipelines: vec![p_mv],
            scratch: Mutex::new(RunnerScratch {
                act: nncoss_core::q8::Activation8::default(),
                values: Vec::with_capacity(width),
                sums: Vec::with_capacity(blocks),
            }),
        })
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn columns(&self) -> usize {
        self.columns
    }

    /// 非阻塞提交单 token GPU 矩阵乘向量，返回 RAII [`PendingGpu`] 句柄。
    pub fn launch_async(&self, x: &[f32]) -> Result<PendingGpu<'_>> {
        assert_eq!(x.len(), self.columns, "GpuMatvecRunner 输入列数不符");
        let mut guard = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        match &self.input {
            MatvecInputKind::Q4 { x_host } => {
                // SAFETY: `guard` 锁定 `scratch`，在本次异步提交完成前独占 `x_host`。
                unsafe { x_host.write_shared(0, bytes_of(x)) };
            }
            MatvecInputKind::Q8 {
                block,
                values_host,
                scales_host,
                ..
            } => {
                let s = &mut *guard;
                s.act.quantize(x, *block);
                s.values.clear();
                s.sums.clear();
                s.act.write_codes_f32(&mut s.values, &mut s.sums);
                // SAFETY: `guard` 锁定 `scratch`，在本次异步提交完成前独占输入暂存缓冲。
                unsafe {
                    values_host.write_shared(0, bytes_of(&s.values));
                    scales_host.write_shared(0, bytes_of(s.act.descales()));
                }
            }
        }
        self.gpu.submit_async(&self.recording)?;
        Ok(PendingGpu {
            gpu: &self.gpu,
            recording: &self.recording,
            output_host: &self.output_host,
            out_len: self.rows,
            _guard: guard,
            finished: false,
        })
    }
}

/// 预录制单 token GPU SwiGLU MLP 运行器（`MATVEC_LOADED32(gate+up) → SWIGLU_ROWS → MATVEC_LOADED32(down)`）。
///
/// 仅需一次非阻塞 `launch_async`，即可在 AMD 独显上独立完成整层 `SharedExpert`（含 SwiGLU 与中间激活量化），
/// 令 6 核 CPU 同时满载计算 8 个路由专家，彻底隐藏共享专家延迟。
pub struct GpuSwiGluRunner {
    gpu: Gpu,
    hidden: usize,
    block: usize,
    values_host: Buffer,
    scales_host: Buffer,
    output_host: Buffer,
    recording: Recording,
    _resources: Vec<Buffer>,
    _pipelines: Vec<Arc<Pipeline>>,
    scratch: Mutex<RunnerScratch>,
}

impl GpuSwiGluRunner {
    /// 由行主序 INT8（块长 32 或 64）的拼接 `gate_up`（`[2*intermediate][hidden]`）与 `down`（`[hidden][intermediate]`）
    /// 构造预录制异步 GPU SwiGLU 运行器。
    #[allow(clippy::too_many_arguments)]
    pub fn from_q8_raw(
        gpu: &Gpu,
        gate_up_codes: &[i8],
        gate_up_descales: &[f32],
        down_codes: &[i8],
        down_descales: &[f32],
        hidden: usize,
        intermediate: usize,
        block: usize,
    ) -> Result<Self> {
        if hidden == 0 || intermediate == 0 || (block != 32 && block != 64) {
            return Err(Error("GpuSwiGluRunner：维度或块长不受支持".into()));
        }
        let blocks_h = hidden.div_ceil(block);
        let width_h = blocks_h * block;
        let blocks_i = intermediate.div_ceil(block);
        let width_i = blocks_i * block;
        let gu_group_rows = crate::llm::rows_per_group(blocks_h);
        let dn_group_rows = crate::llm::rows_per_group(blocks_i);
        if gu_group_rows * blocks_h > 2048
            || dn_group_rows * blocks_i > 2048
            || width_h > 6144
            || width_i > 6144
        {
            return Err(Error("GpuSwiGluRunner：维度超出预编译内核上限".into()));
        }
        let gu_rows = 2 * intermediate;
        let (gu_tiled, gu_desc) = crate::llm::tile_int8_raw(
            gate_up_codes,
            gate_up_descales,
            gu_rows,
            width_h,
            block,
            gu_group_rows,
        );
        let (dn_tiled, dn_desc) = crate::llm::tile_int8_raw(
            down_codes,
            down_descales,
            hidden,
            width_i,
            block,
            dn_group_rows,
        );
        let (gu_codes_dev, gu_desc_dev) = gpu.upload_pair(&gu_tiled, bytes_of(&gu_desc))?;
        let (dn_codes_dev, dn_desc_dev) = gpu.upload_pair(&dn_tiled, bytes_of(&dn_desc))?;

        let values_host = gpu.host_buffer(width_h * 4)?;
        let scales_host = gpu.host_buffer(blocks_h * 4)?;
        let values_dev = gpu.buffer(width_h * 4)?;
        let scales_dev = gpu.buffer(blocks_h * 4)?;
        let gate_up_dev = gpu.buffer(gu_rows * 4)?;
        let mid_values_dev = gpu.buffer(width_i * 4)?;
        let mid_sums_dev = gpu.buffer(blocks_i * 4)?;
        let mid_scales_dev = gpu.buffer(blocks_i * 4)?;
        let out_dev = gpu.buffer(hidden * 4)?;
        let output_host = gpu.readback_buffer(hidden * 4)?;
        let dummy = gpu.zeroed(16)?;

        let block_shift = block.trailing_zeros();
        let gu_row_shift = gu_group_rows.trailing_zeros();
        let dn_row_shift = dn_group_rows.trailing_zeros();
        let gu_groups = (gu_rows.div_ceil(gu_group_rows) * gu_group_rows) >> gu_row_shift;
        let dn_groups = (hidden.div_ceil(dn_group_rows) * dn_group_rows) >> dn_row_shift;

        let gu_params = gpu.upload(bytes_of(&[
            gu_rows as u32,
            gu_row_shift,
            blocks_h as u32,
            block_shift,
            0,
            hidden as u32,
            0,
            0,
            0,
        ]))?;
        let swiglu_params = gpu.upload(bytes_of(&[
            intermediate as u32,
            0,
            block_shift,
            width_i as u32,
        ]))?;
        let dn_params = gpu.upload(bytes_of(&[
            hidden as u32,
            dn_row_shift,
            blocks_i as u32,
            block_shift,
            0,
            intermediate as u32,
            0,
            0,
            0,
        ]))?;

        let mv_kernel = match (block, gpu.integer_dot()) {
            (32, true) => MATVEC_LOADED32_DOT,
            (32, false) => MATVEC_LOADED32,
            (64, true) => MATVEC_LOADED_DOT,
            _ => MATVEC_LOADED,
        };
        let p_mv = gpu.cached_pipeline(mv_kernel)?;
        let p_swiglu = gpu.cached_pipeline(SWIGLU_ROWS)?;
        let recording = gpu.record(3, |r| {
            r.copy(&values_host, &values_dev, width_h * 4);
            r.copy(&scales_host, &scales_dev, blocks_h * 4);
            r.dispatch(
                &p_mv,
                &[
                    &gu_codes_dev,
                    &gu_desc_dev,
                    &values_dev,
                    &scales_dev,
                    &gate_up_dev,
                    &dummy,
                    &gu_params,
                    &dummy,
                ],
                [gu_groups as u32, 1, 1],
            )?;
            r.dispatch(
                &p_swiglu,
                &[
                    &gate_up_dev,
                    &dummy,
                    &mid_values_dev,
                    &mid_sums_dev,
                    &mid_scales_dev,
                    &swiglu_params,
                ],
                [intermediate.div_ceil(64) as u32, 1, 1],
            )?;
            r.dispatch(
                &p_mv,
                &[
                    &dn_codes_dev,
                    &dn_desc_dev,
                    &mid_values_dev,
                    &mid_scales_dev,
                    &out_dev,
                    &dummy,
                    &dn_params,
                    &dummy,
                ],
                [dn_groups as u32, 1, 1],
            )?;
            r.copy(&out_dev, &output_host, hidden * 4);
            Ok(())
        })?;
        Ok(Self {
            gpu: gpu.clone(),
            hidden,
            block,
            values_host,
            scales_host,
            output_host,
            recording,
            _resources: vec![
                gu_codes_dev,
                gu_desc_dev,
                dn_codes_dev,
                dn_desc_dev,
                values_dev,
                scales_dev,
                gate_up_dev,
                mid_values_dev,
                mid_sums_dev,
                mid_scales_dev,
                out_dev,
                dummy,
                gu_params,
                swiglu_params,
                dn_params,
            ],
            _pipelines: vec![p_mv, p_swiglu],
            scratch: Mutex::new(RunnerScratch {
                act: nncoss_core::q8::Activation8::default(),
                values: Vec::with_capacity(width_h),
                sums: Vec::with_capacity(blocks_h),
            }),
        })
    }

    /// 非阻塞提交单 token GPU SwiGLU 计算，返回 RAII [`PendingGpu`] 句柄。
    pub fn launch_async(&self, x: &[f32]) -> Result<PendingGpu<'_>> {
        assert_eq!(x.len(), self.hidden, "GpuSwiGluRunner 输入长度不符");
        let mut guard = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        let s = &mut *guard;
        s.act.quantize(x, self.block);
        s.values.clear();
        s.sums.clear();
        s.act.write_codes_f32(&mut s.values, &mut s.sums);
        // SAFETY: `guard` 锁定 `scratch`，在本次异步提交完成前独占输入暂存缓冲。
        unsafe {
            self.values_host.write_shared(0, bytes_of(&s.values));
            self.scales_host.write_shared(0, bytes_of(s.act.descales()));
        }
        self.gpu.submit_async(&self.recording)?;
        Ok(PendingGpu {
            gpu: &self.gpu,
            recording: &self.recording,
            output_host: &self.output_host,
            out_len: self.hidden,
            _guard: guard,
            finished: false,
        })
    }
}
