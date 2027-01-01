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
    MATVEC_Q4_LOADED, MATVEC_Q4_LOADED_DOT, NN_ADD, NN_ADD_SCALED, NN_ATTENTION, NN_ATTENTION_FAST,
    NN_ATTENTION_TILED, NN_ATTENTION_TILED_FAST, NN_ATTENTION_TILED64, NN_ATTENTION_TILED64_FAST,
    NN_AVG_POOL2D, NN_CLAMP, NN_CONV1D_SINGLE, NN_DELTANET_STEP, NN_DEPTHWISE1D, NN_DEPTHWISE2D,
    NN_GATED_GELU, NN_GATED_GELU_TANH, NN_GATED_IDENTITY, NN_GATED_RELU, NN_GATED_SIGMOID,
    NN_GATED_SILU, NN_GELU, NN_GELU_TANH, NN_GEMM, NN_GEMM_CONV1D, NN_GEMM_CONV2D,
    NN_GEMM_CONV2D_BATCH, NN_GEMM_CONV2D_BATCH_FAST, NN_GEMM_CONV2D_FAST, NN_GEMM_FAST,
    NN_GLOBAL_AVG_POOL2D, NN_GROUP_NORM, NN_GROUPED_RMS_NORM, NN_LAYER_NORM, NN_LAYER_NORM_FAST,
    NN_MATVEC_Q4K, NN_MATVEC_Q5K, NN_MATVEC_Q6K, NN_MAX_POOL2D, NN_OVERLAP_ADD, NN_RELU,
    NN_RMS_NORM, NN_RMS_NORM_FAST, NN_ROI_ALIGN2D, NN_ROPE, NN_SCATTER_CHANNELS, NN_SIGMOID,
    NN_SILU, NN_SLICE_CHANNELS, NN_SNAKE, NN_UPSAMPLE2D, Pipeline, Precision, QUANTIZE_ROWS_Q4,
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
    free: Mutex<FreeBuffers>,
}

#[derive(Default)]
struct FreeBuffers {
    bins: HashMap<(Place, usize), Vec<Buffer>>,
    bytes: usize,
}

impl FreeBuffers {
    fn take(&mut self, place: Place, class: usize) -> Option<Buffer> {
        let buffer = self.bins.get_mut(&(place, class))?.pop()?;
        self.bytes -= class;
        Some(buffer)
    }
    fn recycle(&mut self, place: Place, class: usize, buffer: Buffer) {
        // Keep one batch plus scratch for changing expert counts; never retain
        // all high-water marks for unrelated shapes for the entire session.
        const FREE_LIMIT: usize = MAX_PENDING_BYTES + (256 << 20);
        if class <= FREE_LIMIT - self.bytes {
            self.bins.entry((place, class)).or_default().push(buffer);
            self.bytes += class;
        }
    }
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
            free.recycle(self.place, self.class, buffer);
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

/// 一次前向中共享同一输入的多路投影。输入在这组投影完成前不得原地修改。
/// 量化结果不跨层或跨步保存，避免复用缓冲区时误读过期数据。
pub struct ProjectionInput<'a> {
    values: &'a DeviceArray,
    blocks: std::cell::OnceCell<ActivationBlocks>,
}

/// 原生 K-Quant 投影所需的 Q8_K 编码、分组和与尺度。
pub struct ActivationBlocks {
    pub codes: DeviceArray,
    pub sums: DeviceArray,
    pub scales: DeviceArray,
}

impl<'a> ProjectionInput<'a> {
    pub fn new(values: &'a DeviceArray) -> Self {
        Self {
            values,
            blocks: std::cell::OnceCell::new(),
        }
    }

    pub fn values(&self) -> &'a DeviceArray {
        self.values
    }

    pub fn q8k(&self, width: usize) -> Result<&ActivationBlocks> {
        let x = self.values;
        if width == 0
            || !width.is_multiple_of(256)
            || x.is_empty()
            || !x.len.is_multiple_of(width)
            || x.len > u32::MAX as usize
            || width.div_ceil(256 * 64) > MAX_GROUPS
            || x.len / width > MAX_GROUPS
        {
            return Err(Error("invalid Q8_K activation shape".into()));
        }
        if let Some(blocks) = self.blocks.get() {
            return Ok(blocks);
        }
        let ctx = x.context();
        let n = x.len / 256;
        let per_row = width / 256;
        let codes = ctx.output(n * 64)?;
        let sums = ctx.output(n * 8)?;
        let scales = ctx.output(n)?;
        ctx.dispatch_with_outputs(
            QUANTIZE_ROWS_Q8K,
            &[
                Some(&x.block),
                Some(&codes.block),
                Some(&sums.block),
                Some(&scales.block),
            ],
            0b1110,
            &[per_row as u32],
            [per_row.div_ceil(64) as u32, (x.len / width) as u32, 1],
        )?;
        Ok(self.blocks.get_or_init(|| ActivationBlocks {
            codes,
            sums,
            scales,
        }))
    }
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
        entry: &'static str,
        pipeline: Arc<Pipeline>,
        buffers: Vec<Arc<Block>>,
        /// 写入绑定位掩码（第 i 位为 1 表示该绑定被内核写入，用于精确插入屏障）。
        outputs: u8,
        groups: [u32; 3],
    },
    UploadRegions {
        staging: Arc<Block>,
        target: Arc<Block>,
        regions: Vec<ash::vk::BufferCopy>,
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
    failed: bool,
    ops: Vec<Op>,
    dispatches: usize,
    /// 上次提交以来借出的缓冲区字节数，包含从池中复用的块。
    allocated: usize,
}

static NEXT_CONTEXT_ID: AtomicU64 = AtomicU64::new(1);

/// 一块 GPU 上运行各种层的环境：管线、缓冲池与命令队列。多个线程可以同时使用。
pub struct Context {
    id: u64,
    gpu: Gpu,
    completed: Mutex<HashMap<&'static str, u64>>,
    spill_bytes: AtomicU64,
    pipelines: Mutex<HashMap<&'static str, Arc<Pipeline>>>,
    pool: Arc<Pool>,
    queue: Mutex<Queue>,
    /// 提交时持有：一次提交完成之前不开始下一次，并复用持久命令池/描述符池/栅栏。
    flushing: Mutex<Option<crate::device::TransientBatch>>,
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
    /// 批量二维卷积（单次调度合并 `batch` 张同尺寸图像，严格 0-ULP）。
    Conv2dBatch {
        height: usize,
        width: usize,
        out_height: usize,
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
            completed: Mutex::new(HashMap::new()),
            spill_bytes: AtomicU64::new(0),
            pipelines: Mutex::new(HashMap::new()),
            pool: Arc::new(Pool::default()),
            queue: Mutex::new(Queue::default()),
            flushing: Mutex::new(None),
            dummy: Mutex::new(None),
            me: me.clone(),
        })
    }

    pub fn gpu(&self) -> &Gpu {
        &self.gpu
    }

    /// 单个存储缓冲区在本设备上的最大绑定范围（字节）。
    pub fn storage_buffer_limit(&self) -> usize {
        self.gpu.max_storage_buffer_range()
    }

    /// 物理设备的本地显存堆和非本地主机可见一致内存堆总容量，单位为字节。
    /// 同一堆只计一次，返回值不代表当前剩余容量。
    pub fn memory_heaps(&self) -> (usize, usize) {
        self.gpu.memory_heaps()
    }

    /// 本进程 nncoss 在该物理设备本地堆上仍持有的 Vulkan 缓冲区分配字节数，
    /// 包含池中未释放的空闲块，不含其他进程或驱动内部开销。
    pub fn device_allocated_bytes(&self) -> usize {
        self.gpu.device_allocated_bytes()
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
        self.pooled_block(bytes, place, true)
    }

    /// 因独显分配失败而在非本地堆上分配的工作区累计字节数，不含专家缓存。
    pub fn spill_bytes(&self) -> u64 {
        self.spill_bytes.load(Ordering::Relaxed)
    }

    // A shared block must never be returned to a local-only pool bin.
    fn spill_block(&self, bytes: usize, local_error: Error) -> Result<Arc<Block>> {
        let bytes = bytes.max(16);
        let buffer = self.gpu.shared_buffer(bytes).map_err(|err| {
            Error(format!(
                "GPU 工作区 {bytes} 字节分配失败，本地堆 {local_error}，共享堆 {err}"
            ))
        })?;
        self.spill_bytes.fetch_add(bytes as u64, Ordering::Relaxed);
        self.queue
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .allocated += bytes;
        Ok(Arc::new(Block {
            buffer: Some(buffer),
            place: Place::Device,
            class: 0,
            pool: None,
        }))
    }

    fn pooled_block(&self, bytes: usize, place: Place, allow_shared: bool) -> Result<Arc<Block>> {
        let class = size_class(bytes);
        let reused = {
            let mut free = self.pool.free.lock().unwrap_or_else(|e| e.into_inner());
            free.take(place, class)
        };
        let buffer = match reused {
            Some(buffer) => buffer,
            None => {
                let buffer = match place {
                    Place::Device => self.gpu.buffer(class),
                    Place::Upload => self.gpu.host_buffer(class),
                    Place::Readback => self.gpu.readback_buffer(class),
                };
                match buffer {
                    Ok(buffer) => buffer,
                    Err(_) => {
                        // 显存不够时先完成队列中的命令、放掉池中的空闲缓冲区再试一次。
                        self.flush()?;
                        self.trim();
                        match place {
                            Place::Device => match self.gpu.buffer(class) {
                                Ok(buffer) => buffer,
                                Err(err) if allow_shared => return self.spill_block(bytes, err),
                                Err(err) => return Err(err),
                            },
                            Place::Upload => self.gpu.host_buffer(class)?,
                            Place::Readback => self.gpu.readback_buffer(class)?,
                        }
                    }
                }
            }
        };
        // Reused staging and device blocks are pinned until the next flush too.
        self.queue
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .allocated += class;
        Ok(Arc::new(Block {
            buffer: Some(buffer),
            place,
            class,
            pool: Some(Arc::downgrade(&self.pool)),
        }))
    }

    /// 放掉池中所有空闲的缓冲区。
    pub fn trim(&self) {
        let unused = std::mem::take(&mut *self.pool.free.lock().unwrap_or_else(|e| e.into_inner()));
        drop(unused);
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

    /// Counts completed dispatches by operation. A dense projection that shares
    /// a shader with grouped MoE has its own counter, separate from routing.
    pub fn completed_kernels(&self) -> HashMap<&'static str, u64> {
        self.completed
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// Allocate a device result. The final binding is the u32 parameter block.
    pub fn compute(
        &self,
        kernel: Kernel,
        inputs: &[&DeviceArray],
        output_len: usize,
        params: &[u32],
        groups: [u32; 3],
    ) -> Result<DeviceArray> {
        if inputs.len() > 6 || output_len == 0 || output_len > u32::MAX as usize / 4 {
            return Err(Error(format!("{}: invalid output shape", kernel.entry)));
        }
        let output = self.output(output_len)?;
        let mut arrays = inputs.to_vec();
        arrays.push(&output);
        self.compute_into(kernel, &arrays, 1 << inputs.len(), params, groups)?;
        Ok(output)
    }

    /// Dispatch a registered kernel, marking all written buffers for barriers.
    pub fn compute_into(
        &self,
        kernel: Kernel,
        arrays: &[&DeviceArray],
        outputs: u8,
        params: &[u32],
        groups: [u32; 3],
    ) -> Result<()> {
        if arrays.len() > 7
            || arrays.len() + 1 != kernel.bindings
            || params.is_empty()
            || outputs == 0
            || outputs >> arrays.len() != 0
            || arrays
                .iter()
                .any(|a| a.context().id() != self.id() || a.len == 0)
            || groups.iter().any(|&g| g == 0 || g as usize > MAX_GROUPS)
        {
            return Err(Error(format!("{}: invalid GPU dispatch", kernel.entry)));
        }
        let blocks = arrays.iter().map(|a| Some(&a.block)).collect::<Vec<_>>();
        self.dispatch_with_outputs(kernel, &blocks, outputs, params, groups)
    }

    pub fn zeros(&self, len: usize) -> Result<DeviceArray> {
        if len > u32::MAX as usize / 4 {
            return Err(Error("GPU array too large".into()));
        }
        self.upload(&vec![0.0; len])
    }

    /// Offsets and length are measured in 32-bit elements.
    pub fn copy_range(
        &self,
        src: &DeviceArray,
        src_offset: usize,
        dst: &DeviceArray,
        dst_offset: usize,
        len: usize,
    ) -> Result<()> {
        if src.context().id() != self.id()
            || dst.context().id() != self.id()
            || src_offset.checked_add(len).is_none_or(|end| end > src.len)
            || dst_offset.checked_add(len).is_none_or(|end| end > dst.len)
            || (Arc::ptr_eq(&src.block, &dst.block) && src_offset.abs_diff(dst_offset) < len)
        {
            return Err(Error("invalid GPU buffer copy".into()));
        }
        if len == 0 {
            return Ok(());
        }
        self.push(Op::Copy {
            source: src.block.clone(),
            source_offset: src_offset * 4,
            target: dst.block.clone(),
            target_offset: dst_offset * 4,
            bytes: len * 4,
        })
    }

    /// Upload a page without converting its native block quantization.
    pub fn upload_kquant_bytes(
        &self,
        ty: nncoss_core::GgmlType,
        rows: usize,
        columns: usize,
        bytes: &[u8],
    ) -> Result<Option<QuantWeight>> {
        use nncoss_core::GgmlType::{Q4K, Q5K, Q6K};
        if !matches!(ty, Q4K | Q5K | Q6K)
            || rows == 0
            || columns == 0
            || !columns.is_multiple_of(256)
            || bytes.len() > u32::MAX as usize - 3
            || ty.row_bytes(columns).and_then(|n| n.checked_mul(rows)) != Some(bytes.len())
        {
            return Ok(None);
        }
        let words = bytes.len().div_ceil(4);
        let weights = if bytes.len().is_multiple_of(4) {
            self.upload_bytes(bytes, words)?.block
        } else {
            let mut buf = bytes.to_vec();
            buf.resize(words * 4, 0);
            self.upload_bytes(&buf, words)?.block
        };
        Ok(Some(QuantWeight(Arc::new(QuantWeightKind::KQuant {
            ty,
            weights,
            rows,
            columns,
            n_blocks: columns / 256,
        }))))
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
        if let Op::Dispatch { buffers, entry, .. } = &op {
            let limit = self.gpu.max_storage_buffer_range();
            if buffers.iter().any(|b| b.buffer().bytes() > limit) {
                return Err(Error(format!(
                    "{entry} 的缓冲区超过设备单次绑定上限 {limit} 字节"
                )));
            }
        }
        let full = {
            let mut queue = self.queue.lock().unwrap_or_else(|e| e.into_inner());
            if queue.failed {
                return Err(Error("GPU 提交失败，请重建设备上下文".into()));
            }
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
        self.dispatch_named(kernel, kernel.entry, buffers, outputs, params, groups)
    }

    fn dispatch_named(
        &self,
        kernel: Kernel,
        counter: &'static str,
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
            entry: counter,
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
            entry: kernel.entry,
            pipeline,
            buffers: bound,
            outputs,
            groups,
        })
    }

    /// 提交队列中的命令并等待完成（复用持久命令池、描述符池与栅栏，零逐次 Vulkan 对象创建销毁开销）。
    pub fn flush(&self) -> Result<()> {
        let mut flushing = self.flushing.lock().unwrap_or_else(|e| e.into_inner());
        let ops = {
            let mut queue = self.queue.lock().unwrap_or_else(|e| e.into_inner());
            if queue.failed {
                return Err(Error("GPU 提交失败，请重建设备上下文".into()));
            }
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
        let submitted = self.gpu.run_transient(&mut flushing, dispatches, |r| {
            // 按缓冲区数据依赖插入 COMPUTE→COMPUTE 屏障：互不冲突的调度（如 Q/K/V、gate/up、多路 RoI）
            // 无需串行等待，提升 GPU 并行度。
            let mut dirty: HashSet<ash::vk::Buffer> = HashSet::new();
            for op in &ops {
                match op {
                    Op::Dispatch {
                        entry: _,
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
                    Op::UploadRegions {
                        staging,
                        target,
                        regions,
                    } => {
                        r.copy_regions(staging.buffer(), target.buffer(), regions);
                        dirty.clear();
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
        });
        if let Err(error) = submitted {
            // Enqueued uploads may already have entries in weight/page caches.
            // A failed submission makes this context unsafe to reuse.
            let mut queue = self.queue.lock().unwrap_or_else(|e| e.into_inner());
            queue.failed = true;
            queue.ops.clear();
            return Err(error);
        }
        let mut counts = self.completed.lock().unwrap_or_else(|e| e.into_inner());
        for op in &ops {
            if let Op::Dispatch { entry, .. } = op {
                *counts.entry(*entry).or_default() += 1;
            }
        }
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
        self.quant_projection(&ProjectionInput::new(x), weight, bias)
    }

    /// 同一输入的多路量化投影可共用一份临时激活块。
    pub fn quant_projection(
        &self,
        input: &ProjectionInput<'_>,
        weight: &QuantWeight,
        bias: Option<&DeviceArray>,
    ) -> Result<Option<DeviceArray>> {
        let x = input.values();
        if x.context().id() != self.id() {
            return Err(Error("projection input belongs to another device".into()));
        }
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
                let ActivationBlocks {
                    codes: qs,
                    sums: bsums,
                    scales: d_act,
                } = input.q8k(*columns)?;
                let output = self.output(out_len)?;
                let packed = match ty {
                    nncoss_core::GgmlType::Q4K => Some((36, "nn_matvec_q4k_dot")),
                    nncoss_core::GgmlType::Q5K => Some((44, "nn_matvec_q5k_dot")),
                    _ => None,
                };
                if x.len == *columns
                    && bias.is_none()
                    && rows.is_multiple_of(8)
                    && *rows / 8 <= MAX_GROUPS
                    && self.gpu.integer_dot()
                    && let Some((words, counter)) = packed
                {
                    // A bias-free matvec is a single page and a single task.
                    // The permanent zero buffer maps permutation[0] and [3]
                    // to input row and page 0. Only integer sums are parallel;
                    // the shader folds the 256-value blocks in source order.
                    self.dispatch_named(
                        crate::MOE_GROUPED_K_DOT,
                        counter,
                        &[
                            Some(weights),
                            Some(&qs.block),
                            Some(&bsums.block),
                            Some(&d_act.block),
                            None,
                            Some(&output.block),
                        ],
                        1 << 5,
                        &[*rows as u32, *n_blocks as u32, words, 0, 0, 0, 1, 0, 0],
                        [(*rows / 8) as u32, 1, 1],
                    )?;
                    return Ok(Some(output));
                }
                if tokens >= 8
                    && rows.div_ceil(8) <= MAX_GROUPS
                    && let Some((words, _)) = packed
                {
                    let kernel = if self.gpu.integer_dot() {
                        crate::KQUANT_BATCH_DOT
                    } else {
                        crate::KQUANT_BATCH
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
                        1 << 4,
                        &[
                            *rows as u32,
                            *n_blocks as u32,
                            u32::from(bias.is_some()),
                            tokens as u32,
                            words,
                        ],
                        [rows.div_ceil(8) as u32, tokens.div_ceil(8) as u32, 1],
                    )?;
                    return Ok(Some(output));
                }
                // 大词表单 token：每个工作组同时处理 16 个 Q6_K 超块，只并行归约整数。
                // 通用内核用末参数表示行跨度，此变体则用它将二维组号还原为一维。
                let fast_head = *ty == nncoss_core::GgmlType::Q6K
                    && tokens == 1
                    && *rows >= 16_384
                    && (1..=16).contains(n_blocks);
                let (kernel, grid, stride) = if fast_head {
                    let (grid, gx) = Self::grid(*rows, 16 / *n_blocks);
                    let kernel = if self.gpu.integer_dot() {
                        crate::Q6K_HEAD_DOT
                    } else {
                        crate::Q6K_HEAD
                    };
                    (kernel, grid, gx)
                } else {
                    let kernel = match ty {
                        nncoss_core::GgmlType::Q4K => NN_MATVEC_Q4K,
                        nncoss_core::GgmlType::Q5K => NN_MATVEC_Q5K,
                        nncoss_core::GgmlType::Q6K => NN_MATVEC_Q6K,
                        _ => return Ok(None),
                    };
                    (kernel, [g_rows as u32, tokens as u32, 1], *rows as u32)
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
                        stride,
                    ],
                    grid,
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

    /// 批量读回多个同上下文显存数组：合并为单次 `flush()` 同步等待，彻底消除多输出头的串行管线停顿。
    pub fn download_many(&self, arrays: &[&DeviceArray]) -> Result<Vec<Vec<f32>>> {
        if arrays.is_empty() {
            return Ok(Vec::new());
        }
        let mut stagings: Vec<Option<(Arc<Block>, usize)>> = Vec::with_capacity(arrays.len());
        let mut any = false;
        for array in arrays {
            if array.len == 0 {
                stagings.push(None);
                continue;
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
            stagings.push(Some((staging, array.len)));
            any = true;
        }
        if any {
            self.flush()?;
        }
        let mut out = Vec::with_capacity(arrays.len());
        for entry in stagings {
            match entry {
                Some((staging, len)) => {
                    let mut data = vec![0.0_f32; len];
                    staging.buffer().read_f32(0, &mut data);
                    out.push(data);
                }
                None => out.push(Vec::new()),
            }
        }
        Ok(out)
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
                if self.gpu.precision() == Precision::Approximate {
                    NN_GEMM_FAST
                } else {
                    NN_GEMM
                }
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
                if self.gpu.precision() == Precision::Approximate {
                    NN_GEMM_CONV2D_FAST
                } else {
                    NN_GEMM_CONV2D
                }
            }
            Input::Conv2dBatch {
                height,
                width,
                out_height,
                out_width,
                inputs,
                kw,
                stride,
                padding,
                dilation,
            } => {
                let out_spatial = out_height
                    .checked_mul(out_width)
                    .ok_or_else(|| Error("批量输出空间大小溢出".into()))?;
                let img_stride = height
                    .checked_mul(width)
                    .and_then(|v| v.checked_mul(inputs))
                    .ok_or_else(|| Error("批量输入图像步长溢出".into()))?;
                for value in [
                    height,
                    width,
                    out_width,
                    inputs,
                    kw,
                    stride.0,
                    stride.1,
                    padding.0,
                    padding.1,
                    dilation.0,
                    dilation.1,
                    out_spatial,
                    img_stride,
                ] {
                    params.push(u32_of(value, "批量卷积参数")?);
                }
                if self.gpu.precision() == Precision::Approximate {
                    NN_GEMM_CONV2D_BATCH_FAST
                } else {
                    NN_GEMM_CONV2D_BATCH
                }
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
        let kernel = match (rms, self.gpu.precision()) {
            (true, Precision::Approximate) => NN_RMS_NORM_FAST,
            (true, Precision::Exact) => NN_RMS_NORM,
            (false, Precision::Approximate) => NN_LAYER_NORM_FAST,
            (false, Precision::Exact) => NN_LAYER_NORM,
        };
        self.dispatch(
            kernel,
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
        // 仅当查询共享同一 [first, end) 范围（Full / Blocks）且 span<=1024, head_dim<=128 时启用
        // 分块共享 K/V 注意力内核：
        // - head_dim<=64 && max_span<=640：128 线程高占用 4×32 零 bank 冲突专用核（nn_attention_tiled64）；
        // - 其余 head_dim<=128 && max_span<=1024：64 线程 4×16 分块核（nn_attention_tiled）。
        const MAX_TILE_SPAN: usize = 1024;
        const MAX_TILE64_SPAN: usize = 640;
        const MAX_TILE_HD: usize = 128;
        if head_dim > 0
            && head_dim <= MAX_TILE_HD
            && ranges.iter().all(|(f, e)| e > f && e - f <= MAX_TILE_SPAN)
        {
            let max_span = ranges.iter().map(|(f, e)| e - f).max().unwrap_or(0);
            let mut tiles: Vec<u32> = Vec::new();
            let mut start = 0usize;
            while start < frames {
                let (first, end) = ranges[start];
                let mut stop = start + 1;
                while stop < frames && ranges[stop] == (first, end) && (stop - start) < 4 {
                    stop += 1;
                }
                tiles.push(u32_of(start, "tile frame_start")?);
                tiles.push((stop - start) as u32);
                tiles.push(u32_of(first, "tile first")?);
                tiles.push(u32_of(end - first, "tile span")?);
                start = stop;
            }
            let tile_count = tiles.len() / 4;
            if tile_count <= MAX_GROUPS && tile_count * 2 <= frames {
                let tiles_gpu = self.upload_u32(&tiles)?;
                let use_tiled64 = head_dim <= 64 && max_span <= MAX_TILE64_SPAN;
                let kernel = match (use_tiled64, self.gpu.precision()) {
                    (true, Precision::Approximate) => NN_ATTENTION_TILED64_FAST,
                    (true, Precision::Exact) => NN_ATTENTION_TILED64,
                    (false, Precision::Approximate) => NN_ATTENTION_TILED_FAST,
                    (false, Precision::Exact) => NN_ATTENTION_TILED,
                };
                self.dispatch(
                    kernel,
                    &[
                        Some(&q.block),
                        Some(&k.block),
                        Some(&v.block),
                        Some(&tiles_gpu.block),
                        Some(&output.block),
                    ],
                    &[
                        heads as u32,
                        kv_heads as u32,
                        head_dim as u32,
                        scale.to_bits(),
                    ],
                    [heads as u32, tile_count as u32, 1],
                )?;
                return Ok(output);
            }
        }
        let mut bounds = Vec::with_capacity(frames * 2);
        for (first, end) in ranges {
            assert!(end - first <= MAX_ROW, "注意力的范围超出 {MAX_ROW}");
            bounds.push(u32_of(*first, "位置")?);
            bounds.push(u32_of(*end, "位置")?);
        }
        let bounds = self.upload_u32(&bounds)?;
        let kernel = if self.gpu.precision() == Precision::Approximate {
            NN_ATTENTION_FAST
        } else {
            NN_ATTENTION
        };
        self.dispatch(
            kernel,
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

    /// Gated DeltaNet 逐头递推更新（原地更新 `state [num_v_heads * dk * dv]`，返回 `[seq_len * num_v_heads * dv]`）。
    /// 调用方须保证 `state` 独占且 `dk <= 256`、`num_v_heads % num_k_heads == 0`。
    #[allow(clippy::too_many_arguments)]
    pub fn deltanet_step(
        &self,
        state: &DeviceArray,
        qkv: &DeviceArray,
        gates: &DeviceArray,
        seq_len: usize,
        num_k_heads: usize,
        num_v_heads: usize,
        dk: usize,
        dv: usize,
        tiled: bool,
        q_scale: f32,
        eps: f32,
    ) -> Result<DeviceArray> {
        let output = self.output(seq_len * num_v_heads * dv)?;
        if seq_len == 0 || num_v_heads == 0 || dk == 0 || dv == 0 {
            return Ok(output);
        }
        assert!(dk <= 256, "nn_deltanet_step 仅支持 head_k_dim <= 256");
        assert!(
            num_k_heads > 0 && num_v_heads.is_multiple_of(num_k_heads),
            "DeltaNet 头数无效"
        );
        self.dispatch_with_outputs(
            NN_DELTANET_STEP,
            &[
                Some(&state.block),
                Some(&qkv.block),
                Some(&gates.block),
                Some(&output.block),
            ],
            0b1001,
            &[
                u32_of(seq_len, "序列长")?,
                num_k_heads as u32,
                num_v_heads as u32,
                dk as u32,
                dv as u32,
                u32::from(tiled),
                q_scale.to_bits(),
                eps.to_bits(),
            ],
            [num_v_heads as u32, 1, 1],
        )?;
        Ok(output)
    }
}

include!("nn_runners.rs");

#[cfg(test)]
#[test]
fn spill_workspace_runs_device_math_outside_local_pool() {
    let gpu = match Gpu::new(crate::Preference::Discrete) {
        Ok(gpu) => gpu,
        Err(err) if std::env::var_os("NNCOSS_GPU_REQUIRED").is_some() => panic!("{err}"),
        Err(_) => return,
    };
    let ctx = Context::new(gpu);
    if ctx.memory_heaps().1 == 0 {
        return;
    }
    let x = ctx.upload(&[1., -1., 0.25, 4.]).unwrap();
    let local = ctx.device_allocated_bytes();
    let block = ctx
        .spill_block(16, Error("test allocation failure".into()))
        .unwrap();
    assert!(block.pool.is_none());
    assert_eq!(ctx.device_allocated_bytes(), local);
    assert_eq!(ctx.spill_bytes(), 16);
    let shared = ctx.array(block, 4);
    ctx.copy_segments(&x, &shared, &[(0, 0, 4)]).unwrap();
    let sum = ctx.add(&shared, &x).unwrap();
    assert_eq!(sum.download().unwrap(), [2., -2., 0.5, 8.]);
}

#[cfg(test)]
#[path = "q6k_head_tests.rs"]
mod q6k_head_tests;

impl Context {
    /// Physical byte count for a pooled buffer of the requested length.
    pub fn allocation_size(bytes: usize) -> usize {
        size_class(bytes)
    }

    /// 在非本地内存堆上独立创建恰好 len 个 32 位元素的 GPU 缓冲区。
    /// 不映射到 CPU，不参与临时缓冲池。读取前需先写入对应区域。
    pub fn shared_workspace(&self, len: usize) -> Result<DeviceArray> {
        let bytes = len
            .checked_mul(4)
            .ok_or_else(|| Error("共享缓冲区长度溢出".into()))?;
        let buffer = self.gpu.shared_buffer(bytes)?;
        let block = Arc::new(Block {
            buffer: Some(buffer),
            place: Place::Device,
            class: 0,
            pool: None,
        });
        Ok(self.array(block, len))
    }

    /// 使用一次 GPU 传输指令在同一上下文的两个独立缓冲区之间复制多个区域。
    /// 各项为 (源偏移, 目标偏移, 长度)，单位均为 32 位元素。目标区域不能重叠。
    pub fn copy_segments(
        &self,
        src: &DeviceArray,
        dst: &DeviceArray,
        regions: &[(usize, usize, usize)],
    ) -> Result<()> {
        if src.context().id() != self.id()
            || dst.context().id() != self.id()
            || Arc::ptr_eq(&src.block, &dst.block)
        {
            return Err(Error("批量复制需要同一上下文中的独立缓冲区".into()));
        }
        if regions.is_empty() {
            return Ok(());
        }
        if regions.len() > u32::MAX as usize {
            return Err(Error("GPU 复制区域数量超限".into()));
        }
        let mut copies = Vec::with_capacity(regions.len());
        for &(source, target, len) in regions {
            if len == 0
                || source.checked_add(len).is_none_or(|end| end > src.len)
                || target.checked_add(len).is_none_or(|end| end > dst.len)
            {
                return Err(Error("GPU 复制区域为空或越界".into()));
            }
            copies.push(
                ash::vk::BufferCopy::default()
                    .src_offset((source * 4) as u64)
                    .dst_offset((target * 4) as u64)
                    .size((len * 4) as u64),
            );
        }
        copies.sort_unstable_by_key(|region| region.dst_offset);
        if copies
            .windows(2)
            .any(|pair| pair[0].dst_offset + pair[0].size > pair[1].dst_offset)
        {
            return Err(Error("GPU 复制目标区域重叠".into()));
        }
        self.push(Op::UploadRegions {
            staging: src.block.clone(),
            target: dst.block.clone(),
            regions: copies,
        })
    }

    /// Upload only the missed slots. Offsets are in words and may be unordered.
    pub fn upload_segments_into(&self, dst: &DeviceArray, chunks: &[(usize, &[u8])]) -> Result<()> {
        if dst.context().id() != self.id() {
            return Err(Error("wrong upload device".into()));
        }
        if chunks.is_empty() {
            return Ok(());
        }
        let mut ordered = chunks.to_vec();
        ordered.sort_unstable_by_key(|(offset, _)| *offset);
        let mut regions = Vec::with_capacity(chunks.len());
        let mut bytes = 0usize;
        let mut previous = 0usize;
        for &(offset, chunk) in &ordered {
            if chunk.is_empty()
                || !chunk.len().is_multiple_of(4)
                || offset < previous
                || offset
                    .checked_add(chunk.len() / 4)
                    .is_none_or(|end| end > dst.len)
            {
                return Err(Error(
                    "unaligned, overlapping or out-of-bounds GPU page".into(),
                ));
            }
            regions.push(
                ash::vk::BufferCopy::default()
                    .src_offset(bytes as u64)
                    .dst_offset((offset * 4) as u64)
                    .size(chunk.len() as u64),
            );
            bytes += chunk.len();
            previous = offset + chunk.len() / 4;
        }
        let staging = self.block(bytes, Place::Upload)?;
        for (region, (_, chunk)) in regions.iter().zip(ordered) {
            // SAFETY: the fresh staging block is private until the single enqueue below.
            unsafe {
                staging
                    .buffer()
                    .write_shared(region.src_offset as usize, chunk);
            }
        }
        self.push(Op::UploadRegions {
            staging,
            target: dst.block.clone(),
            regions,
        })
    }

    /// 仅从本地工作区池分配。驻留专家槽可自行缩小容量，不借用共享区额度。
    pub fn local_workspace(&self, len: usize) -> Result<DeviceArray> {
        if len == 0 || len > u32::MAX as usize / 4 {
            return Err(Error("invalid GPU workspace size".into()));
        }
        Ok(self.array(self.pooled_block(len * 4, Place::Device, false)?, len))
    }

    /// Scratch storage must be overwritten by a kernel before it is consumed.
    pub fn workspace(&self, len: usize) -> Result<DeviceArray> {
        if len == 0 || len > u32::MAX as usize / 4 {
            return Err(Error("invalid GPU workspace size".into()));
        }
        self.output(len)
    }

    /// Concatenate aligned slices directly in one staging allocation and
    /// record a single transfer. No second host-side packing buffer is needed.
    pub fn upload_segments(&self, chunks: &[&[u8]]) -> Result<DeviceArray> {
        let bytes = chunks.iter().try_fold(0usize, |total, chunk| {
            if chunk.is_empty() || !chunk.len().is_multiple_of(4) {
                return Err(Error("unaligned or empty GPU upload segment".into()));
            }
            total
                .checked_add(chunk.len())
                .ok_or_else(|| Error("GPU upload length overflow".into()))
        })?;
        let target = self.workspace(bytes / 4)?;
        let staging = self.block(bytes, Place::Upload)?;
        let mut offset = 0;
        for chunk in chunks {
            // SAFETY: This freshly acquired staging buffer is private until
            // the copy below. Its full length was checked above.
            unsafe { staging.buffer().write_shared(offset, chunk) };
            offset += chunk.len();
        }
        self.push(Op::Copy {
            source: staging,
            source_offset: 0,
            target: target.block.clone(),
            target_offset: 0,
            bytes,
        })?;
        Ok(target)
    }
}
