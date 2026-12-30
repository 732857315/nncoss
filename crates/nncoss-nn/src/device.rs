//! 计算设备与设备上的数组：同一份模型代码在 CPU、GPU（Vulkan）与 WASM 上运行。
//!
//! 各种层的 `run` 接受 [`Array`]：数组在主机内存中（[`Array::Host`]）时用 CPU 计算（WASM 上只有
//! 这条路径），在显存中（`Array::Gpu`）时调用 nncoss-gpu 的内核，结果留在显存中，直到
//! [`Array::to_vec`] 读回。两条路径的运算顺序相同，在除法、开方与乘加逐位相同的 GPU 上结果与
//! CPU 逐位相同。权重（[`Param`]）第一次在 GPU 上用到时上传并缓存。
//!
//! 模型的 crate 用 `Array` 与各层的 `run` 写一次前向，就同时支持所有设备；新加的层只要在
//! 这里的两条路径上各实现一次。

#[cfg(nncoss_gpu)]
use std::collections::HashMap;
use std::fmt;
use std::ops::Deref;
#[cfg(nncoss_gpu)]
use std::sync::{Arc, Mutex, OnceLock};

#[cfg(nncoss_gpu)]
pub use nncoss_gpu::nn::{
    Context, DeviceArray, GpuMatvecRunner, GpuSwiGluRunner, PendingGpu, QuantWeight,
};

use crate::tensor;
use nncoss_core::Weight;

/// 设备的种类：加载选项与命令行中的 `cpu`、`gpu`、`hybrid`（CPU + GPU 协同）。
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum DeviceKind {
    #[default]
    Cpu,
    Gpu,
    Hybrid,
}

impl DeviceKind {
    pub fn parse(name: &str) -> Result<Self, String> {
        match name {
            "cpu" => Ok(Self::Cpu),
            "gpu" => Ok(Self::Gpu),
            "hybrid" => Ok(Self::Hybrid),
            other => Err(format!("未知的设备 {other}（可用：cpu、gpu、hybrid）")),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            Self::Gpu => "gpu",
            Self::Hybrid => "hybrid",
        }
    }
}

/// GPU 对浮点结果的要求：默认与 CPU 逐位相同，近似模式直接用设备原生除法、开方与乘加。
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum GpuPrecision {
    #[default]
    Exact,
    Approximate,
}

impl GpuPrecision {
    pub fn parse(name: &str) -> Result<Self, String> {
        match name {
            "exact" => Ok(Self::Exact),
            "approximate" | "approx" => Ok(Self::Approximate),
            other => Err(format!(
                "未知的 GPU 精度模式 {other}（可用：exact、approximate）"
            )),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Exact => "exact",
            Self::Approximate => "approximate",
        }
    }
}

/// 优先选择独立显卡或集成显卡。
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum GpuPreference {
    #[default]
    Discrete,
    Integrated,
}

impl GpuPreference {
    pub fn parse(name: &str) -> Result<Self, String> {
        match name {
            "discrete" => Ok(Self::Discrete),
            "integrated" => Ok(Self::Integrated),
            other => Err(format!(
                "未知的 GPU 偏好 {other}（可用：discrete、integrated）"
            )),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Discrete => "discrete",
            Self::Integrated => "integrated",
        }
    }
}

/// 完整的设备选择参数：设备种类、GPU 浮点精度模式与独显／集显偏好。
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct DeviceOptions {
    pub kind: DeviceKind,
    pub precision: GpuPrecision,
    pub preference: GpuPreference,
}

impl DeviceOptions {
    pub fn cpu() -> Self {
        Self::default()
    }

    pub fn gpu() -> Self {
        Self {
            kind: DeviceKind::Gpu,
            ..Self::default()
        }
    }

    pub fn hybrid() -> Self {
        Self {
            kind: DeviceKind::Hybrid,
            ..Self::default()
        }
    }
}

/// 检查解码器配置是否在 GPU 内核支持范围内（不打开设备，供模型列表与切换前核对）。
pub fn supports_gpu(config: &nncoss_core::dense::Config) -> Result<(), String> {
    #[cfg(nncoss_gpu)]
    {
        nncoss_gpu::supports(config).map_err(|error| error.to_string())
    }
    #[cfg(not(nncoss_gpu))]
    {
        let _ = config;
        Err("这个平台（WASM）没有 GPU".into())
    }
}

/// 计算设备。
#[derive(Clone)]
pub enum Device {
    Cpu,
    #[cfg(nncoss_gpu)]
    Gpu(Arc<Context>),
    /// CPU + GPU 协同设备：小算子与路由专家常驻 CPU，同时将共享专家、独立投影与大矩阵行切分异步派发至 GPU 并行执行。
    #[cfg(nncoss_gpu)]
    Hybrid(Arc<Context>),
}

impl fmt::Debug for Device {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.name())
    }
}

#[cfg(nncoss_gpu)]
type GpuCacheMap = HashMap<(GpuPreference, GpuPrecision), Result<Arc<Context>, String>>;

#[cfg(nncoss_gpu)]
static GPUS: OnceLock<Mutex<GpuCacheMap>> = OnceLock::new();

impl Device {
    pub fn open(kind: DeviceKind) -> Result<Self, String> {
        Self::open_with(&DeviceOptions {
            kind,
            ..DeviceOptions::default()
        })
    }

    /// 按完整的 [`DeviceOptions`] 打开设备（同一配置在进程内复用同一个 GPU 上下文）。
    pub fn open_with(options: &DeviceOptions) -> Result<Self, String> {
        match options.kind {
            DeviceKind::Cpu => Ok(Self::Cpu),
            DeviceKind::Gpu => Self::gpu_with(options.preference, options.precision),
            DeviceKind::Hybrid => Self::hybrid_with(options.preference, options.precision),
        }
    }

    /// 进程共用的 GPU：第一次调用时打开（优先用独立显卡，精确舍入模式）。
    pub fn gpu() -> Result<Self, String> {
        Self::gpu_with(GpuPreference::Discrete, GpuPrecision::Exact)
    }

    /// CPU + GPU 协同设备（默认优先独立显卡，精确舍入模式）。
    pub fn hybrid() -> Result<Self, String> {
        Self::hybrid_with(GpuPreference::Discrete, GpuPrecision::Exact)
    }

    /// 按偏好与精度模式打开 CPU + GPU 协同设备。
    pub fn hybrid_with(preference: GpuPreference, precision: GpuPrecision) -> Result<Self, String> {
        #[cfg(nncoss_gpu)]
        {
            Self::open_gpu_context(preference, precision).map(Self::Hybrid)
        }
        #[cfg(not(nncoss_gpu))]
        {
            let _ = (preference, precision);
            Err("这个平台（WASM）没有 GPU，无法启用 CPU+GPU 协同模式".into())
        }
    }

    /// 按偏好与精度模式打开进程共用的 GPU。
    pub fn gpu_with(preference: GpuPreference, precision: GpuPrecision) -> Result<Self, String> {
        #[cfg(nncoss_gpu)]
        {
            Self::open_gpu_context(preference, precision).map(Self::Gpu)
        }
        #[cfg(not(nncoss_gpu))]
        {
            let _ = (preference, precision);
            Err("这个平台（WASM）没有 GPU".into())
        }
    }

    #[cfg(nncoss_gpu)]
    fn open_gpu_context(
        preference: GpuPreference,
        precision: GpuPrecision,
    ) -> Result<Arc<Context>, String> {
        let map = GPUS.get_or_init(|| Mutex::new(HashMap::new()));
        let mut guard = map.lock().unwrap_or_else(|error| error.into_inner());
        let entry = guard.entry((preference, precision)).or_insert_with(|| {
            let pref = match preference {
                GpuPreference::Discrete => nncoss_gpu::Preference::Discrete,
                GpuPreference::Integrated => nncoss_gpu::Preference::Integrated,
            };
            let prec = match precision {
                GpuPrecision::Exact => nncoss_gpu::Precision::Exact,
                GpuPrecision::Approximate => nncoss_gpu::Precision::Approximate,
            };
            nncoss_gpu::Gpu::with_precision(pref, prec)
                .map(Context::new)
                .map_err(|error| {
                    format!(
                        "没有可用的 GPU：{error}（macOS 上经 MoltenVK 运行，环境变量见 docs/gpu.md）"
                    )
                })
        });
        entry.clone()
    }

    pub fn kind(&self) -> DeviceKind {
        match self {
            Self::Cpu => DeviceKind::Cpu,
            #[cfg(nncoss_gpu)]
            Self::Gpu(_) => DeviceKind::Gpu,
            #[cfg(nncoss_gpu)]
            Self::Hybrid(_) => DeviceKind::Hybrid,
        }
    }

    /// GPU 运算是否与 CPU 逐位相同（CPU 恒为 true）。
    pub fn bit_exact(&self) -> bool {
        match self {
            Self::Cpu => true,
            #[cfg(nncoss_gpu)]
            Self::Gpu(context) | Self::Hybrid(context) => context.gpu().bit_exact(),
        }
    }

    /// 显示用的名字：`CPU`、`GPU（设备名）` 或 `CPU + GPU（设备名）`（近似模式附标注）。
    pub fn name(&self) -> String {
        match self {
            Self::Cpu => "CPU".into(),
            #[cfg(nncoss_gpu)]
            Self::Gpu(context) => {
                if context.gpu().bit_exact() {
                    format!("GPU（{}）", context.gpu().name())
                } else {
                    format!("GPU（{}，近似）", context.gpu().name())
                }
            }
            #[cfg(nncoss_gpu)]
            Self::Hybrid(context) => {
                if context.gpu().bit_exact() {
                    format!("CPU + GPU（{}）", context.gpu().name())
                } else {
                    format!("CPU + GPU（{}，近似）", context.gpu().name())
                }
            }
        }
    }

    pub fn is_gpu(&self) -> bool {
        self.kind() == DeviceKind::Gpu
    }

    pub fn is_hybrid(&self) -> bool {
        self.kind() == DeviceKind::Hybrid
    }

    /// 若当前为 `Device::Gpu` 或 `Device::Hybrid`，返回其底层 Vulkan 上下文。
    #[cfg(nncoss_gpu)]
    pub fn gpu_context(&self) -> Option<&Arc<Context>> {
        match self {
            Self::Cpu => None,
            Self::Gpu(context) | Self::Hybrid(context) => Some(context),
        }
    }

    /// 若当前为 CPU + GPU 协同设备，返回其协同 GPU 上下文。
    #[cfg(nncoss_gpu)]
    pub fn hybrid_gpu(&self) -> Option<&Arc<Context>> {
        match self {
            Self::Hybrid(context) => Some(context),
            _ => None,
        }
    }

    /// 把主机的数据放到这个设备上（协同模式保持在主机内存中，仅对大投影按需异步派发 GPU）。
    pub fn array(&self, data: Vec<f32>) -> Result<Array, String> {
        match self {
            Self::Cpu => Ok(Array::Host(data)),
            #[cfg(nncoss_gpu)]
            Self::Hybrid(_) => Ok(Array::Host(data)),
            #[cfg(nncoss_gpu)]
            Self::Gpu(context) => context.upload(&data).map(Array::Gpu).map_err(gpu_error),
        }
    }
}

#[cfg(nncoss_gpu)]
thread_local! {
    static RESIDENT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Reject linear and normalization host fallbacks during synchronous dispatch.
/// The policy belongs to the caller, not to a GPU shared by multiple sessions.
#[cfg(nncoss_gpu)]
pub fn with_resident_dispatch<T>(f: impl FnOnce() -> T) -> T {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            RESIDENT.set(self.0);
        }
    }
    let _restore = Restore(RESIDENT.replace(true));
    f()
}

#[cfg(nncoss_gpu)]
pub(crate) fn allow_host_fallback(operation: &str) -> Result<(), String> {
    if RESIDENT.get() {
        Err(format!("GPU 驻留模式不允许 {operation} 转到主机计算"))
    } else {
        Ok(())
    }
}

#[cfg(nncoss_gpu)]
pub(crate) fn gpu_error(error: nncoss_gpu::Error) -> String {
    format!("GPU：{error}")
}

/// 某个设备上的一维 f32 数组（形状由使用者解释，与 CPU 上的 `Vec<f32>` 相同）。
#[derive(Clone, Debug)]
pub enum Array {
    Host(Vec<f32>),
    #[cfg(nncoss_gpu)]
    Gpu(DeviceArray),
}

impl From<Vec<f32>> for Array {
    fn from(data: Vec<f32>) -> Self {
        Self::Host(data)
    }
}

impl Array {
    pub fn len(&self) -> usize {
        match self {
            Self::Host(data) => data.len(),
            #[cfg(nncoss_gpu)]
            Self::Gpu(array) => array.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn device(&self) -> Device {
        match self {
            Self::Host(_) => Device::Cpu,
            #[cfg(nncoss_gpu)]
            Self::Gpu(array) => Device::Gpu(array.context().clone()),
        }
    }

    /// 读回主机（在 GPU 上时提交排队的运算并等待）。
    pub fn to_vec(&self) -> Result<Vec<f32>, String> {
        match self {
            Self::Host(data) => Ok(data.clone()),
            #[cfg(nncoss_gpu)]
            Self::Gpu(array) => array.download().map_err(gpu_error),
        }
    }

    pub fn into_vec(self) -> Result<Vec<f32>, String> {
        match self {
            Self::Host(data) => Ok(data),
            #[cfg(nncoss_gpu)]
            Self::Gpu(array) => array.download().map_err(gpu_error),
        }
    }

    /// 批量将多个数组读回主机：当全部位于同一 GPU 上下文时合并为单次命令缓冲提交与栅栏等待。
    pub fn to_vecs(arrays: &[&Array]) -> Result<Vec<Vec<f32>>, String> {
        if arrays.is_empty() {
            return Ok(Vec::new());
        }
        #[cfg(nncoss_gpu)]
        if let Array::Gpu(first) = arrays[0] {
            let ctx = first.context();
            let ctx_id = ctx.id();
            let mut dev_arrays = Vec::with_capacity(arrays.len());
            let mut same_gpu = true;
            for arr in arrays {
                match arr {
                    Array::Gpu(da) if da.context().id() == ctx_id => dev_arrays.push(da),
                    _ => {
                        same_gpu = false;
                        break;
                    }
                }
            }
            if same_gpu {
                return ctx.download_many(&dev_arrays).map_err(gpu_error);
            }
        }
        arrays.iter().map(|a| a.to_vec()).collect()
    }

    /// 放到 `device` 上（已经在上面时不复制）。
    pub fn on(&self, device: &Device) -> Result<Array, String> {
        match device {
            Device::Cpu => self.to_vec().map(Self::Host),
            #[cfg(nncoss_gpu)]
            Device::Hybrid(_) => self.to_vec().map(Self::Host),
            #[cfg(nncoss_gpu)]
            Device::Gpu(context) => self.on_gpu(context).map(Self::Gpu),
        }
    }

    /// 在 GPU 上时的数组（在主机上时上传到 `context`）。
    #[cfg(nncoss_gpu)]
    pub(crate) fn on_gpu(&self, context: &Arc<Context>) -> Result<DeviceArray, String> {
        match self {
            Self::Gpu(array) if Arc::ptr_eq(array.context(), context) => Ok(array.clone()),
            Self::Gpu(array) => context
                .upload(&array.download().map_err(gpu_error)?)
                .map_err(gpu_error),
            Self::Host(data) => context.upload(data).map_err(gpu_error),
        }
    }

    /// 在主机上计算（设备上没有对应内核的运算）：读回、计算、放回原来的设备。
    pub fn map_on_host(&self, compute: impl FnOnce(&[f32]) -> Vec<f32>) -> Result<Array, String> {
        match self {
            Self::Host(data) => Ok(Self::Host(compute(data))),
            #[cfg(nncoss_gpu)]
            Self::Gpu(array) => {
                let result = compute(&array.download().map_err(gpu_error)?);
                array
                    .context()
                    .upload(&result)
                    .map(Self::Gpu)
                    .map_err(gpu_error)
            }
        }
    }

    /// self + other：other 与 self 等长时逐元素相加，较短时（长度整除 self 的）按行重复。
    /// 在主机上时原地计算。
    // 不实现 std::ops::Add：长度不符与 GPU 的错误要作为 Result 返回。
    #[allow(clippy::should_implement_trait)]
    pub fn add(self, other: &Array) -> Result<Array, String> {
        let period = other.len();
        if period == 0 || !self.len().is_multiple_of(period) {
            return Err(format!("相加的长度 {} 与 {} 不符", self.len(), period));
        }
        match self {
            Self::Host(mut data) => {
                match other {
                    Self::Host(other) => add_host(&mut data, other),
                    #[cfg(nncoss_gpu)]
                    other => add_host(&mut data, &other.to_vec()?),
                }
                Ok(Self::Host(data))
            }
            #[cfg(nncoss_gpu)]
            Self::Gpu(array) => {
                let context = array.context();
                let other = other.on_gpu(context)?;
                context
                    .add(&array, &other)
                    .map(Self::Gpu)
                    .map_err(gpu_error)
            }
        }
    }

    /// 每一行（`scale.len()` 个）：self + scale ⊙ update（层缩放的残差连接）。在主机上时原地计算。
    pub fn add_scaled(self, update: &Array, scale: &Param) -> Result<Array, String> {
        if update.len() != self.len() || scale.is_empty() || !self.len().is_multiple_of(scale.len())
        {
            return Err("层缩放残差的长度不符".into());
        }
        match self {
            Self::Host(mut data) => {
                match update {
                    Self::Host(update) => tensor::add_scaled(&mut data, update, scale),
                    #[cfg(nncoss_gpu)]
                    update => tensor::add_scaled(&mut data, &update.to_vec()?, scale),
                }
                Ok(Self::Host(data))
            }
            #[cfg(nncoss_gpu)]
            Self::Gpu(array) => {
                let context = array.context();
                let update = update.on_gpu(context)?;
                let scale = scale.on(context)?;
                context
                    .add_scaled(&array, &update, &scale)
                    .map(Self::Gpu)
                    .map_err(gpu_error)
            }
        }
    }

    /// 限制在 [low, high] 之间（`f32::clamp`）。在主机上时原地计算。
    pub fn clamp(self, low: f32, high: f32) -> Result<Array, String> {
        match self {
            Self::Host(mut data) => {
                for value in &mut data {
                    *value = value.clamp(low, high);
                }
                Ok(Self::Host(data))
            }
            #[cfg(nncoss_gpu)]
            Self::Gpu(array) => array
                .context()
                .clamp(&array, low, high)
                .map(Self::Gpu)
                .map_err(gpu_error),
        }
    }

    /// 只留前 len 个（在主机与 GPU 上均零拷贝）。
    pub fn truncate(self, len: usize) -> Result<Array, String> {
        match self {
            Self::Host(mut data) => {
                data.truncate(len);
                Ok(Self::Host(data))
            }
            #[cfg(nncoss_gpu)]
            Self::Gpu(array) => Ok(Self::Gpu(array.truncate(len.min(array.len())))),
        }
    }

    /// 第 offset 个起的 len 个。
    pub fn slice(&self, offset: usize, len: usize) -> Result<Array, String> {
        let end = offset
            .checked_add(len)
            .ok_or_else(|| format!("取第 {offset} 个起的 {len} 个超出长度 {}", self.len()))?;
        if end > self.len() {
            return Err(format!(
                "取第 {offset} 个起的 {len} 个超出长度 {}",
                self.len()
            ));
        }
        match self {
            Self::Host(data) => Ok(Self::Host(data[offset..end].to_vec())),
            #[cfg(nncoss_gpu)]
            Self::Gpu(array) => array
                .context()
                .slice(array, offset, len)
                .map(Self::Gpu)
                .map_err(gpu_error),
        }
    }

    /// 依次接起来，放在第一个数组所在的设备上。
    pub fn concat(parts: &[Array]) -> Result<Array, String> {
        match parts.first() {
            None => Ok(Self::Host(Vec::new())),
            Some(Self::Host(_)) => {
                let mut out = Vec::with_capacity(parts.iter().map(Array::len).sum());
                for part in parts {
                    match part {
                        Self::Host(data) => out.extend_from_slice(data),
                        #[cfg(nncoss_gpu)]
                        other => out.extend(other.to_vec()?),
                    }
                }
                Ok(Self::Host(out))
            }
            #[cfg(nncoss_gpu)]
            Some(Self::Gpu(first)) => {
                let context = first.context();
                let arrays = parts
                    .iter()
                    .map(|part| part.on_gpu(context))
                    .collect::<Result<Vec<_>, _>>()?;
                let views: Vec<&DeviceArray> = arrays.iter().collect();
                context.concat(&views).map(Self::Gpu).map_err(gpu_error)
            }
        }
    }
}

/// target + other（other 等长时逐元素，较短时按行重复），与 CPU 上原来的写法相同。
fn add_host(target: &mut [f32], other: &[f32]) {
    if other.len() == target.len() {
        tensor::add_parallel(target, other);
    } else {
        tensor::add_rows(target, other);
    }
}

/// 可选的权重在显存中的副本。
#[cfg(nncoss_gpu)]
pub(crate) fn optional_on(
    param: Option<&Param>,
    context: &Arc<Context>,
) -> Result<Option<DeviceArray>, String> {
    param.map(|param| param.on(context)).transpose()
}

/// 权重：主机上的数据，加上第一次在 GPU 上用到时上传的副本。
#[derive(Clone, Default)]
pub struct Param {
    data: Vec<f32>,
    #[cfg_attr(not(nncoss_gpu), allow(dead_code))]
    gpu: GpuCache,
}

impl fmt::Debug for Param {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "Param({} 个)", self.data.len())
    }
}

impl From<Vec<f32>> for Param {
    fn from(data: Vec<f32>) -> Self {
        Self {
            data,
            gpu: GpuCache::default(),
        }
    }
}

impl Deref for Param {
    type Target = [f32];

    fn deref(&self) -> &[f32] {
        &self.data
    }
}

impl Param {
    pub fn into_inner(self) -> Vec<f32> {
        self.data
    }

    /// 取前 `len` 个元素并放到 `device` 上：GPU 上常驻权重只上传一次，随后零拷贝截短复用。
    pub fn prefix_on(&self, device: &Device, len: usize) -> Result<Array, String> {
        if len > self.data.len() {
            return Err(format!("取前 {len} 个超出参数长度 {}", self.data.len()));
        }
        match device {
            Device::Cpu => Ok(Array::Host(self.data[..len].to_vec())),
            #[cfg(nncoss_gpu)]
            Device::Hybrid(_) => Ok(Array::Host(self.data[..len].to_vec())),
            #[cfg(nncoss_gpu)]
            Device::Gpu(context) => Ok(Array::Gpu(self.on(context)?.truncate(len))),
        }
    }

    /// 显存中的副本（第一次用到时上传）。
    #[cfg(nncoss_gpu)]
    pub(crate) fn on(&self, context: &Arc<Context>) -> Result<DeviceArray, String> {
        self.gpu
            .get(context, || std::borrow::Cow::Borrowed(&self.data))
    }
}

/// 量化感知权重参数：统一承载 `F32` / `BF16` / `Q8` / `Q4`，首次在 GPU 使用时按类型懒上传并缓存。
#[derive(Clone)]
pub struct WeightParam {
    weight: Box<Weight>,
    rows: usize,
    columns: usize,
    host_released: bool,
    #[cfg_attr(not(nncoss_gpu), allow(dead_code))]
    gpu: GpuWeightCache,
}

impl fmt::Debug for WeightParam {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let kind = match self.weight.as_ref() {
            Weight::F32(_) => "F32",
            Weight::BF16(_) => "BF16",
            Weight::Q8(_) => "Q8",
            Weight::Q4(_) => "Q4",
            Weight::Gguf(m) => m.ty.name(),
        };
        write!(
            formatter,
            "WeightParam({kind} {}×{})",
            self.rows, self.columns
        )
    }
}

impl WeightParam {
    pub fn new(weight: Weight, rows: usize, columns: usize) -> Result<Self, String> {
        let expected = rows
            .checked_mul(columns)
            .ok_or_else(|| "权重矩阵尺寸溢出".to_string())?;
        if rows == 0 || columns == 0 {
            return Err(format!("权重矩阵维度 {rows}×{columns} 必须大于 0"));
        }
        match &weight {
            Weight::F32(values) if values.len() != expected => {
                return Err(format!(
                    "F32 权重长度 {} 与 {rows}×{columns} 不符",
                    values.len()
                ));
            }
            Weight::BF16(values) if values.len() != expected => {
                return Err(format!(
                    "BF16 权重长度 {} 与 {rows}×{columns} 不符",
                    values.len()
                ));
            }
            Weight::Q8(matrix) if (matrix.rows, matrix.columns) != (rows, columns) => {
                return Err(format!(
                    "Q8 权重形状 {}×{} 与 {rows}×{columns} 不符",
                    matrix.rows, matrix.columns
                ));
            }
            Weight::Q4(matrix) if (matrix.rows, matrix.columns) != (rows, columns) => {
                return Err(format!(
                    "Q4 权重形状 {}×{} 与 {rows}×{columns} 不符",
                    matrix.rows, matrix.columns
                ));
            }
            Weight::Gguf(matrix) if (matrix.rows, matrix.columns) != (rows, columns) => {
                return Err(format!(
                    "GGUF {} 权重形状 {}×{} 与 {rows}×{columns} 不符",
                    matrix.ty.name(),
                    matrix.rows,
                    matrix.columns
                ));
            }
            _ => {}
        }
        Ok(Self {
            weight: Box::new(weight),
            rows,
            columns,
            host_released: false,
            gpu: GpuWeightCache::default(),
        })
    }

    pub fn from_f32(values: Vec<f32>, rows: usize, columns: usize) -> Result<Self, String> {
        Self::new(Weight::F32(values), rows, columns)
    }

    pub fn weight(&self) -> &Weight {
        self.weight.as_ref()
    }

    pub fn as_f32(&self) -> Option<&[f32]> {
        match self.weight.as_ref() {
            Weight::F32(values) => Some(values),
            _ => None,
        }
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn columns(&self) -> usize {
        self.columns
    }

    pub fn is_host_released(&self) -> bool {
        self.host_released
    }

    /// 将权重上传到指定 GPU（仅当其走完整 `F32`/`Quant` 路径且支持任意 batch 长度时），
    /// 并立即释放主机内存副本。返回是否已完成卸载并释放主机内存。
    #[cfg(nncoss_gpu)]
    pub fn offload_to_gpu(&mut self, context: &Arc<Context>) -> Result<bool, String> {
        if self.host_released {
            return Ok(self
                .gpu
                .cell
                .get()
                .is_some_and(|(id, _)| *id == context.id()));
        }
        // Some formats only support one token or a subset of block sizes.
        // These still need their original storage for host fallback.
        if matches!(self.weight.as_ref(), Weight::BF16(_))
            || matches!(self.weight.as_ref(), Weight::Q8(m) if !matches!(m.block(), 32 | 64))
        {
            return Ok(false);
        }
        let uploaded = self.on(context)?;
        if matches!(uploaded, GpuWeight::F32(_) | GpuWeight::Quant(_))
            && self
                .gpu
                .cell
                .get()
                .is_some_and(|(id, _)| *id == context.id())
        {
            *self.weight = Weight::F32(Vec::new());
            self.host_released = true;
            Ok(true)
        } else {
            Ok(false)
        }
    }

    #[cfg(nncoss_gpu)]
    pub(crate) fn on(&self, context: &Arc<Context>) -> Result<GpuWeight, String> {
        if self.host_released {
            if let Some((cached, weight)) = self.gpu.cell.get()
                && *cached == context.id()
            {
                return Ok(weight.clone());
            }
            return Err("权重已卸载至另一 GPU 并释放主机副本".into());
        }
        self.gpu.get(context, || match self.weight.as_ref() {
            Weight::F32(values) => context
                .constant(values)
                .map(GpuWeight::F32)
                .map_err(gpu_error),
            Weight::BF16(values) => context
                .upload_bf16(values, self.rows, self.columns)
                .map(GpuWeight::Quant)
                .map_err(gpu_error),
            Weight::Q8(matrix) => context
                .upload_q8(matrix)
                .map(GpuWeight::Quant)
                .map_err(gpu_error),
            Weight::Q4(matrix) => context
                .upload_q4(matrix)
                .map(GpuWeight::Quant)
                .map_err(gpu_error),
            Weight::Gguf(matrix) => {
                // 优先直接上传原生 GGUF K-Quant（Q4_K / Q5_K / Q6_K）压缩字节，与 CPU Q8_K 路径 0-ULP 逐位一致且免除显存翻倍。
                if let Some(quant) = context.upload_kquant(matrix).map_err(gpu_error)? {
                    return Ok(GpuWeight::Quant(quant));
                }
                // 其余 GGUF 块量化在大中型投影上实时对称重定量化为 Q8(32) 预录制运行器。
                if self.rows.saturating_mul(self.columns) >= 262_144
                    && let Some(runner) = build_matvec_runner(
                        self.weight.as_ref(),
                        0..self.rows,
                        self.columns,
                        None,
                        context,
                    )?
                {
                    Ok(GpuWeight::Q8Matvec(runner))
                } else {
                    Ok(GpuWeight::HostFallback)
                }
            }
        })
    }
}

/// 将任意 [`Weight`] 的行区间 `rows` 并行对称重定量化（有损，与 `q8::quantize_block` 一致）为行主序 INT8（块长 32）：`(codes, descales)`。
#[cfg(nncoss_gpu)]
pub(crate) fn quantize_weight_rows_q8_32(
    weight: &Weight,
    rows: std::ops::Range<usize>,
    columns: usize,
) -> (Vec<i8>, Vec<f32>) {
    const BLOCK: usize = 32;
    const MIN_PEAK: f32 = 1.0e-30;
    let count = rows.len();
    let blocks = columns.div_ceil(BLOCK);
    let width = blocks * BLOCK;
    let mut codes = vec![0i8; count * width];
    let mut descales = vec![0.0f32; count * blocks];
    let codes_ptr = nncoss_core::pool::SharedPtr(codes.as_mut_ptr());
    let desc_ptr = nncoss_core::pool::SharedPtr(descales.as_mut_ptr());
    let base = rows.start;
    let run_chunk = |range: std::ops::Range<usize>| {
        let mut row_buf = vec![0.0_f32; columns];
        for local_row in range {
            weight.row_into(base + local_row, &mut row_buf);
            // SAFETY: 各 local_row 独占各自输出区间。
            let dst_codes = unsafe {
                std::slice::from_raw_parts_mut(codes_ptr.get().add(local_row * width), width)
            };
            let dst_desc = unsafe {
                std::slice::from_raw_parts_mut(desc_ptr.get().add(local_row * blocks), blocks)
            };
            for (b, desc_slot) in dst_desc.iter_mut().enumerate() {
                let start = b * BLOCK;
                let end = (start + BLOCK).min(columns);
                let slice = &row_buf[start..end];
                let mut peak = 0.0_f32;
                let mut invalid = false;
                for &v in slice {
                    peak = peak.max(v.abs());
                    invalid |= !v.is_finite();
                }
                if invalid {
                    *desc_slot = f32::NAN;
                    continue;
                }
                if peak < MIN_PEAK {
                    continue;
                }
                let inv = 127.0 / peak;
                *desc_slot = peak / 127.0;
                for (i, &v) in slice.iter().enumerate() {
                    dst_codes[start + i] = (v * inv).round().clamp(-127.0, 127.0) as i8;
                }
            }
        }
    };
    if count.saturating_mul(columns) >= 65_536 && count >= 16 {
        nncoss_core::pool::parallel_units(count, columns, &run_chunk);
    } else {
        run_chunk(0..count);
    }
    (codes, descales)
}

/// 为任意 [`Weight`] 的行区间构造预录制单 token 异步 [`GpuMatvecRunner`]（不支持的维度返回 `Ok(None)`）。
#[cfg(nncoss_gpu)]
pub(crate) fn build_matvec_runner(
    weight: &Weight,
    rows: std::ops::Range<usize>,
    columns: usize,
    bias: Option<&[f32]>,
    context: &Arc<Context>,
) -> Result<Option<Arc<GpuMatvecRunner>>, String> {
    if rows.is_empty() || columns == 0 || columns > 6144 {
        return Ok(None);
    }
    let gpu = context.gpu();
    let runner = match weight {
        Weight::Q4(matrix) => GpuMatvecRunner::from_q4_rows(gpu, matrix, rows, bias),
        Weight::Q8(matrix) => GpuMatvecRunner::from_q8_rows(gpu, matrix, rows, bias),
        Weight::Gguf(_) | Weight::F32(_) | Weight::BF16(_) => {
            let count = rows.len();
            let (codes, descales) = quantize_weight_rows_q8_32(weight, rows.clone(), columns);
            let slice_bias = bias.map(|b| &b[rows]);
            GpuMatvecRunner::from_q8_raw(gpu, &codes, &descales, count, columns, 32, slice_bias)
        }
    };
    match runner {
        Ok(r) => Ok(Some(Arc::new(r))),
        Err(_) => Ok(None),
    }
}

#[cfg(nncoss_gpu)]
#[derive(Clone)]
pub(crate) enum GpuWeight {
    F32(DeviceArray),
    Quant(QuantWeight),
    Q8Matvec(Arc<GpuMatvecRunner>),
    HostFallback,
}

#[derive(Clone, Default)]
struct GpuWeightCache {
    #[cfg(nncoss_gpu)]
    cell: OnceLock<(u64, GpuWeight)>,
}

#[cfg(nncoss_gpu)]
impl GpuWeightCache {
    fn get(
        &self,
        context: &Arc<Context>,
        make: impl FnOnce() -> Result<GpuWeight, String>,
    ) -> Result<GpuWeight, String> {
        let key = context.id();
        if let Some((cached, weight)) = self.cell.get()
            && *cached == key
        {
            return Ok(weight.clone());
        }
        let weight = make()?;
        let _ = self.cell.set((key, weight.clone()));
        Ok(weight)
    }
}

/// 一份按需上传到 GPU 的常量（第一次用到时由 `make` 生成并上传，之后直接用）。在没有 GPU 的
/// 平台上不占空间。
#[derive(Clone, Default)]
pub struct GpuCache {
    #[cfg(nncoss_gpu)]
    cell: OnceLock<(u64, DeviceArray)>,
}

impl fmt::Debug for GpuCache {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("GpuCache")
    }
}

#[cfg(nncoss_gpu)]
impl GpuCache {
    pub(crate) fn get<'a>(
        &self,
        context: &Arc<Context>,
        make: impl FnOnce() -> std::borrow::Cow<'a, [f32]>,
    ) -> Result<DeviceArray, String> {
        let key = context.id();
        if let Some((cached, array)) = self.cell.get()
            && *cached == key
        {
            return Ok(array.clone());
        }
        let array = context.constant(&make()).map_err(gpu_error)?;
        // 别的线程先存了，或缓存的是另一个 GPU 的：这次的结果照样可用。
        let _ = self.cell.set((key, array.clone()));
        Ok(array)
    }
}
