//! 内核与 GPU 之间的约定。
//!
//! 内核不使用指针，只通过下面的外部函数读写缓冲区、共享内存，取线程编号、同步与做少数数学运算。
//! rustc 把它们留作函数声明；`nncoss-gpuc` 把每个调用换成 SPIR-V（Vulkan）的资源、内建量、
//! 屏障与 LLVM 内建函数。缓冲区编号、共享数组编号与长度必须是常量（这里用 const 泛型保证）。
//!
//! 只有编译到 wasm32 时它们才是外部函数；在主机上编译时是不能调用的占位实现，
//! 让本 crate 能作为普通工作区成员构建和测试。
//!
//! 数学函数只提供结果确定的运算（sqrt、fma、trunc、就近取偶与位转换），内核据此逐位复现
//! nncoss-llm 在 CPU 上的计算；除法与开方是否正确舍入由 nncoss-gpu 的测试在设备上核对。

macro_rules! declare {
    ($(fn $name:ident($($argument:ident: $type:ty),*) $(-> $result:ty)?;)*) => {
        #[cfg(target_arch = "wasm32")]
        unsafe extern "C" {
            $(fn $name($($argument: $type),*) $(-> $result)?;)*
        }

        #[cfg(not(target_arch = "wasm32"))]
        mod host {
            $(
                #[allow(clippy::missing_safety_doc)]
                pub unsafe fn $name($(_: $type),*) $(-> $result)? {
                    unimplemented!("GPU 内核只能经 nncoss-gpuc 编译后在 GPU 上运行")
                }
            )*
        }
        #[cfg(not(target_arch = "wasm32"))]
        use host::*;
    };
}

declare! {
    fn nncoss_gpu_thread_id(dimension: u32) -> u32;
    fn nncoss_gpu_local_id(dimension: u32) -> u32;
    fn nncoss_gpu_group_id(dimension: u32) -> u32;
    fn nncoss_gpu_barrier();
    fn nncoss_gpu_load_f32(buffer: u32, index: u32) -> f32;
    fn nncoss_gpu_store_f32(buffer: u32, index: u32, value: f32);
    fn nncoss_gpu_load_u32(buffer: u32, index: u32) -> u32;
    fn nncoss_gpu_store_u32(buffer: u32, index: u32, value: u32);
    fn nncoss_gpu_load_u32x4(buffer: u32, index: u32, part: u32) -> u32;
    fn nncoss_gpu_shared_load_f32(slot: u32, size: u32, index: u32) -> f32;
    fn nncoss_gpu_shared_store_f32(slot: u32, size: u32, index: u32, value: f32);
    fn nncoss_gpu_shared_load_u32(slot: u32, size: u32, index: u32) -> u32;
    fn nncoss_gpu_shared_store_u32(slot: u32, size: u32, index: u32, value: u32);
    fn nncoss_gpu_sqrt(value: f32) -> f32;
    fn nncoss_gpu_fma(left: f32, right: f32, addend: f32) -> f32;
    fn nncoss_gpu_trunc(value: f32) -> f32;
    fn nncoss_gpu_round_even(value: f32) -> f32;
    fn nncoss_gpu_f32_to_i32(value: f32) -> i32;
    fn nncoss_gpu_udiv(left: u32, right: u32) -> u32;
    fn nncoss_gpu_urem(left: u32, right: u32) -> u32;
    fn nncoss_gpu_bits_to_f32(bits: u32) -> f32;
    fn nncoss_gpu_f32_to_bits(value: f32) -> u32;
    fn nncoss_gpu_unpack_half(word: u32, part: u32) -> f32;
    fn nncoss_gpu_dot4_i8(left: u32, right: u32) -> i32;
    fn nncoss_gpu_lane() -> u32;
    fn nncoss_gpu_subgroup_size() -> u32;
    fn nncoss_gpu_subgroup_sum_u32(value: u32) -> u32;
    fn nncoss_gpu_subgroup_max_f32(value: f32) -> f32;
    fn nncoss_gpu_subgroup_read_f32(value: f32, lane: u32) -> f32;
    fn nncoss_gpu_subgroup_read_u32(value: u32, lane: u32) -> u32;
}

/// left / right（无符号，除数在运行时才知道时用它：`/` 会带上除数为零的检查）。
#[inline(always)]
pub fn udiv(left: u32, right: u32) -> u32 {
    unsafe { nncoss_gpu_udiv(left, right) }
}

/// left % right（无符号，同 [`udiv`]）。
#[inline(always)]
pub fn urem(left: u32, right: u32) -> u32 {
    unsafe { nncoss_gpu_urem(left, right) }
}

/// 全局线程编号（GlobalInvocationId）。
#[inline(always)]
pub fn thread_id(dimension: u32) -> u32 {
    unsafe { nncoss_gpu_thread_id(dimension) }
}

/// 工作组内的线程编号（LocalInvocationId）。
#[inline(always)]
pub fn local_id(dimension: u32) -> u32 {
    unsafe { nncoss_gpu_local_id(dimension) }
}

/// 工作组编号（WorkgroupId）。
#[inline(always)]
pub fn group_id(dimension: u32) -> u32 {
    unsafe { nncoss_gpu_group_id(dimension) }
}

/// 工作组内同步：之前对共享内存的写入对组内所有线程可见。组内所有线程都必须执行到这里。
#[inline(always)]
pub fn barrier() {
    unsafe { nncoss_gpu_barrier() }
}

/// 第 B 个绑定上的 f32 数组。
#[derive(Clone, Copy)]
pub struct F32Buffer<const B: u32>;

impl<const B: u32> F32Buffer<B> {
    #[inline(always)]
    pub fn get(&self, index: u32) -> f32 {
        unsafe { nncoss_gpu_load_f32(B, index) }
    }

    #[inline(always)]
    pub fn set(&self, index: u32, value: f32) {
        unsafe { nncoss_gpu_store_f32(B, index, value) }
    }
}

/// 第 B 个绑定上的 u32 数组。
#[derive(Clone, Copy)]
pub struct U32Buffer<const B: u32>;

impl<const B: u32> U32Buffer<B> {
    #[inline(always)]
    pub fn get(&self, index: u32) -> u32 {
        unsafe { nncoss_gpu_load_u32(B, index) }
    }

    #[inline(always)]
    pub fn set(&self, index: u32, value: u32) {
        unsafe { nncoss_gpu_store_u32(B, index, value) }
    }
}

/// 第 B 个绑定上按 16 字节（4 个 u32）读取的数组。同一下标的四个部分由优化器合并成一次读取。
#[derive(Clone, Copy)]
pub struct U32x4Buffer<const B: u32>;

impl<const B: u32> U32x4Buffer<B> {
    /// 第 `index` 个 16 字节中的第 P 个 u32。
    #[inline(always)]
    pub fn get<const P: u32>(&self, index: u32) -> u32 {
        unsafe { nncoss_gpu_load_u32x4(B, index, P) }
    }
}

/// 工作组共享内存中第 SLOT 个 f32 数组，长度 SIZE。
#[derive(Clone, Copy)]
pub struct SharedF32<const SLOT: u32, const SIZE: u32>;

impl<const SLOT: u32, const SIZE: u32> SharedF32<SLOT, SIZE> {
    #[inline(always)]
    pub fn get(&self, index: u32) -> f32 {
        unsafe { nncoss_gpu_shared_load_f32(SLOT, SIZE, index) }
    }

    #[inline(always)]
    pub fn set(&self, index: u32, value: f32) {
        unsafe { nncoss_gpu_shared_store_f32(SLOT, SIZE, index, value) }
    }
}

/// 工作组共享内存中第 SLOT 个 u32 数组，长度 SIZE。
#[derive(Clone, Copy)]
pub struct SharedU32<const SLOT: u32, const SIZE: u32>;

impl<const SLOT: u32, const SIZE: u32> SharedU32<SLOT, SIZE> {
    #[inline(always)]
    pub fn get(&self, index: u32) -> u32 {
        unsafe { nncoss_gpu_shared_load_u32(SLOT, SIZE, index) }
    }

    #[inline(always)]
    pub fn set(&self, index: u32, value: u32) {
        unsafe { nncoss_gpu_shared_store_u32(SLOT, SIZE, index, value) }
    }
}

/// IEEE 开方。
#[inline(always)]
pub fn sqrt(value: f32) -> f32 {
    unsafe { nncoss_gpu_sqrt(value) }
}

/// 融合乘加 left × right + addend，只舍入一次。
#[inline(always)]
pub fn fma(left: f32, right: f32, addend: f32) -> f32 {
    unsafe { nncoss_gpu_fma(left, right, addend) }
}

/// 向零取整。
#[inline(always)]
pub fn trunc(value: f32) -> f32 {
    unsafe { nncoss_gpu_trunc(value) }
}

/// 就近取整，平局取偶（`f32::round_ties_even`）。
#[inline(always)]
pub fn round_even(value: f32) -> f32 {
    unsafe { nncoss_gpu_round_even(value) }
}

/// 向零截断成 i32；超出范围时结果未定义（不像 Rust 的 `as` 那样饱和）。
#[inline(always)]
pub fn to_i32(value: f32) -> i32 {
    unsafe { nncoss_gpu_f32_to_i32(value) }
}

/// `f32::from_bits`。
#[inline(always)]
pub fn from_bits(bits: u32) -> f32 {
    unsafe { nncoss_gpu_bits_to_f32(bits) }
}

/// `f32::to_bits`。
#[inline(always)]
pub fn to_bits(value: f32) -> u32 {
    unsafe { nncoss_gpu_f32_to_bits(value) }
}

/// 把 u32 中的一个 f16（P = 0 为低 16 位，1 为高 16 位）精确扩展成 f32。
#[inline(always)]
pub fn unpack_half<const P: u32>(word: u32) -> f32 {
    unsafe { nncoss_gpu_unpack_half(word, P) }
}

/// 4 对有符号字节的整数点积，编译成 OpSDot（打包的 4×8 位）。只有声明了整数点积能力的设备能用，
/// 用到它的内核名字以 `_dot` 结尾，另有不用它的版本。
#[inline(always)]
pub fn dot4_i8(left: u32, right: u32) -> i32 {
    unsafe { nncoss_gpu_dot4_i8(left, right) }
}

/// 子组内的线程编号。
#[inline(always)]
pub fn lane() -> u32 {
    unsafe { nncoss_gpu_lane() }
}

/// 子组的线程数。
#[inline(always)]
pub fn subgroup_size() -> u32 {
    unsafe { nncoss_gpu_subgroup_size() }
}

/// 子组内所有活动线程的整数和（按 2^32 取模，与顺序无关）。
#[inline(always)]
pub fn subgroup_sum(value: u32) -> u32 {
    unsafe { nncoss_gpu_subgroup_sum_u32(value) }
}

/// 子组内所有活动线程的最大值（与顺序无关）。
#[inline(always)]
pub fn subgroup_max(value: f32) -> f32 {
    unsafe { nncoss_gpu_subgroup_max_f32(value) }
}

/// 读取子组内第 `lane` 个线程的值。
#[inline(always)]
pub fn subgroup_read_f32(value: f32, lane: u32) -> f32 {
    unsafe { nncoss_gpu_subgroup_read_f32(value, lane) }
}

/// 读取子组内第 `lane` 个线程的值。
#[inline(always)]
pub fn subgroup_read_u32(value: u32, lane: u32) -> u32 {
    unsafe { nncoss_gpu_subgroup_read_u32(value, lane) }
}
