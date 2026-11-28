//! 内核与 GPU 之间的约定。
//!
//! 内核不使用指针，只通过下面的外部函数读写缓冲区、共享内存，取线程编号和同步。rustc 把它们
//! 留作函数声明；`nncoss-gpuc` 把每个调用换成 SPIR-V（Vulkan）的资源、内建量与屏障。
//! 缓冲区编号、共享数组编号与长度必须是常量（这里用 const 泛型保证）。
//!
//! 只有编译到 wasm32 时它们才是外部函数；在主机上编译时是不能调用的占位实现，
//! 让本 crate 能作为普通工作区成员构建和测试。

#[cfg(target_arch = "wasm32")]
unsafe extern "C" {
    fn nncoss_gpu_thread_id(dimension: u32) -> u32;
    fn nncoss_gpu_local_id(dimension: u32) -> u32;
    fn nncoss_gpu_group_id(dimension: u32) -> u32;
    fn nncoss_gpu_barrier();
    fn nncoss_gpu_load_f32(buffer: u32, index: u32) -> f32;
    fn nncoss_gpu_store_f32(buffer: u32, index: u32, value: f32);
    fn nncoss_gpu_load_u32(buffer: u32, index: u32) -> u32;
    fn nncoss_gpu_store_u32(buffer: u32, index: u32, value: u32);
    fn nncoss_gpu_shared_load_f32(slot: u32, size: u32, index: u32) -> f32;
    fn nncoss_gpu_shared_store_f32(slot: u32, size: u32, index: u32, value: f32);
}

#[cfg(not(target_arch = "wasm32"))]
mod host {
    const MESSAGE: &str = "GPU 内核只能经 nncoss-gpuc 编译后在 GPU 上运行";
    pub unsafe fn nncoss_gpu_thread_id(_: u32) -> u32 {
        unimplemented!("{MESSAGE}")
    }
    pub unsafe fn nncoss_gpu_local_id(_: u32) -> u32 {
        unimplemented!("{MESSAGE}")
    }
    pub unsafe fn nncoss_gpu_group_id(_: u32) -> u32 {
        unimplemented!("{MESSAGE}")
    }
    pub unsafe fn nncoss_gpu_barrier() {
        unimplemented!("{MESSAGE}")
    }
    pub unsafe fn nncoss_gpu_load_f32(_: u32, _: u32) -> f32 {
        unimplemented!("{MESSAGE}")
    }
    pub unsafe fn nncoss_gpu_store_f32(_: u32, _: u32, _: f32) {
        unimplemented!("{MESSAGE}")
    }
    pub unsafe fn nncoss_gpu_load_u32(_: u32, _: u32) -> u32 {
        unimplemented!("{MESSAGE}")
    }
    pub unsafe fn nncoss_gpu_store_u32(_: u32, _: u32, _: u32) {
        unimplemented!("{MESSAGE}")
    }
    pub unsafe fn nncoss_gpu_shared_load_f32(_: u32, _: u32, _: u32) -> f32 {
        unimplemented!("{MESSAGE}")
    }
    pub unsafe fn nncoss_gpu_shared_store_f32(_: u32, _: u32, _: u32, _: f32) {
        unimplemented!("{MESSAGE}")
    }
}
#[cfg(not(target_arch = "wasm32"))]
use host::*;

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

/// 工作组共享内存中第 SLOT 个 f32 数组，长度 SIZE。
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
