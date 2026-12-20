//! 版本化原生插件 C ABI（`NNCOSS_PLUGIN_ABI_V1 = 1`）。
//!
//! 严格遵守跨动态库安全边界：
//! - 全部交互通过 `#[repr(C)]` 函数表 [`NncossPluginV1`] 与不透明句柄 `*mut c_void` 完成；
//! - **绝不跨动态库暴露 Rust trait 对象、String 或 Vec**；
//! - 所有由插件分配的返回缓冲区均由插件自身导出的 `free_buffer` 释放，规避 Windows CRT／多堆混释风险。

use std::ffi::c_void;

/// 当前原生与 WASM 插件 ABI 版本。
pub const NNCOSS_PLUGIN_ABI_V1: u32 = 1;

/// 原生动态库必须导出的 C 符号名（以 NUL 结尾，供 `libloading` 查询）。
pub const NNCOSS_PLUGIN_ENTRY_SYMBOL_V1: &[u8] = b"nncoss_plugin_entry_v1\0";

/// 返回码约定：`0` 成功，非 `0` 失败（错误详情写入 `err_out`）。
pub const NNCOSS_PLUGIN_OK: i32 = 0;
pub const NNCOSS_PLUGIN_ERR_INVALID_ARG: i32 = -1;
pub const NNCOSS_PLUGIN_ERR_RUNTIME: i32 = -2;
pub const NNCOSS_PLUGIN_ERR_UNSUPPORTED: i32 = -3;
pub const NNCOSS_PLUGIN_ERR_PANIC: i32 = -99;

/// 跨 C ABI 传递的拥有所有权缓冲区（由插件分配并由同一插件的 `free_buffer` 释放）。
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct NncossPluginBuffer {
    pub ptr: *mut u8,
    pub len: usize,
    pub cap: usize,
}

impl NncossPluginBuffer {
    pub const EMPTY: Self = Self {
        ptr: std::ptr::null_mut(),
        len: 0,
        cap: 0,
    };

    /// 在插件侧将 `Vec<u8>` 转移为 [`NncossPluginBuffer`]，不额外拷贝。
    pub fn from_vec(mut vec: Vec<u8>) -> Self {
        if vec.is_empty() {
            return Self::EMPTY;
        }
        let ptr = vec.as_mut_ptr();
        let len = vec.len();
        let cap = vec.capacity();
        std::mem::forget(vec);
        Self { ptr, len, cap }
    }

    pub fn from_string(s: String) -> Self {
        Self::from_vec(s.into_bytes())
    }

    /// 在插件侧的 `free_buffer` 中安全回收自身分配的缓冲区。
    ///
    /// # Safety
    ///
    /// `buf` 必须由同一动态库实例通过 [`Self::from_vec`] / [`Self::from_string`] 分配且未释放过。
    pub unsafe fn free_in_plugin(buf: Self) {
        if !buf.ptr.is_null() && buf.cap > 0 {
            let _ = unsafe { Vec::from_raw_parts(buf.ptr, buf.len, buf.cap) };
        }
    }

    /// 在宿主侧将插件返回的缓冲区拷贝进宿主 `Vec<u8>` 并立即调用插件的 `free_buffer`。
    ///
    /// # Safety
    ///
    /// `buf` 必须来自同一 `vtable` 的合法输出。
    pub unsafe fn take_and_free(
        buf: Self,
        free_fn: unsafe extern "C" fn(NncossPluginBuffer),
    ) -> Vec<u8> {
        let out = if buf.ptr.is_null() || buf.len == 0 {
            Vec::new()
        } else {
            unsafe { std::slice::from_raw_parts(buf.ptr, buf.len) }.to_vec()
        };
        if !buf.ptr.is_null() {
            unsafe { free_fn(buf) };
        }
        out
    }

    /// 将 `f32` 向量按本机字节序编码成缓冲区（供原生自定义算子输出零 JSON 拷贝传递）。
    pub fn from_f32_vec(vals: &[f32]) -> Self {
        let mut bytes = Vec::with_capacity(std::mem::size_of_val(vals));
        for &v in vals {
            bytes.extend_from_slice(&v.to_ne_bytes());
        }
        Self::from_vec(bytes)
    }
}

pub type PluginManifestFn = unsafe extern "C" fn(out_json: *mut NncossPluginBuffer) -> i32;

pub type PluginCreateTaskFn = unsafe extern "C" fn(
    kind_ptr: *const u8,
    kind_len: usize,
    model_path_ptr: *const u8,
    model_path_len: usize,
    options_json_ptr: *const u8,
    options_json_len: usize,
    out_handle: *mut *mut c_void,
    err_out: *mut NncossPluginBuffer,
) -> i32;

pub type PluginTaskInfoFn = unsafe extern "C" fn(
    handle: *mut c_void,
    out_json: *mut NncossPluginBuffer,
    err_out: *mut NncossPluginBuffer,
) -> i32;

pub type PluginRunTaskFn = unsafe extern "C" fn(
    handle: *mut c_void,
    req_json_ptr: *const u8,
    req_json_len: usize,
    input_ptr: *const u8,
    input_len: usize,
    out_json: *mut NncossPluginBuffer,
    out_bytes: *mut NncossPluginBuffer,
    err_out: *mut NncossPluginBuffer,
) -> i32;

pub type PluginDestroyTaskFn = unsafe extern "C" fn(handle: *mut c_void);

pub type PluginOpSpecsFn = unsafe extern "C" fn(out_json: *mut NncossPluginBuffer) -> i32;

pub type PluginRunOpFn = unsafe extern "C" fn(
    op_name_ptr: *const u8,
    op_name_len: usize,
    attrs_json_ptr: *const u8,
    attrs_json_len: usize,
    n_inputs: usize,
    in_ptrs: *const *const f32,
    in_lens: *const usize,
    out_f32_bytes: *mut NncossPluginBuffer,
    err_out: *mut NncossPluginBuffer,
) -> i32;

pub type PluginFreeBufferFn = unsafe extern "C" fn(buf: NncossPluginBuffer);

/// 原生插件 v1 函数表（由插件导出静态 `'static` 引用，通过 `nncoss_plugin_entry_v1` 返回）。
#[repr(C)]
pub struct NncossPluginV1 {
    pub abi_version: u32,
    pub struct_size: usize,
    pub manifest_json: PluginManifestFn,
    pub create_task: Option<PluginCreateTaskFn>,
    pub task_info: Option<PluginTaskInfoFn>,
    pub run_task: Option<PluginRunTaskFn>,
    pub destroy_task: Option<PluginDestroyTaskFn>,
    pub op_specs_json: Option<PluginOpSpecsFn>,
    pub run_op: Option<PluginRunOpFn>,
    pub free_buffer: PluginFreeBufferFn,
}

/// 入口符号签名：`extern "C" fn nncoss_plugin_entry_v1() -> *const NncossPluginV1`。
pub type PluginEntryV1Fn = unsafe extern "C" fn() -> *const NncossPluginV1;
