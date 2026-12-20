//! 原生插件作者 SDK 辅助函数：将安全 Rust 回调包装为零 panic 穿透的 C ABI 函数表。

use std::ffi::c_void;
use std::panic::{AssertUnwindSafe, catch_unwind};

use nncoss_nn::task::{Options, Output, Task};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::abi::{
    NNCOSS_PLUGIN_ERR_INVALID_ARG, NNCOSS_PLUGIN_ERR_PANIC, NNCOSS_PLUGIN_ERR_RUNTIME,
    NNCOSS_PLUGIN_OK, NncossPluginBuffer,
};

/// 跨 ABI 传输的自定义算子声明（映射到 `nncoss_nn::extension::OpSpec`）。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WireOpSpec {
    pub name: String,
    pub api_version: u32,
    pub min_inputs: usize,
    pub max_inputs: usize,
    pub outputs: usize,
    pub supported_devices: Vec<String>,
    pub description: String,
}

/// 安全读取 C ABI 字节切片。
///
/// # Safety
///
/// 调用方须保证非空指针在 `len` 字节范围内有效可读。
pub unsafe fn slice_from_raw<'a>(ptr: *const u8, len: usize) -> Result<&'a [u8], String> {
    if ptr.is_null() {
        return if len == 0 {
            Ok(&[])
        } else {
            Err("收到空指针但长度非零".into())
        };
    }
    Ok(unsafe { std::slice::from_raw_parts(ptr, len) })
}

/// 安全读取 C ABI UTF-8 字符串。
///
/// # Safety
///
/// 同 [`slice_from_raw`]。
pub unsafe fn str_from_raw<'a>(ptr: *const u8, len: usize) -> Result<&'a str, String> {
    let bytes = unsafe { slice_from_raw(ptr, len)? };
    std::str::from_utf8(bytes).map_err(|_| "输入不是合法 UTF-8".into())
}

/// 将错误写入 `err_out`（若非空）。
///
/// # Safety
///
/// `err_out` 为空或指向有效可写的 `NncossPluginBuffer`。
pub unsafe fn write_err(err_out: *mut NncossPluginBuffer, msg: String) {
    if !err_out.is_null() {
        unsafe { *err_out = NncossPluginBuffer::from_string(msg) };
    }
}

/// 捕获闭包中的错误与 panic，映射为标准 C ABI 返回码。
///
/// # Safety
///
/// `err_out` 为空或指向有效可写的 `NncossPluginBuffer`。
pub unsafe fn ffi_guard(
    err_out: *mut NncossPluginBuffer,
    f: impl FnOnce() -> Result<(), String>,
) -> i32 {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(())) => NNCOSS_PLUGIN_OK,
        Ok(Err(msg)) => {
            unsafe { write_err(err_out, msg) };
            NNCOSS_PLUGIN_ERR_RUNTIME
        }
        Err(_) => {
            unsafe { write_err(err_out, "插件内部 panic".into()) };
            NNCOSS_PLUGIN_ERR_PANIC
        }
    }
}

/// 插件侧通用任务包装（封装在 `*mut c_void` 句柄之后，绝不将 `dyn Task` 直接跨 ABI 暴露）。
pub struct BoxedTaskHandle {
    pub task: Box<dyn Task>,
}

/// 插件侧实现 `create_task` 的标准适配器。
///
/// # Safety
///
/// 所有指针参数遵守 [`crate::abi::PluginCreateTaskFn`] 约定。
#[allow(clippy::too_many_arguments)]
pub unsafe fn adapt_create_task<F>(
    kind_ptr: *const u8,
    kind_len: usize,
    model_path_ptr: *const u8,
    model_path_len: usize,
    options_json_ptr: *const u8,
    options_json_len: usize,
    out_handle: *mut *mut c_void,
    err_out: *mut NncossPluginBuffer,
    factory: F,
) -> i32
where
    F: FnOnce(&str, &str, &Options) -> Result<Box<dyn Task>, String>,
{
    if out_handle.is_null() {
        unsafe { write_err(err_out, "out_handle 不能为空".into()) };
        return NNCOSS_PLUGIN_ERR_INVALID_ARG;
    }
    unsafe {
        ffi_guard(err_out, || {
            let kind = str_from_raw(kind_ptr, kind_len)?;
            let model_path = str_from_raw(model_path_ptr, model_path_len)?;
            let opt_str = str_from_raw(options_json_ptr, options_json_len)?;
            let opt_val: Value = if opt_str.trim().is_empty() {
                Value::Null
            } else {
                serde_json::from_str(opt_str).map_err(|e| format!("加载选项 JSON 无效：{e}"))?
            };
            let options = Options::from_json(&opt_val)?;
            let task = factory(kind, model_path, &options)?;
            let boxed = Box::new(BoxedTaskHandle { task });
            *out_handle = Box::into_raw(boxed).cast();
            Ok(())
        })
    }
}

/// 插件侧实现 `task_info` 的标准适配器。
///
/// # Safety
///
/// `handle` 须由 [`adapt_create_task`] 创建且尚未销毁。
pub unsafe fn adapt_task_info(
    handle: *mut c_void,
    out_json: *mut NncossPluginBuffer,
    err_out: *mut NncossPluginBuffer,
) -> i32 {
    if handle.is_null() || out_json.is_null() {
        unsafe { write_err(err_out, "handle 或 out_json 为空".into()) };
        return NNCOSS_PLUGIN_ERR_INVALID_ARG;
    }
    unsafe {
        ffi_guard(err_out, || {
            let h = &*handle.cast::<BoxedTaskHandle>();
            let info = serde_json::to_string(&h.task.info())
                .map_err(|e| format!("序列化 info 失败：{e}"))?;
            *out_json = NncossPluginBuffer::from_string(info);
            Ok(())
        })
    }
}

/// 插件侧实现 `run_task` 的标准适配器。
///
/// # Safety
///
/// `handle` 须由 [`adapt_create_task`] 创建且尚未销毁，其余指针遵循 [`crate::abi::PluginRunTaskFn`]。
#[allow(clippy::too_many_arguments)]
pub unsafe fn adapt_run_task(
    handle: *mut c_void,
    req_json_ptr: *const u8,
    req_json_len: usize,
    input_ptr: *const u8,
    input_len: usize,
    out_json: *mut NncossPluginBuffer,
    out_bytes: *mut NncossPluginBuffer,
    err_out: *mut NncossPluginBuffer,
) -> i32 {
    if handle.is_null() || out_json.is_null() || out_bytes.is_null() {
        unsafe { write_err(err_out, "handle 或输出指针为空".into()) };
        return NNCOSS_PLUGIN_ERR_INVALID_ARG;
    }
    unsafe {
        ffi_guard(err_out, || {
            let h = &*handle.cast::<BoxedTaskHandle>();
            let req_str = str_from_raw(req_json_ptr, req_json_len)?;
            let req_val: Value = if req_str.trim().is_empty() {
                Value::Object(Default::default())
            } else {
                serde_json::from_str(req_str).map_err(|e| format!("请求 JSON 无效：{e}"))?
            };
            let input = slice_from_raw(input_ptr, input_len)?;
            let Output { json, bytes } = h.task.run(&req_val, input)?;
            let json_str =
                serde_json::to_string(&json).map_err(|e| format!("序列化结果 JSON 失败：{e}"))?;
            *out_json = NncossPluginBuffer::from_string(json_str);
            *out_bytes = NncossPluginBuffer::from_vec(bytes);
            Ok(())
        })
    }
}

/// 插件侧实现 `destroy_task` 的标准适配器。
///
/// # Safety
///
/// `handle` 须由 [`adapt_create_task`] 创建且仅销毁一次。
pub unsafe fn adapt_destroy_task(handle: *mut c_void) {
    if !handle.is_null() {
        let _ = catch_unwind(AssertUnwindSafe(|| {
            let _ = unsafe { Box::from_raw(handle.cast::<BoxedTaskHandle>()) };
        }));
    }
}

/// 插件侧实现 `free_buffer` 的标准函数。
///
/// # Safety
///
/// `buf` 须由本插件通过 [`NncossPluginBuffer::from_vec`] / `from_string` 分配。
pub unsafe extern "C" fn standard_free_buffer(buf: NncossPluginBuffer) {
    let _ = catch_unwind(AssertUnwindSafe(|| unsafe {
        NncossPluginBuffer::free_in_plugin(buf);
    }));
}
