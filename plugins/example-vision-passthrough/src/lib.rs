//! 最小外部原生视觉任务透传插件（`vision-plugin-bench`），供同提交同内核 A/B 零退化验收使用。

use std::ffi::c_void;
use std::path::Path;

use nncoss_nn::Source;
use nncoss_nn::task::Options;
use nncoss_plugin::abi::{
    NNCOSS_PLUGIN_ABI_V1, NNCOSS_PLUGIN_ERR_INVALID_ARG, NNCOSS_PLUGIN_OK, NncossPluginBuffer,
    NncossPluginV1,
};
use nncoss_plugin::sdk::{
    adapt_create_task, adapt_destroy_task, adapt_run_task, adapt_task_info, standard_free_buffer,
};
use serde_json::json;

const KIND: &str = "vision-plugin-bench";

#[cfg(target_os = "windows")]
const ENTRY_NAME: &str = "nncoss_vision_passthrough.dll";
#[cfg(target_os = "macos")]
const ENTRY_NAME: &str = "libnncoss_vision_passthrough.dylib";
#[cfg(all(not(target_os = "windows"), not(target_os = "macos")))]
const ENTRY_NAME: &str = "libnncoss_vision_passthrough.so";

unsafe extern "C" fn manifest_json(out_json: *mut NncossPluginBuffer) -> i32 {
    if out_json.is_null() {
        return NNCOSS_PLUGIN_ERR_INVALID_ARG;
    }
    let m = json!({
        "id": "nncoss.vision-passthrough",
        "name": "Vision Passthrough Benchmark Plugin",
        "version": env!("CARGO_PKG_VERSION"),
        "abi_version": NNCOSS_PLUGIN_ABI_V1,
        "kind": "native",
        "entry": ENTRY_NAME,
        "description": "零附加逻辑外部原生视觉任务插件，用于隔离 C ABI 与动态库分派开销",
        "capabilities": ["cpu", "gpu", "vision"],
        "provides": { "tasks": [KIND], "ops": [] }
    });
    unsafe { *out_json = NncossPluginBuffer::from_string(m.to_string()) };
    NNCOSS_PLUGIN_OK
}

unsafe extern "C" fn create_task(
    kind_ptr: *const u8,
    kind_len: usize,
    model_path_ptr: *const u8,
    model_path_len: usize,
    options_json_ptr: *const u8,
    options_json_len: usize,
    out_handle: *mut *mut c_void,
    err_out: *mut NncossPluginBuffer,
) -> i32 {
    unsafe {
        adapt_create_task(
            kind_ptr,
            kind_len,
            model_path_ptr,
            model_path_len,
            options_json_ptr,
            options_json_len,
            out_handle,
            err_out,
            |kind, model_path, options: &Options| {
                if kind != KIND {
                    return Err(format!("不支持的任务种类：{kind}"));
                }
                let src = Source::open(Path::new(model_path))?;
                nncoss_vision::load_task(&src, options)
            },
        )
    }
}

unsafe extern "C" fn task_info(
    handle: *mut c_void,
    out_json: *mut NncossPluginBuffer,
    err_out: *mut NncossPluginBuffer,
) -> i32 {
    unsafe { adapt_task_info(handle, out_json, err_out) }
}

unsafe extern "C" fn run_task(
    handle: *mut c_void,
    req_json_ptr: *const u8,
    req_json_len: usize,
    input_ptr: *const u8,
    input_len: usize,
    out_json: *mut NncossPluginBuffer,
    out_bytes: *mut NncossPluginBuffer,
    err_out: *mut NncossPluginBuffer,
) -> i32 {
    unsafe {
        adapt_run_task(
            handle,
            req_json_ptr,
            req_json_len,
            input_ptr,
            input_len,
            out_json,
            out_bytes,
            err_out,
        )
    }
}

unsafe extern "C" fn destroy_task(handle: *mut c_void) {
    unsafe { adapt_destroy_task(handle) }
}

static VTABLE: NncossPluginV1 = NncossPluginV1 {
    abi_version: NNCOSS_PLUGIN_ABI_V1,
    struct_size: std::mem::size_of::<NncossPluginV1>(),
    manifest_json,
    create_task: Some(create_task),
    task_info: Some(task_info),
    run_task: Some(run_task),
    destroy_task: Some(destroy_task),
    op_specs_json: None,
    run_op: None,
    free_buffer: standard_free_buffer,
};

#[unsafe(no_mangle)]
pub extern "C" fn nncoss_plugin_entry_v1() -> *const NncossPluginV1 {
    &VTABLE
}
