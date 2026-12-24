//! 外部原生动态库自定义算子示例插件（`plugin.scale_bias`）：主程序无需重新编译即可按需加载执行。

use nncoss_plugin::abi::{
    NNCOSS_PLUGIN_ABI_V1, NNCOSS_PLUGIN_ERR_INVALID_ARG, NNCOSS_PLUGIN_OK, NncossPluginBuffer,
    NncossPluginV1,
};
use nncoss_plugin::sdk::{WireOpSpec, ffi_guard, standard_free_buffer, str_from_raw, write_err};

#[cfg(target_os = "windows")]
const ENTRY_NAME: &str = "nncoss_example_op_native.dll";
#[cfg(target_os = "macos")]
const ENTRY_NAME: &str = "libnncoss_example_op_native.dylib";
#[cfg(all(not(target_os = "windows"), not(target_os = "macos")))]
const ENTRY_NAME: &str = "libnncoss_example_op_native.so";

unsafe extern "C" fn manifest_json(out_json: *mut NncossPluginBuffer) -> i32 {
    if out_json.is_null() {
        return NNCOSS_PLUGIN_ERR_INVALID_ARG;
    }
    let m = serde_json::json!({
        "id": "nncoss.example-op-native",
        "name": "Example Native CustomOp",
        "version": "1.0.0",
        "abi_version": NNCOSS_PLUGIN_ABI_V1,
        "kind": "native",
        "entry": ENTRY_NAME,
        "description": "外部原生 C ABI 自定义算子示例（y = scale * x + bias）",
        "capabilities": ["cpu", "custom_op"],
        "provides": {
            "tasks": [],
            "ops": ["plugin.scale_bias"]
        }
    });
    unsafe { *out_json = NncossPluginBuffer::from_string(m.to_string()) };
    NNCOSS_PLUGIN_OK
}

unsafe extern "C" fn op_specs_json(out_json: *mut NncossPluginBuffer) -> i32 {
    if out_json.is_null() {
        return NNCOSS_PLUGIN_ERR_INVALID_ARG;
    }
    let specs = vec![WireOpSpec {
        name: "plugin.scale_bias".into(),
        api_version: 1,
        min_inputs: 1,
        max_inputs: 1,
        outputs: 1,
        supported_devices: vec!["cpu".into()],
        description: "逐元素仿射变换 y = scale * x + bias（原生 C ABI 外部插件）".into(),
    }];
    let json = serde_json::to_string(&specs).unwrap_or_else(|_| "[]".into());
    unsafe { *out_json = NncossPluginBuffer::from_string(json) };
    NNCOSS_PLUGIN_OK
}

unsafe extern "C" fn run_op(
    op_name_ptr: *const u8,
    op_name_len: usize,
    attrs_json_ptr: *const u8,
    attrs_json_len: usize,
    n_inputs: usize,
    in_ptrs: *const *const f32,
    in_lens: *const usize,
    out_f32_bytes: *mut NncossPluginBuffer,
    err_out: *mut NncossPluginBuffer,
) -> i32 {
    if out_f32_bytes.is_null() || n_inputs < 1 || in_ptrs.is_null() || in_lens.is_null() {
        unsafe { write_err(err_out, "输入参数无效".into()) };
        return NNCOSS_PLUGIN_ERR_INVALID_ARG;
    }
    unsafe {
        ffi_guard(err_out, || {
            let op_name = str_from_raw(op_name_ptr, op_name_len)?;
            if op_name != "plugin.scale_bias" {
                return Err(format!("未知算子：{op_name}"));
            }
            let attrs_str = str_from_raw(attrs_json_ptr, attrs_json_len)?;
            let (mut scale, mut bias) = (2.0_f32, 0.0_f32);
            if !attrs_str.trim().is_empty() {
                if let Ok(v) = serde_json::from_str::<serde_json::Value>(attrs_str) {
                    if let Some(s) = v["scale"].as_f64() {
                        scale = s as f32;
                    }
                    if let Some(b) = v["bias"].as_f64() {
                        bias = b as f32;
                    }
                } else if let Ok(s) = attrs_str.trim().parse::<f32>() {
                    scale = s;
                }
            }
            let ptr0 = *in_ptrs;
            let len0 = *in_lens;
            let slice = if len0 == 0 || ptr0.is_null() {
                &[]
            } else {
                std::slice::from_raw_parts(ptr0, len0)
            };
            let out: Vec<f32> = slice.iter().map(|&x| x * scale + bias).collect();
            *out_f32_bytes = NncossPluginBuffer::from_f32_vec(&out);
            Ok(())
        })
    }
}

static VTABLE: NncossPluginV1 = NncossPluginV1 {
    abi_version: NNCOSS_PLUGIN_ABI_V1,
    struct_size: std::mem::size_of::<NncossPluginV1>(),
    manifest_json,
    create_task: None,
    task_info: None,
    run_task: None,
    destroy_task: None,
    op_specs_json: Some(op_specs_json),
    run_op: Some(run_op),
    free_buffer: standard_free_buffer,
};

#[unsafe(no_mangle)]
pub extern "C" fn nncoss_plugin_entry_v1() -> *const NncossPluginV1 {
    &VTABLE
}
