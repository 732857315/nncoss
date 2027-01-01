//! 外部 WASM 沙箱自定义算子示例插件（`wasm.affine_scale`），零外部依赖编译到 `wasm32-unknown-unknown`。

use std::alloc::{Layout, alloc, dealloc};

const SPEC_JSON: &[u8] = r#"[{"name":"wasm.affine_scale","api_version":1,"min_inputs":1,"max_inputs":1,"outputs":1,"supported_devices":["cpu"],"description":"WASM 沙箱仿射算子 y = scale * x + bias"}]"#.as_bytes();

#[unsafe(no_mangle)]
pub extern "C" fn nncoss_wasm_abi_version() -> u32 {
    1
}

#[unsafe(no_mangle)]
pub extern "C" fn nncoss_wasm_op_specs() -> i64 {
    let ptr = SPEC_JSON.as_ptr() as u64;
    let len = SPEC_JSON.len() as u64;
    ((ptr << 32) | len) as i64
}

#[unsafe(no_mangle)]
pub extern "C" fn nncoss_wasm_alloc(len: i32) -> i32 {
    if len <= 0 {
        return 0;
    }
    let Ok(layout) = Layout::from_size_align(len as usize, 8) else {
        return 0;
    };
    unsafe { alloc(layout) as i32 }
}

#[unsafe(no_mangle)]
pub extern "C" fn nncoss_wasm_free(ptr: i32, len: i32) {
    if ptr <= 0 || len <= 0 {
        return;
    }
    if let Ok(layout) = Layout::from_size_align(len as usize, 8) {
        unsafe { dealloc(ptr as *mut u8, layout) };
    }
}

fn parse_attr_f32(attrs: &str, key: &str, default_val: f32) -> f32 {
    let Some(idx) = attrs.find(key) else {
        return default_val;
    };
    let rest = &attrs[idx + key.len()..];
    let Some(colon) = rest.find(':') else {
        return default_val;
    };
    let after = rest[colon + 1..].trim_start();
    let end = after
        .find(|c: char| !(c.is_ascii_digit() || matches!(c, '.' | '-' | '+' | 'e' | 'E')))
        .unwrap_or(after.len());
    after[..end].parse::<f32>().unwrap_or(default_val)
}

#[unsafe(no_mangle)]
pub extern "C" fn nncoss_wasm_run_op(
    name_ptr: i32,
    name_len: i32,
    attrs_ptr: i32,
    attrs_len: i32,
    in_ptr: i32,
    in_f32_len: i32,
    out_ptr: i32,
    out_f32_cap: i32,
) -> i32 {
    if name_ptr <= 0 || name_len <= 0 || in_f32_len < 0 || out_f32_cap < in_f32_len {
        return -1;
    }
    let name_bytes = unsafe { std::slice::from_raw_parts(name_ptr as *const u8, name_len as usize) };
    if name_bytes != b"wasm.affine_scale" {
        return -2;
    }
    let attrs = if attrs_ptr > 0 && attrs_len > 0 {
        let b = unsafe { std::slice::from_raw_parts(attrs_ptr as *const u8, attrs_len as usize) };
        std::str::from_utf8(b).unwrap_or("")
    } else {
        ""
    };
    let scale = parse_attr_f32(attrs, "\"scale\"", 2.0);
    let bias = parse_attr_f32(attrs, "\"bias\"", 0.5);
    let n = in_f32_len as usize;
    let inp = unsafe { std::slice::from_raw_parts(in_ptr as *const f32, n) };
    let out = unsafe { std::slice::from_raw_parts_mut(out_ptr as *mut f32, n) };
    for i in 0..n {
        out[i] = inp[i] * scale + bias;
    }
    in_f32_len
}
