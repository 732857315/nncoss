//! 板栗质检独立业务插件（`nncoss.chestnut-quality`）。
//!
//! 将板栗业务规则（商检分等、重量分级、缺陷严重度映射、批次合格判定与不可逆坏果汇总）
//! 隔离在外部原生动态库中，底层视觉前向与多目标追踪仍复用通用 `nncoss-vision` 引擎（零热路径开销、
//! CPU / Vulkan GPU 0-ULP 一致）。主程序 `nncoss` 无需重新编译即可按需加载本插件。

use std::ffi::c_void;
use std::path::Path;

use nncoss_nn::Source;
use nncoss_nn::task::{Options, Output, Task};
use nncoss_plugin::abi::{
    NNCOSS_PLUGIN_ABI_V1, NNCOSS_PLUGIN_ERR_INVALID_ARG, NNCOSS_PLUGIN_OK, NncossPluginBuffer,
    NncossPluginV1,
};
use nncoss_plugin::sdk::{
    WireOpSpec, adapt_create_task, adapt_destroy_task, adapt_run_task, adapt_task_info, ffi_guard,
    standard_free_buffer, str_from_raw, write_err,
};
use serde_json::{Value, json};

const KIND: &str = "chestnut-quality";

#[cfg(target_os = "windows")]
const ENTRY_NAME: &str = "nncoss_chestnut_quality.dll";
#[cfg(target_os = "macos")]
const ENTRY_NAME: &str = "libnncoss_chestnut_quality.dylib";
#[cfg(all(not(target_os = "windows"), not(target_os = "macos")))]
const ENTRY_NAME: &str = "libnncoss_chestnut_quality.so";

/// 板栗业务规则包装任务：热路径直接调用内建 `VisionTask`（无逐算子跨库调用），仅在帧末附加板栗商检分级。
struct ChestnutQualityTask {
    inner: Box<dyn Task>,
}

fn classify_weight_tier(grams: Option<f64>) -> &'static str {
    match grams {
        Some(g) if g >= 18.0 => "特大板栗(>=18g)",
        Some(g) if g >= 12.0 => "优质中大果(12-18g)",
        Some(g) if g > 0.0 => "小果(<12g)",
        _ => "未标定重量",
    }
}

fn enrich_chestnut_business_rules(mut payload: Value) -> Value {
    let mut grade_counts = [0usize; 4]; // [特级, 一级, 二级, 坏果拒收]
    let mut bad_locked = 0usize;
    let mut total = 0usize;

    if let Some(objs) = payload.get_mut("objects").and_then(Value::as_array_mut) {
        total = objs.len();
        for obj in objs.iter_mut() {
            let verdict = obj
                .get("quality")
                .and_then(|q| q.get("verdict"))
                .and_then(Value::as_str)
                .unwrap_or("Pending");
            let bad_prob = obj.get("bad_prob").and_then(Value::as_f64).unwrap_or(0.0);
            let is_bad = verdict.contains("Bad") || bad_prob >= 0.5;
            let good_prob = (1.0 - bad_prob).clamp(0.0, 1.0);
            let weight_g = obj
                .get("physical")
                .and_then(|p| p.get("theoretical_weight_g"))
                .and_then(Value::as_f64);
            let (grade, action) = if is_bad {
                bad_locked += 1;
                grade_counts[3] += 1;
                ("坏果拒收", "剔除（不可逆坏果锁存）")
            } else if good_prob >= 0.90 && weight_g.unwrap_or(15.0) >= 15.0 {
                grade_counts[0] += 1;
                ("特级果", "精品包装")
            } else if good_prob >= 0.75 {
                grade_counts[1] += 1;
                ("一级果", "标准包装")
            } else {
                grade_counts[2] += 1;
                ("二级果", "复检/加工")
            };
            if let Some(map) = obj.as_object_mut() {
                map.insert(
                    "chestnut_grade".into(),
                    json!({
                        "grade": grade,
                        "action": action,
                        "weight_tier": classify_weight_tier(weight_g),
                    }),
                );
            }
        }
    }

    let bad_ratio = if total > 0 {
        bad_locked as f64 / total as f64
    } else {
        0.0
    };
    let batch_verdict = if total == 0 {
        "EMPTY"
    } else if bad_locked == 0 {
        "PASS"
    } else if bad_ratio <= 0.10 {
        "SORT"
    } else {
        "REJECT"
    };

    if let Some(map) = payload.as_object_mut() {
        map.insert(
            "chestnut_business".into(),
            json!({
                "plugin": "nncoss.chestnut-quality",
                "plugin_version": env!("CARGO_PKG_VERSION"),
                "batch_verdict": batch_verdict,
                "bad_ratio": (bad_ratio * 10000.0).round() / 10000.0,
                "grades": {
                    "premium": grade_counts[0],
                    "grade1": grade_counts[1],
                    "grade2": grade_counts[2],
                    "rejected_bad": grade_counts[3],
                }
            }),
        );
    }
    payload
}

impl Task for ChestnutQualityTask {
    fn kind(&self) -> &str {
        KIND
    }

    fn info(&self) -> Value {
        let mut info = self.inner.info();
        if let Some(map) = info.as_object_mut() {
            map.insert("kind".into(), json!(KIND));
            map.insert("plugin_id".into(), json!("nncoss.chestnut-quality"));
            map.insert(
                "plugin_version".into(),
                json!(env!("CARGO_PKG_VERSION")),
            );
            map.insert(
                "business_domain".into(),
                json!("板栗质检分级与不可逆坏果锁存"),
            );
        }
        info
    }

    fn run(&self, request: &Value, input: &[u8]) -> Result<Output, String> {
        let mut out = self.inner.run(request, input)?;
        out.json = enrich_chestnut_business_rules(out.json);
        Ok(out)
    }
}

unsafe extern "C" fn manifest_json(out_json: *mut NncossPluginBuffer) -> i32 {
    if out_json.is_null() {
        return NNCOSS_PLUGIN_ERR_INVALID_ARG;
    }
    let m = json!({
        "id": "nncoss.chestnut-quality",
        "name": "板栗质检业务插件",
        "version": env!("CARGO_PKG_VERSION"),
        "abi_version": NNCOSS_PLUGIN_ABI_V1,
        "kind": "native",
        "entry": ENTRY_NAME,
        "description": "将板栗商检分级、重量档位、缺陷处置与批次验收规则从通用视觉引擎中解耦为独立动态库插件",
        "capabilities": ["cpu", "gpu", "vision", "custom_op"],
        "provides": {
            "tasks": [KIND],
            "ops": ["chestnut.grade_score"]
        }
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
                let inner = nncoss_vision::load_task(&src, options)?;
                Ok(Box::new(ChestnutQualityTask { inner }))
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

unsafe extern "C" fn op_specs_json(out_json: *mut NncossPluginBuffer) -> i32 {
    if out_json.is_null() {
        return NNCOSS_PLUGIN_ERR_INVALID_ARG;
    }
    let specs = vec![WireOpSpec {
        name: "chestnut.grade_score".into(),
        api_version: 1,
        min_inputs: 1,
        max_inputs: 1,
        outputs: 1,
        supported_devices: vec!["cpu".into()],
        description: "按好果概率与缺陷惩罚计算板栗综合商检分（[0, 100]）".into(),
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
            if op_name != "chestnut.grade_score" {
                return Err(format!("未知算子：{op_name}"));
            }
            let attrs_str = str_from_raw(attrs_json_ptr, attrs_json_len)?;
            let penalty = serde_json::from_str::<Value>(attrs_str)
                .ok()
                .and_then(|v| v["defect_penalty"].as_f64())
                .unwrap_or(0.0) as f32;
            let slice = std::slice::from_raw_parts(*in_ptrs, *in_lens);
            let out: Vec<f32> = slice
                .iter()
                .map(|&good_p| ((good_p.clamp(0.0, 1.0) - penalty).clamp(0.0, 1.0)) * 100.0)
                .collect();
            *out_f32_bytes = NncossPluginBuffer::from_f32_vec(&out);
            Ok(())
        })
    }
}

static VTABLE: NncossPluginV1 = NncossPluginV1 {
    abi_version: NNCOSS_PLUGIN_ABI_V1,
    struct_size: std::mem::size_of::<NncossPluginV1>(),
    manifest_json,
    create_task: Some(create_task),
    task_info: Some(task_info),
    run_task: Some(run_task),
    destroy_task: Some(destroy_task),
    op_specs_json: Some(op_specs_json),
    run_op: Some(run_op),
    free_buffer: standard_free_buffer,
};

#[unsafe(no_mangle)]
pub extern "C" fn nncoss_plugin_entry_v1() -> *const NncossPluginV1 {
    &VTABLE
}
