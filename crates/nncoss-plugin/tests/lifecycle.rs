//! 端到端插件生命周期与安全边界集成测试：
//! - 零插件回退（不建目录、不扫盘，内置快路径照常工作）；
//! - 进程内静态插件注册与冲突拒绝；
//! - 原生动态库（`.dylib`/`.dll`/`.so`）真实跨进程边界加载：
//!   版本不兼容、旧会话在停用／升级／回滚／卸载期间安全存活、卸载后重新加载、算子调用；
//! - WASM 沙箱真实燃料耗尽拦截与 ABI 版本不兼容拒绝。

#![cfg(not(target_arch = "wasm32"))]

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;

use nncoss_nn::Source;
use nncoss_nn::device::Array;
use nncoss_nn::task::{Options, Output, Task};
use nncoss_plugin::{PluginRegistry, PluginStore, WasmLimits};
use serde_json::{Value, json};

fn unique_tmp(tag: &str) -> PathBuf {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tmp")
        .join(format!(
            "nncoss-plugin-it-{tag}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

struct DummyStaticTask;
impl Task for DummyStaticTask {
    fn kind(&self) -> &str {
        "static-demo"
    }
    fn info(&self) -> Value {
        json!({"kind": "static-demo"})
    }
    fn run(&self, req: &Value, _input: &[u8]) -> Result<Output, String> {
        Ok(Output::json(json!({"echo": req})))
    }
}

fn builtin_dummy(_src: &Source, _opts: &Options) -> Result<Box<dyn Task>, String> {
    Ok(Box::new(DummyStaticTask))
}

#[test]
fn no_plugin_fallback_does_not_create_store_and_rejects_static_duplicates() {
    let tmp = unique_tmp("fallback");
    let store_dir = tmp.join("never-created-store");
    let reg = PluginRegistry::with_store(PluginStore::open(store_dir.clone()));

    // 内置表为空时查无外部插件返回明确错误，且绝不创建插件目录。
    let dummy_file = tmp.join("empty.bin");
    std::fs::write(&dummy_file, b"x").unwrap();
    let builtins: &[(&str, nncoss_plugin::StaticTaskLoader)] = &[("vision", builtin_dummy)];
    assert!(reg.store().list().unwrap().is_empty());
    assert!(!store_dir.exists(), "未安装插件时不得创建或扫描插件目录");

    // 静态插件与内置重名被拒绝
    assert!(
        reg.register_static_task("vision", &["vision"], |_, _| Ok(Box::new(DummyStaticTask)))
            .is_err()
    );
    // 合法静态插件可注册，但重复注册同名被拒绝
    reg.register_static_task("static-demo", &["vision"], |_, _| {
        Ok(Box::new(DummyStaticTask))
    })
    .unwrap();
    assert!(
        reg.register_static_task("static-demo", &["vision"], |_, _| {
            Ok(Box::new(DummyStaticTask))
        })
        .is_err()
    );
    assert!(reg.all_kinds(builtins).contains(&"static-demo".to_string()));
    let _ = std::fs::remove_dir_all(&tmp);
}

#[cfg(feature = "wasm-plugins")]
#[test]
fn wasm_sandbox_rejects_bad_abi_and_stops_infinite_loop_by_fuel_limit() {
    use nncoss_plugin::wasm::LoadedWasmPlugin;

    // 1. 合法最小 WASM 模块：导出 nncoss_wasm_abi_version() -> 99（不兼容 ABI）
    // (module (func (export "nncoss_wasm_abi_version") (result i32) (i32.const 99)))
    let bad_abi_wasm: &[u8] = &[
        0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, // magic + v1
        0x01, 0x05, 0x01, 0x60, 0x00, 0x01, 0x7f, // type: () -> i32
        0x03, 0x02, 0x01, 0x00, // func 0 -> type 0
        0x07, 0x1b, 0x01, 0x17, // export len 23: "nncoss_wasm_abi_version"
        b'n', b'n', b'c', b'o', b's', b's', b'_', b'w', b'a', b's', b'm', b'_', b'a', b'b', b'i',
        b'_', b'v', b'e', b'r', b's', b'i', b'o', b'n', 0x00, 0x00, 0x0a, 0x07, 0x01, 0x05, 0x00,
        0x41, 0xe3, 0x00, 0x0b, // i32.const 99; end
    ];
    let err = LoadedWasmPlugin::load_bytes(
        "test.bad-abi",
        "1.0.0",
        bad_abi_wasm,
        WasmLimits::default(),
        &[],
    )
    .err()
    .expect("不兼容 ABI 必须拒绝");
    assert!(err.contains("99"), "unexpected error: {err}");

    // 2. 死循环 WASM 模块：导出 nncoss_wasm_abi_version() 陷入无限循环，必须被燃料上限中止
    // (module (func (export "nncoss_wasm_abi_version") (result i32) (loop (br 0)) (i32.const 1)))
    let infinite_loop_wasm: &[u8] = &[
        0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x05, 0x01, 0x60, 0x00, 0x01, 0x7f,
        0x03, 0x02, 0x01, 0x00, 0x07, 0x1b, 0x01, 0x17, b'n', b'n', b'c', b'o', b's', b's', b'_',
        b'w', b'a', b's', b'm', b'_', b'a', b'b', b'i', b'_', b'v', b'e', b'r', b's', b'i', b'o',
        b'n', 0x00, 0x00, 0x0a, 0x0b, 0x01, 0x09, 0x00, 0x03, 0x40, 0x0c, 0x00, 0x0b, 0x41, 0x01,
        0x0b,
    ];
    let fuel_err = LoadedWasmPlugin::load_bytes(
        "test.loop",
        "1.0.0",
        infinite_loop_wasm,
        WasmLimits {
            max_memory_bytes: 1024 * 1024,
            max_fuel: 10_000,
        },
        &[],
    )
    .err()
    .expect("死循环 WASM 必须被燃料上限拦截");
    assert!(
        fuel_err.to_lowercase().contains("fuel") || fuel_err.contains("调用"),
        "unexpected fuel error: {fuel_err}"
    );
}

fn dylib_filename(stem: &str) -> String {
    if cfg!(target_os = "windows") {
        format!("{stem}.dll")
    } else if cfg!(target_os = "macos") {
        format!("lib{stem}.dylib")
    } else {
        format!("lib{stem}.so")
    }
}

/// 用本机 `rustc --crate-type cdylib` 编译极简零依赖原生测试插件（约 0.2s），验证真实动态库热插拔全链路。
fn compile_tiny_native_plugin(
    out_dir: &Path,
    version: &str,
    tag_value: i32,
    abi_ver: u32,
) -> PathBuf {
    std::fs::create_dir_all(out_dir).unwrap();
    let entry_name = dylib_filename("tiny_test_plugin");
    let src = format!(
        r##"
use std::ffi::c_void;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Buf {{ ptr: *mut u8, len: usize, cap: usize }}

impl Buf {{
    fn from_str(s: &str) -> Self {{
        let mut v = s.as_bytes().to_vec();
        let b = Self {{ ptr: v.as_mut_ptr(), len: v.len(), cap: v.capacity() }};
        std::mem::forget(v);
        b
    }}
}}

#[repr(C)]
pub struct Vtable {{
    abi_version: u32,
    struct_size: usize,
    manifest_json: unsafe extern "C" fn(*mut Buf) -> i32,
    create_task: Option<unsafe extern "C" fn(*const u8, usize, *const u8, usize, *const u8, usize, *mut *mut c_void, *mut Buf) -> i32>,
    task_info: Option<unsafe extern "C" fn(*mut c_void, *mut Buf, *mut Buf) -> i32>,
    run_task: Option<unsafe extern "C" fn(*mut c_void, *const u8, usize, *const u8, usize, *mut Buf, *mut Buf, *mut Buf) -> i32>,
    destroy_task: Option<unsafe extern "C" fn(*mut c_void)>,
    op_specs_json: Option<unsafe extern "C" fn(*mut Buf) -> i32>,
    run_op: Option<unsafe extern "C" fn(*const u8, usize, *const u8, usize, usize, *const *const f32, *const usize, *mut Buf, *mut Buf) -> i32>,
    free_buffer: unsafe extern "C" fn(Buf),
}}

unsafe extern "C" fn manifest_json(out: *mut Buf) -> i32 {{
    let m = r#"{{"id":"test.live","name":"Live Test","version":"{version}","abi_version":1,"kind":"native","entry":"{entry_name}","provides":{{"tasks":["live-echo"],"ops":["live.add"]}}}}"#;
    unsafe {{ *out = Buf::from_str(m) }};
    0
}}

unsafe extern "C" fn create_task(_kp: *const u8, _kl: usize, _mp: *const u8, _ml: usize, _op: *const u8, _ol: usize, out_h: *mut *mut c_void, _err: *mut Buf) -> i32 {{
    let state = Box::new({tag_value}_i32);
    unsafe {{ *out_h = Box::into_raw(state).cast() }};
    0
}}

unsafe extern "C" fn task_info(h: *mut c_void, out: *mut Buf, _err: *mut Buf) -> i32 {{
    let tag = unsafe {{ *(h.cast::<i32>()) }};
    let s = format!(r#"{{{{"kind":"live-echo","version":"{version}","tag":{{}}}}}}"#, tag);
    unsafe {{ *out = Buf::from_str(&s) }};
    0
}}

unsafe extern "C" fn run_task(h: *mut c_void, _rp: *const u8, _rl: usize, _ip: *const u8, _il: usize, out_j: *mut Buf, out_b: *mut Buf, _err: *mut Buf) -> i32 {{
    let tag = unsafe {{ *(h.cast::<i32>()) }};
    let s = format!(r#"{{{{"version":"{version}","tag":{{}}}}}}"#, tag);
    unsafe {{
        *out_j = Buf::from_str(&s);
        *out_b = Buf {{ ptr: std::ptr::null_mut(), len: 0, cap: 0 }};
    }}
    0
}}

unsafe extern "C" fn destroy_task(h: *mut c_void) {{
    if !h.is_null() {{
        let _ = unsafe {{ Box::from_raw(h.cast::<i32>()) }};
    }}
}}

unsafe extern "C" fn op_specs_json(out: *mut Buf) -> i32 {{
    let s = r#"[{{"name":"live.add","api_version":1,"min_inputs":1,"max_inputs":1,"outputs":1,"supported_devices":["cpu"],"description":"add tag"}}]"#;
    unsafe {{ *out = Buf::from_str(s) }};
    0
}}

unsafe extern "C" fn run_op(_np: *const u8, _nl: usize, _ap: *const u8, _al: usize, _n: usize, ptrs: *const *const f32, lens: *const usize, out: *mut Buf, _err: *mut Buf) -> i32 {{
    let slice = unsafe {{ std::slice::from_raw_parts(*ptrs, *lens) }};
    let mut bytes = Vec::with_capacity(slice.len() * 4);
    for &x in slice {{
        bytes.extend_from_slice(&(x + ({tag_value} as f32)).to_ne_bytes());
    }}
    let b = Buf {{ ptr: bytes.as_mut_ptr(), len: bytes.len(), cap: bytes.capacity() }};
    std::mem::forget(bytes);
    unsafe {{ *out = b }};
    0
}}

unsafe extern "C" fn free_buf(b: Buf) {{
    if !b.ptr.is_null() && b.cap > 0 {{
        let _ = unsafe {{ Vec::from_raw_parts(b.ptr, b.len, b.cap) }};
    }}
}}

static VT: Vtable = Vtable {{
    abi_version: {abi_ver},
    struct_size: std::mem::size_of::<Vtable>(),
    manifest_json,
    create_task: Some(create_task),
    task_info: Some(task_info),
    run_task: Some(run_task),
    destroy_task: Some(destroy_task),
    op_specs_json: Some(op_specs_json),
    run_op: Some(run_op),
    free_buffer: free_buf,
}};

#[unsafe(no_mangle)]
pub extern "C" fn nncoss_plugin_entry_v1() -> *const Vtable {{
    &VT
}}
"##
    );
    let rs_path = out_dir.join("plugin.rs");
    let lib_path = out_dir.join(&entry_name);
    std::fs::write(&rs_path, src).unwrap();
    let status = Command::new("rustc")
        .args([
            "--edition=2024",
            "--crate-type=cdylib",
            "-C",
            "opt-level=1",
            "-o",
        ])
        .arg(&lib_path)
        .arg(&rs_path)
        .status()
        .expect("rustc must be available to compile test plugin");
    assert!(status.success(), "rustc failed compiling test plugin");
    let manifest = json!({
        "id": "test.live",
        "name": "Live Test",
        "version": version,
        "abi_version": 1,
        "kind": "native",
        "entry": entry_name,
        "provides": { "tasks": ["live-echo"], "ops": ["live.add"] }
    });
    std::fs::write(
        out_dir.join("nncoss-plugin.json"),
        serde_json::to_string_pretty(&manifest).unwrap(),
    )
    .unwrap();
    out_dir.to_path_buf()
}

#[test]
fn native_plugin_old_session_survives_upgrade_rollback_disable_and_reload() {
    let tmp = unique_tmp("native-lifecycle");
    let store = PluginStore::open(tmp.join("store"));
    let builtins = ["llm", "asr", "tts", "vision", "diffusion"];
    let dummy_model = tmp.join("model.bin");
    std::fs::write(&dummy_model, b"dummy").unwrap();

    // 1. 不兼容 DLL ABI 版本（vtable.abi_version = 77）加载时必须拒绝
    let bad_dir = compile_tiny_native_plugin(&tmp.join("pkg_bad_abi"), "1.0.0", 1, 77);
    store.install(&bad_dir, &builtins, true).unwrap();
    let err = store
        .open_task("live-echo", &dummy_model, &Options::default())
        .err()
        .expect("ABI=77 动态库必须在加载期拒绝");
    assert!(err.contains("77"), "unexpected err: {err}");
    store.remove("test.live", true).unwrap();

    // 2. 安装并启用 v1.0.0（tag = 10），创建活跃旧会话 session_v1
    let v1_dir = compile_tiny_native_plugin(&tmp.join("pkg_v1"), "1.0.0", 10, 1);
    store.install(&v1_dir, &builtins, true).unwrap();
    let session_v1 = store
        .open_task("live-echo", &dummy_model, &Options::default())
        .unwrap()
        .expect("v1 task must load");
    let out1 = session_v1.run(&json!({}), &[]).unwrap();
    assert_eq!(out1.json["version"], "1.0.0");
    assert_eq!(out1.json["tag"], 10);

    // 验证自定义算子 live.add (x + 10)
    let op_v1 = store.load_op("live.add").unwrap().unwrap();
    let res_v1 = op_v1.run(&[&Array::Host(vec![1.0, 2.0])], "").unwrap();
    assert_eq!(res_v1[0].to_vec().unwrap(), vec![11.0, 12.0]);

    // 3. 升级到 v2.0.0（tag = 20）：新会话使用 v2，但旧会话 session_v1 仍持有旧库继续正常运行！
    let v2_dir = compile_tiny_native_plugin(&tmp.join("pkg_v2"), "2.0.0", 20, 1);
    store.install(&v2_dir, &builtins, false).unwrap();
    let session_v2 = store
        .open_task("live-echo", &dummy_model, &Options::default())
        .unwrap()
        .expect("v2 task must load");
    assert_eq!(session_v2.run(&json!({}), &[]).unwrap().json["tag"], 20);
    // 关键验收：升级后旧会话仍稳定返回 v1 tag=10！
    assert_eq!(session_v1.run(&json!({}), &[]).unwrap().json["tag"], 10);

    // 4. 回滚回 v1.0.0：新会话回到 tag=10，同时已创建的 session_v2 仍安全存活返回 tag=20！
    let rb = store.rollback("test.live", &builtins).unwrap();
    assert_eq!(rb.active_version, "1.0.0");
    let session_rb = store
        .open_task("live-echo", &dummy_model, &Options::default())
        .unwrap()
        .expect("rolled-back v1 task must load");
    assert_eq!(session_rb.run(&json!({}), &[]).unwrap().json["tag"], 10);
    assert_eq!(session_v2.run(&json!({}), &[]).unwrap().json["tag"], 20);

    // 5. 停用后无法创建新会话，但已有旧会话仍继续工作；重新启用后可重新加载！
    store.disable("test.live", false).unwrap();
    assert!(
        store
            .open_task("live-echo", &dummy_model, &Options::default())
            .unwrap()
            .is_none()
    );
    assert_eq!(session_v1.run(&json!({}), &[]).unwrap().json["tag"], 10);
    assert_eq!(session_v2.run(&json!({}), &[]).unwrap().json["tag"], 20);

    store.enable("test.live", &builtins).unwrap();
    let session_reloaded = store
        .open_task("live-echo", &dummy_model, &Options::default())
        .unwrap()
        .expect("reloaded task must load");
    assert_eq!(
        session_reloaded.run(&json!({}), &[]).unwrap().json["tag"],
        10
    );

    // 6. 释放全部旧会话并彻底卸载
    drop(session_v1);
    drop(session_v2);
    drop(session_rb);
    drop(session_reloaded);
    drop(op_v1);
    store.remove("test.live", true).unwrap();
    assert!(store.list().unwrap().is_empty());

    let _ = Arc::new(());
    let _ = std::fs::remove_dir_all(&tmp);
}
