//! 纯 Rust Vulkan SPIR-V 内核构建器与清单校验器（完全替代原 `tools/build_gpu_kernels.py`）。
//!
//! 流程：`rustc（wasm32，-O0）→ nncoss-gpuc kernel → LLVM opt -O3 → nncoss-gpuc shared
//! → LLVM llc（SPIR-V 后端）→ nncoss-gpuc merges → spirv-val`。
//!
//! `nncoss-gpuc build --check` 仅核对 `crates/nncoss-gpu/kernels/manifest.json` 记录的
//! 源码与 SPIR-V 的 SHA-256，不依赖 LLVM 或 Python（CI `gpu-acceptance` 直接调用）。

use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use nncoss_core::sha256::sha256_file;
use serde_json::{Map, Value, json};

const TRIPLE: &str = "spirv-unknown-vulkan1.3-compute";

/// 全部 GPU 内核名与每组线程数，与 `nncoss-gpu` 调度严格一致。
const KERNELS: &[(&str, u32)] = &[
    ("vector_add", 64),
    ("q8_matvec_f32", 64),
    ("probe_math", 64),
    ("probe_subgroup", 64),
    ("embed_bf16", 256),
    ("embed_f32", 256),
    ("embed_q8", 256),
    ("rms_norm", 256),
    ("matvec_norm", 256),
    ("matvec_norm32", 256),
    ("matvec_norm_swiglu", 256),
    ("matvec_norm_swiglu32", 256),
    ("matvec_quantize_add", 256),
    ("matvec_quantize_add32", 256),
    ("matvec_merge_add", 256),
    ("matvec_merge_add32", 256),
    ("matvec_loaded", 256),
    ("matvec_loaded32", 256),
    ("bf16_matvec", 64),
    ("qk_rope_cache", 128),
    ("attention", 128),
    ("attention_gqa2", 128),
    ("attention_prefill", 128),
    ("norm_rows", 256),
    ("swiglu_rows", 64),
    ("quantize_rows_q8", 64),
    ("finish_rows", 128),
    ("gemm64", 64),
    ("gemm64_add", 64),
    ("gemm32", 64),
    ("gemm32_add", 64),
    ("qk_rope_cache_f32", 128),
    ("attention_f32", 128),
    ("attention_prefill_f32", 128),
    ("merge_rows", 128),
    ("dense_matvec", 256),
    ("dense_matvec_add", 256),
    ("dense_matvec_swiglu", 256),
    ("dense_gemm", 256),
    ("dense_gemm_add", 256),
    ("dense_gemm_swiglu", 256),
    ("matvec_norm_dot", 256),
    ("matvec_norm32_dot", 256),
    ("matvec_norm_swiglu_dot", 256),
    ("matvec_norm_swiglu32_dot", 256),
    ("matvec_quantize_add_dot", 256),
    ("matvec_quantize_add32_dot", 256),
    ("matvec_merge_add_dot", 256),
    ("matvec_merge_add32_dot", 256),
    ("matvec_loaded_dot", 256),
    ("matvec_loaded32_dot", 256),
    ("gemm64_dot", 64),
    ("gemm64_add_dot", 64),
    ("gemm32_dot", 64),
    ("gemm32_add_dot", 64),
    ("gemm64_dot32", 128),
    ("gemm64_add_dot32", 128),
    ("gemm32_dot32", 128),
    ("gemm32_add_dot32", 128),
    ("matvec_q4_norm", 256),
    ("matvec_q4_norm_swiglu", 256),
    ("matvec_q4_quantize_add", 256),
    ("matvec_q4_merge_add", 256),
    ("matvec_q4_loaded", 256),
    ("matvec_q4_norm_dot", 256),
    ("matvec_q4_norm_swiglu_dot", 256),
    ("matvec_q4_quantize_add_dot", 256),
    ("matvec_q4_merge_add_dot", 256),
    ("matvec_q4_loaded_dot", 256),
    ("quantize_rows_q4", 64),
    ("embed_q4", 256),
    ("gemm_q4", 64),
    ("gemm_q4_add", 64),
    ("gemm_q4_swiglu", 64),
    ("gemm_q4_dot", 64),
    ("gemm_q4_add_dot", 64),
    ("gemm_q4_swiglu_dot", 64),
    ("nn_gemm", 256),
    ("nn_gemm_fast", 256),
    ("nn_gemm_conv1d", 256),
    ("nn_gemm_conv2d", 256),
    ("nn_gemm_conv2d_fast", 256),
    ("nn_gemm_conv2d_batch", 256),
    ("nn_gemm_conv2d_batch_fast", 256),
    ("nn_layer_norm", 64),
    ("nn_rms_norm", 64),
    ("nn_grouped_rms_norm", 64),
    ("nn_layer_norm_fast", 64),
    ("nn_rms_norm_fast", 64),
    ("nn_relu", 256),
    ("nn_gelu", 256),
    ("nn_gelu_tanh", 256),
    ("nn_silu", 256),
    ("nn_sigmoid", 256),
    ("nn_gated_identity", 256),
    ("nn_gated_relu", 256),
    ("nn_gated_gelu", 256),
    ("nn_gated_gelu_tanh", 256),
    ("nn_gated_silu", 256),
    ("nn_gated_sigmoid", 256),
    ("nn_add", 256),
    ("nn_add_scaled", 256),
    ("nn_snake", 256),
    ("nn_clamp", 256),
    ("nn_rope", 256),
    ("nn_attention", 64),
    ("nn_attention_fast", 64),
    ("nn_attention_tiled", 64),
    ("nn_attention_tiled_fast", 64),
    ("nn_attention_tiled64", 128),
    ("nn_attention_tiled64_fast", 128),
    ("nn_conv1d_single", 256),
    ("nn_depthwise1d", 256),
    ("nn_overlap_add", 256),
    ("nn_depthwise2d", 256),
    ("nn_max_pool2d", 256),
    ("nn_avg_pool2d", 256),
    ("nn_global_avg_pool2d", 256),
    ("nn_upsample2d", 256),
    ("nn_roi_align2d", 256),
    ("nn_slice_channels", 256),
    ("nn_scatter_channels", 256),
    ("nn_group_norm", 64),
    ("nn_deltanet_step", 64),
    ("quantize_rows_q8k", 64),
    ("nn_matvec_q4k", 64),
    ("nn_matvec_q5k", 64),
    ("nn_matvec_q6k", 64),
];

fn repo_root() -> Result<PathBuf, String> {
    if let Ok(cwd) = env::current_dir()
        && cwd.join("crates/nncoss-gpu-kernels/src/lib.rs").is_file()
    {
        return Ok(cwd);
    }
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    if let Some(root) = manifest_dir.parent().and_then(Path::parent)
        && root.join("crates/nncoss-gpu-kernels/src/lib.rs").is_file()
    {
        return Ok(root.to_path_buf());
    }
    Err("无法定位 nncoss 仓库根目录（缺少 crates/nncoss-gpu-kernels/src/lib.rs）".into())
}

fn kernel_sources(root: &Path) -> Result<Vec<PathBuf>, String> {
    let dir = root.join("crates/nncoss-gpu-kernels/src");
    let mut files = Vec::new();
    for entry in fs::read_dir(&dir).map_err(|e| format!("读取 {} 失败：{e}", dir.display()))? {
        let path = entry.map_err(|e| e.to_string())?.path();
        if path.extension().and_then(|s| s.to_str()) == Some("rs") {
            files.push(path);
        }
    }
    files.sort();
    files.push(root.join("crates/nncoss-gpuc/src/lib.rs"));
    files.push(root.join("crates/nncoss-gpuc/src/build.rs"));
    Ok(files)
}

fn compute_hashes(root: &Path, sources: &[PathBuf]) -> Result<BTreeMap<String, String>, String> {
    let out_dir = root.join("crates/nncoss-gpu/kernels");
    let mut all = sources.to_vec();
    for (kernel, _) in KERNELS {
        all.push(out_dir.join(format!("{kernel}.spv")));
    }
    let mut map = BTreeMap::new();
    for path in all {
        let rel = path
            .strip_prefix(root)
            .map_err(|e| e.to_string())?
            .to_string_lossy()
            .replace('\\', "/");
        let digest =
            sha256_file(&path).map_err(|e| format!("计算 {} 哈希失败：{e}", path.display()))?;
        map.insert(rel, digest);
    }
    Ok(map)
}

fn expected_kernels_json() -> Value {
    Value::Array(
        KERNELS
            .iter()
            .map(|&(name, threads)| json!([name, threads]))
            .collect(),
    )
}

fn module_names() -> BTreeSet<String> {
    KERNELS
        .iter()
        .map(|(name, _)| format!("{name}.spv"))
        .collect()
}

fn check_modules(names: &BTreeSet<String>) -> Result<(), String> {
    let expected = module_names();
    if let Some(missing) = expected.difference(names).next() {
        return Err(format!("缺少已注册的内核 {missing}"));
    }
    if let Some(extra) = names.difference(&expected).next() {
        return Err(format!("发现未注册的内核 {extra}"));
    }
    Ok(())
}

#[test]
fn manifest_rejects_missing_and_unregistered_modules() {
    let mut names = module_names();
    assert_eq!(names.len(), KERNELS.len());
    check_modules(&names).unwrap();
    let first = names.pop_first().unwrap();
    assert!(check_modules(&names).is_err());
    names.insert(first);
    names.insert("orphan.spv".to_string());
    assert!(check_modules(&names).is_err());
}

fn check_manifest(root: &Path) -> Result<(), String> {
    let dir = root.join("crates/nncoss-gpu/kernels");
    let mut names = BTreeSet::new();
    for entry in fs::read_dir(&dir).map_err(|e| e.to_string())? {
        let path = entry.map_err(|e| e.to_string())?.path();
        let extension = path.extension().and_then(|s| s.to_str());
        if extension.is_some_and(|s| s.eq_ignore_ascii_case("spv")) {
            let name = path.file_name().ok_or("内核路径无文件名")?;
            names.insert(name.to_string_lossy().into_owned());
        }
    }
    check_modules(&names)?;
    let manifest_path = root.join("crates/nncoss-gpu/kernels/manifest.json");
    if !manifest_path.is_file() {
        return Err(
            "缺少 crates/nncoss-gpu/kernels/manifest.json：请运行 cargo run -p nncoss-gpuc -- build"
                .into(),
        );
    }
    let text = fs::read_to_string(&manifest_path)
        .map_err(|e| format!("读取 {} 失败：{e}", manifest_path.display()))?;
    let recorded: Value =
        serde_json::from_str(&text).map_err(|e| format!("解析 manifest.json 失败：{e}"))?;
    let sources = kernel_sources(root)?;
    let expected_files = compute_hashes(root, &sources)?;

    let recorded_files = recorded
        .get("files")
        .and_then(Value::as_object)
        .ok_or("manifest.json 缺少 files 对象")?;
    let mut keys: BTreeSet<String> = recorded_files.keys().cloned().collect();
    keys.extend(expected_files.keys().cloned());

    let mut stale = Vec::new();
    for key in keys {
        let rec = recorded_files.get(&key).and_then(Value::as_str);
        let exp = expected_files.get(&key).map(String::as_str);
        if rec != exp {
            stale.push(key);
        }
    }
    if recorded.get("kernels") != Some(&expected_kernels_json()) {
        stale.push("KERNELS 列表".into());
    }
    if !stale.is_empty() {
        return Err(format!(
            "SPIR-V 与源码不符，请用 LLVM 23 运行 cargo run -p nncoss-gpuc -- build 重新生成：\n  {}",
            stale.join("\n  ")
        ));
    }
    let llvm = recorded
        .get("llvm")
        .and_then(Value::as_str)
        .unwrap_or("LLVM");
    println!(
        "GPU 内核清单一致：{} 个内核，{} 个源文件（{llvm}）",
        KERNELS.len(),
        sources.len()
    );
    Ok(())
}

fn find_tool(name: &str, env_var: &str) -> Result<PathBuf, String> {
    let try_in = |base: &Path| -> Option<PathBuf> {
        let direct = base.join(name);
        if direct.is_file() {
            return Some(direct);
        }
        #[cfg(windows)]
        {
            let exe = base.join(format!("{name}.exe"));
            if exe.is_file() {
                return Some(exe);
            }
        }
        None
    };
    if let Ok(value) = env::var(env_var) {
        let p = Path::new(&value);
        // 兼容标准环境变量语义（如 RUSTC=/path/to/rustc 直接指向可执行文件）以及目录路径。
        if p.is_file() {
            return Ok(p.to_path_buf());
        }
        if let Some(found) = try_in(p) {
            return Ok(found);
        }
        return Err(format!(
            "找不到 {name}：已设置 {env_var}={value} 但文件不存在"
        ));
    }
    let paths = env::var_os("PATH").unwrap_or_default();
    for dir in env::split_paths(&paths) {
        if let Some(found) = try_in(&dir) {
            return Ok(found);
        }
    }
    Err(format!("找不到 {name}：请设置 {env_var} 或把它加入 PATH"))
}

fn run_cmd(program: &Path, args: &[String]) -> Result<String, String> {
    let output = Command::new(program)
        .args(args)
        .output()
        .map_err(|e| format!("启动 {} 失败：{e}", program.display()))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let tail = if stderr.len() > 4000 {
            let start = stderr
                .char_indices()
                .map(|(i, _)| i)
                .find(|&i| i >= stderr.len() - 4000)
                .unwrap_or(0);
            &stderr[start..]
        } else {
            &stderr
        };
        return Err(format!(
            "{} 失败：\n{tail}",
            program
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("command")
        ));
    }
    Ok(String::from_utf8_lossy(&output.stdout).into_owned())
}

pub fn run(args: &[String]) -> Result<(), String> {
    let root = repo_root()?;
    if args.len() == 1 && args[0] == "--check" {
        return check_manifest(&root);
    }
    let known: BTreeSet<&str> = KERNELS.iter().map(|&(k, _)| k).collect();
    for name in args {
        if !known.contains(name.as_str()) {
            return Err(format!(
                "未知内核或选项：{name}\n用法：nncoss-gpuc build [--check | 内核名…]"
            ));
        }
    }

    let opt = find_tool("opt", "NNCOSS_LLVM_BIN")?;
    let llc = find_tool("llc", "NNCOSS_LLVM_BIN")?;
    let validator = find_tool("spirv-val", "NNCOSS_SPIRV_TOOLS_BIN")?;
    let rustc = find_tool("rustc", "RUSTC")?;
    let version = run_cmd(&llc, &["--version".into()])?;
    if !version.contains("spirv ") {
        return Err("llc 没有 SPIR-V 后端（需要 LLVM 23 或更新的版本）".into());
    }
    let llvm = version
        .lines()
        .find(|line| line.contains("LLVM version"))
        .map(str::trim)
        .unwrap_or("LLVM")
        .to_string();

    let work = root.join("tmp/gpu-kernels");
    let output_dir = root.join("crates/nncoss-gpu/kernels");
    fs::create_dir_all(&work).map_err(|e| format!("创建临时目录失败：{e}"))?;
    fs::create_dir_all(&output_dir).map_err(|e| format!("创建输出目录失败：{e}"))?;

    let source_lib = root.join("crates/nncoss-gpu-kernels/src/lib.rs");
    let module_ll = work.join("kernels.ll");
    run_cmd(
        &rustc,
        &[
            "--edition".into(),
            "2024".into(),
            "--crate-type=lib".into(),
            "--crate-name".into(),
            "nncoss_gpu_kernels".into(),
            "--target".into(),
            "wasm32-unknown-unknown".into(),
            "-C".into(),
            "opt-level=0".into(),
            "-C".into(),
            "panic=abort".into(),
            "-C".into(),
            "debug-assertions=off".into(),
            "-C".into(),
            "overflow-checks=off".into(),
            "--emit=llvm-ir".into(),
            "-o".into(),
            module_ll.display().to_string(),
            source_lib.display().to_string(),
        ],
    )?;
    let module_ir =
        fs::read_to_string(&module_ll).map_err(|e| format!("读取 kernels.ll 失败：{e}"))?;

    for &(kernel, threads) in KERNELS {
        if !args.is_empty() && !args.iter().any(|k| k == kernel) {
            continue;
        }
        let lowered_path = work.join(format!("{kernel}.kernel.ll"));
        let optimized_path = work.join(format!("{kernel}.opt.ll"));
        let final_path = work.join(format!("{kernel}.shared.ll"));
        let raw_spv = work.join(format!("{kernel}.llc.spv"));
        let spirv_path = output_dir.join(format!("{kernel}.spv"));

        // 直接在进程内调用 nncoss_gpuc 的改写通道（无需反复 spawn 子进程）
        let lowered = nncoss_gpuc::lower_kernel(&module_ir, kernel, threads)?;
        fs::write(&lowered_path, lowered).map_err(|e| e.to_string())?;
        run_cmd(
            &opt,
            &[
                "-O3".into(),
                format!("-mtriple={TRIPLE}"),
                "-S".into(),
                lowered_path.display().to_string(),
                "-o".into(),
                optimized_path.display().to_string(),
            ],
        )?;
        let opt_ir = fs::read_to_string(&optimized_path).map_err(|e| e.to_string())?;
        let shared = nncoss_gpuc::lower_shared(&opt_ir)?;
        fs::write(&final_path, shared).map_err(|e| e.to_string())?;
        run_cmd(
            &llc,
            &[
                "-O3".into(),
                "-disable-lsr".into(),
                "--spirv-ext=+SPV_KHR_integer_dot_product".into(),
                format!("-mtriple={TRIPLE}"),
                "-filetype=obj".into(),
                final_path.display().to_string(),
                "-o".into(),
                raw_spv.display().to_string(),
            ],
        )?;
        let raw_bytes = fs::read(&raw_spv).map_err(|e| e.to_string())?;
        let (chunks, remainder) = raw_bytes.as_chunks::<4>();
        if !remainder.is_empty() {
            return Err(format!(
                "SPIR-V 输出 {} 长度 {} 不是 4 的倍数",
                raw_spv.display(),
                raw_bytes.len()
            ));
        }
        let words: Vec<u32> = chunks.iter().map(|c| u32::from_le_bytes(*c)).collect();
        let fixed: Vec<u8> = nncoss_gpuc::fix_merges(&words)?
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect();
        fs::write(&spirv_path, fixed).map_err(|e| e.to_string())?;

        if let Err(err) = run_cmd(
            &validator,
            &[
                "--target-env".into(),
                "vulkan1.2".into(),
                spirv_path.display().to_string(),
            ],
        ) {
            let _ = fs::remove_file(&spirv_path);
            return Err(err);
        }
        let sz = fs::metadata(&spirv_path).map(|m| m.len()).unwrap_or(0);
        println!("crates/nncoss-gpu/kernels/{kernel}.spv：{sz} 字节，spirv-val 通过");
    }

    if !args.is_empty() {
        println!("只编译了部分内核，未更新清单");
        return Ok(());
    }
    let sources = kernel_sources(&root)?;
    let hashes = compute_hashes(&root, &sources)?;
    let mut files_obj = Map::new();
    for (k, v) in hashes {
        files_obj.insert(k, Value::String(v));
    }
    let manifest = json!({
        "llvm": llvm,
        "kernels": expected_kernels_json(),
        "files": Value::Object(files_obj),
    });
    let manifest_path = output_dir.join("manifest.json");
    let serialized = serde_json::to_string_pretty(&manifest).map_err(|e| e.to_string())?;
    fs::write(&manifest_path, format!("{serialized}\n")).map_err(|e| e.to_string())?;
    Ok(())
}
