//! 模型与设备中心（`/models`）：统一展示本地全部模态（LLM / Vision / ASR / TTS）的
//! `.nncoss` 与 `.gguf` 模型包、硬件运行时状态，并支持安全范围内的按需 SHA-256 校验与一键切换。

use std::collections::HashSet;
use std::path::{Path, PathBuf};

use nncoss_chat::workbench::{self, MODEL_ROOT};
use nncoss_nn::Package;

use crate::markdown::escape_html;
use crate::shell::{self, Section, ShellStatus};

/// 模型中心扫描得到的统一模型条目。
pub struct RegisteredModel {
    pub kind: &'static str,
    pub kind_label: &'static str,
    pub name: String,
    pub path: PathBuf,
    pub format: String,
    pub detail: String,
    pub bytes: u64,
    pub gpu_supported: bool,
}

fn format_bytes(bytes: u64) -> String {
    const GIB: f64 = (1u64 << 30) as f64;
    const MIB: f64 = (1u64 << 20) as f64;
    if bytes >= (1u64 << 30) {
        format!("{:.2} GiB", bytes as f64 / GIB)
    } else if bytes >= (1u64 << 20) {
        format!("{:.1} MiB", bytes as f64 / MIB)
    } else {
        format!("{:.1} KiB", bytes as f64 / 1024.0)
    }
}

/// 扫描 `root` 下全部本地模型（LLM、Vision、TTS、ASR）。
pub fn scan_all_models(root: &Path) -> Vec<RegisteredModel> {
    let mut items = Vec::new();
    let mut seen: HashSet<PathBuf> = HashSet::new();

    // 1. 对话大模型（.nncoss 与 .gguf）
    for info in workbench::scan(root) {
        let params_b = info.parameters() as f64 / 1e9;
        let detail = if params_b >= 0.05 {
            format!("{params_b:.2}B 参数")
        } else {
            format!("{:.1}M 参数", info.parameters() as f64 / 1e6)
        };
        seen.insert(info.path.clone());
        items.push(RegisteredModel {
            kind: "llm",
            kind_label: "对话 LLM",
            name: info.name.clone(),
            path: info.path.clone(),
            format: info.format().to_string(),
            detail,
            bytes: info.bytes,
            gpu_supported: info.runs_on_gpu(),
        });
    }

    // 2. 其他模态原生 .nncoss 包（vision / tts / asr）
    for pkg_path in nncoss_nn::package::find_all(root) {
        if seen.contains(&pkg_path) {
            continue;
        }
        let Ok(pkg) = Package::open(&pkg_path) else {
            continue;
        };
        let bytes = std::fs::metadata(&pkg_path).map(|m| m.len()).unwrap_or(0);
        let name = pkg_path
            .file_stem()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| pkg_path.display().to_string());
        let (kind, kind_label, detail, gpu_supported) = match pkg.kind() {
            "vision" => (
                "vision",
                "视觉质检 Vision",
                "FPN 检测 · RoI 多任务 · Re-ID".to_string(),
                true,
            ),
            "tts" => (
                "tts",
                "语音合成 TTS",
                "24 kHz 多码本声码器".to_string(),
                true,
            ),
            "asr" => ("asr", "语音识别 ASR", "16 kHz 多语种转写".to_string(), true),
            other => ("other", "通用模型包", format!("kind={other}"), false),
        };
        seen.insert(pkg_path.clone());
        items.push(RegisteredModel {
            kind,
            kind_label,
            name,
            path: pkg_path,
            format: "nncoss".to_string(),
            detail,
            bytes,
            gpu_supported,
        });
    }

    // 3. 目录形式回退（未打包为 .nncoss 的本地 HF 目录）
    let dir_fallbacks: [(&str, &str, Option<PathBuf>, &str); 3] = [
        (
            "vision",
            "视觉质检 Vision",
            nncoss_vision::find_model(root),
            "本地目录模型",
        ),
        (
            "tts",
            "语音合成 TTS",
            nncoss_tts::find_model(root),
            "本地目录模型",
        ),
        (
            "asr",
            "语音识别 ASR",
            nncoss_asr::find_model(root),
            "本地目录模型",
        ),
    ];
    for (kind, kind_label, candidate, detail) in dir_fallbacks {
        if let Some(path) = candidate
            && !seen.contains(&path)
        {
            let name = path
                .file_name()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_else(|| path.display().to_string());
            let bytes = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
            items.push(RegisteredModel {
                kind,
                kind_label,
                name,
                path,
                format: "dir".to_string(),
                detail: detail.to_string(),
                bytes,
                gpu_supported: true,
            });
        }
    }

    items
}

/// 严格限定在 `model/` 目录内计算单文件 SHA-256，防止任意路径遍历。
pub fn verify_model_sha256(requested_path: &str) -> Result<(String, String), String> {
    let root = Path::new(MODEL_ROOT);
    let canon_root = std::fs::canonicalize(root)
        .map_err(|e| format!("模型目录 {} 不可访问：{e}", root.display()))?;
    let candidate = Path::new(requested_path);
    let canon_file =
        std::fs::canonicalize(candidate).map_err(|_| "目标模型文件不存在".to_string())?;
    if !canon_file.starts_with(&canon_root) || !canon_file.is_file() {
        return Err("仅允许校验 model/ 目录内的常规模型文件".into());
    }
    let digest = nncoss_core::sha256::sha256_file(&canon_file)
        .map_err(|e| format!("计算 SHA-256 失败：{e}"))?;
    let display = canon_file
        .strip_prefix(&canon_root)
        .map(|rel| format!("{MODEL_ROOT}/{}", rel.display()))
        .unwrap_or_else(|_| requested_path.to_string());
    Ok((display, digest))
}

/// 渲染 `/models` 模型与设备中心页面。
pub fn render_page(
    current_llm_path: &str,
    current_llm_desc: &str,
    verified: Option<&Result<(String, String), String>>,
    shell_status: &ShellStatus,
) -> String {
    let models = scan_all_models(Path::new(MODEL_ROOT));
    let llm_count = models.iter().filter(|m| m.kind == "llm").count();
    let vision_count = models.iter().filter(|m| m.kind == "vision").count();
    let audio_count = models
        .iter()
        .filter(|m| m.kind == "tts" || m.kind == "asr")
        .count();
    let cpu_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);

    let mut html = shell::start(
        "模型中心 · nncoss Studio",
        false,
        Section::Models,
        "stage-scroll",
        shell_status,
    );

    html.push_str(&format!(
        "<header class=\"bar\">\
           <div class=\"bar-heading\">\
             <h1>模型与运行时中心</h1>\
             <span class=\"bar-sub\">当前对话模型：{}</span>\
           </div>\
           <div class=\"bar-actions\">\
             <a class=\"action-link btn-sm\" href=\"/\">返回对话</a>\
             <a class=\"action-link btn-sm\" href=\"/vision\">前往视觉质检</a>\
           </div>\
         </header>\n\
         <main class=\"workspace\">\n",
        escape_html(current_llm_desc),
    ));

    if let Some(res) = verified {
        match res {
            Ok((path, digest)) => {
                html.push_str(&format!(
                    "<div class=\"banner banner-info\">\
                       <div><strong>SHA-256 校验完成</strong> · <code>{}</code><br>\
                       <span class=\"mono\">{digest}</span></div>\
                     </div>\n",
                    escape_html(path),
                ));
            }
            Err(err) => {
                html.push_str(&format!(
                    "<div class=\"banner banner-error\">校验失败：{}</div>\n",
                    escape_html(err),
                ));
            }
        }
    }

    let gpu_val = if shell_status.gpu_available {
        "Vulkan 就绪"
    } else {
        "CPU 模式"
    };
    let gpu_cls = if shell_status.gpu_available {
        "kpi-card kpi-good"
    } else {
        "kpi-card"
    };

    html.push_str(&format!(
        "<section class=\"kpi-grid\">\
           <div class=\"kpi-card kpi-accent\"><div class=\"kpi-label\">已发现本地模型</div><div class=\"kpi-value\">{}</div><div class=\"kpi-sub\">目录：<code>{MODEL_ROOT}/</code></div></div>\
           <div class=\"kpi-card\"><div class=\"kpi-label\">对话大模型 (LLM)</div><div class=\"kpi-value\">{llm_count}</div><div class=\"kpi-sub\">.nncoss / .gguf</div></div>\
           <div class=\"kpi-card\"><div class=\"kpi-label\">视觉 &amp; 语音模型</div><div class=\"kpi-value\">{} / {}</div><div class=\"kpi-sub\">Vision / ASR·TTS</div></div>\
           <div class=\"{gpu_cls}\"><div class=\"kpi-label\">主机计算运行时</div><div class=\"kpi-value kpi-value-sm\">{gpu_val}</div><div class=\"kpi-sub\">CPU {cpu_threads} 逻辑线程 · WASM 同构</div></div>\
         </section>\n",
        models.len(),
        vision_count,
        audio_count,
    ));

    if models.is_empty() {
        html.push_str(
            "<section class=\"card\">\
               <h2 class=\"card-title\">未在 <code>model/</code> 目录下发现模型文件</h2>\
               <p class=\"card-sub\">可参考 <code>docs/models.md</code> 下载或打包对话模型、视觉质检模型与语音模型，放置到 <code>model/</code> 后刷新页面即可自动识别。</p>\
             </section>\n",
        );
    } else {
        html.push_str("<section class=\"model-grid\">\n");
        for m in &models {
            let path_str = m.path.display().to_string();
            let is_current = m.kind == "llm" && path_str == current_llm_path;
            let kind_pill = match m.kind {
                "llm" => "pill pill-accent",
                "vision" => "pill pill-good",
                "tts" | "asr" => "pill pill-info",
                _ => "pill",
            };
            let current_badge = if is_current {
                "<span class=\"pill pill-good\">当前对话使用中</span>"
            } else {
                ""
            };
            let device_tag = if m.gpu_supported {
                "<span class=\"pill\">CPU / GPU</span>"
            } else {
                "<span class=\"pill\">CPU</span>"
            };
            let size_tag = if m.bytes > 0 {
                format!("<span class=\"pill\">{}</span>", format_bytes(m.bytes))
            } else {
                String::new()
            };

            let primary_action = match m.kind {
                "llm" if !is_current => format!(
                    "<form method=\"post\" action=\"/model\">\
                       <input type=\"hidden\" name=\"model\" value=\"{}\">\
                       <button class=\"btn-sm btn-primary\" type=\"submit\">切换为对话模型</button>\
                     </form>",
                    escape_html(&path_str),
                ),
                "llm" => {
                    "<a class=\"action-link btn-sm btn-primary\" href=\"/\">打开对话</a>".into()
                }
                "vision" => {
                    "<a class=\"action-link btn-sm btn-primary\" href=\"/vision\">打开视觉质检</a>"
                        .into()
                }
                "tts" | "asr" => {
                    "<a class=\"action-link btn-sm btn-primary\" href=\"/audio\">打开语音工作台</a>"
                        .into()
                }
                _ => String::new(),
            };

            let verify_btn = if m.path.is_file() {
                format!(
                    "<form method=\"post\" action=\"/models/verify\">\
                       <input type=\"hidden\" name=\"path\" value=\"{}\">\
                       <button class=\"btn-sm btn-ghost\" type=\"submit\">校验 SHA-256</button>\
                     </form>",
                    escape_html(&path_str),
                )
            } else {
                String::new()
            };

            html.push_str(&format!(
                "<article class=\"model-card\">\
                   <div class=\"model-card-head\">\
                     <div>\
                       <div class=\"model-name\">{}</div>\
                       <div class=\"model-path\">{}</div>\
                     </div>\
                     <span class=\"{kind_pill}\">{}</span>\
                   </div>\
                   <div class=\"model-tags\">\
                     {current_badge}\
                     <span class=\"pill mono\">{}</span>\
                     <span class=\"pill\">{}</span>\
                     {size_tag}\
                     {device_tag}\
                   </div>\
                   <div class=\"model-actions\">{primary_action}{verify_btn}</div>\
                 </article>\n",
                escape_html(&m.name),
                escape_html(&path_str),
                m.kind_label,
                escape_html(&m.format),
                escape_html(&m.detail),
            ));
        }
        html.push_str("</section>\n");
    }

    html.push_str("</main>\n");
    html.push_str(shell::END);
    html
}
