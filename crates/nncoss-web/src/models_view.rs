//! 模型与设备中心（`/models`）：统一展示本地全部模态（LLM / Vision / ASR / TTS）的
//! `.nncoss` 与 `.gguf` 模型包、当前运行设备兼容状态，并提供防阻塞的按需 SHA-256 校验。

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard};
use std::thread;

use nncoss_chat::Device;
use nncoss_chat::workbench::{self, MODEL_ROOT};
use nncoss_nn::Package;

use crate::markdown::escape_html;
use crate::page;
use crate::shell::{self, Section, ShellStatus};

/// 超过 1 GiB 的模型包走后台线程计算 SHA-256，避免阻塞 HTTP 请求线程导致浏览器卡死。
const SYNC_HASH_LIMIT_BYTES: u64 = 1u64 << 30;

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// 单个文件的 SHA-256 校验状态。
#[derive(Clone, Debug)]
pub enum VerifyEntry {
    Running { size_label: String },
    Done(String),
    Failed(String),
}

/// 进程级 SHA-256 校验缓存与后台任务调度器。
#[derive(Default)]
pub struct ModelVerifier {
    entries: Mutex<HashMap<String, VerifyEntry>>,
    last_target: Mutex<Option<String>>,
}

impl ModelVerifier {
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    /// 触发安全范围内的 SHA-256 校验（严格限制在 `model/` 内，大文件自动转后台线程）。
    pub fn request(self: &Arc<Self>, requested_path: &str) -> Result<String, String> {
        let (display, canon_file, bytes) = resolve_safe_model_file(requested_path)?;
        {
            let mut last = lock(&self.last_target);
            *last = Some(display.clone());
        }
        {
            let mut map = lock(&self.entries);
            if matches!(
                map.get(&display),
                Some(VerifyEntry::Done(_) | VerifyEntry::Running { .. })
            ) {
                return Ok(display);
            }
            if bytes > SYNC_HASH_LIMIT_BYTES {
                // 在同一临界区内占位 Running，避免并发请求对同一个大文件重复拉起哈希线程。
                map.insert(
                    display.clone(),
                    VerifyEntry::Running {
                        size_label: format_bytes(bytes),
                    },
                );
            }
        }
        if bytes <= SYNC_HASH_LIMIT_BYTES {
            let outcome = match nncoss_core::sha256::sha256_file(&canon_file) {
                Ok(digest) => VerifyEntry::Done(digest),
                Err(err) => VerifyEntry::Failed(format!("读取失败：{err}")),
            };
            lock(&self.entries).insert(display.clone(), outcome);
            return Ok(display);
        }

        let verifier = Arc::clone(self);
        let key = display.clone();
        if let Err(e) = thread::Builder::new()
            .name("nncoss-sha256".into())
            .spawn(move || {
                let outcome = match nncoss_core::sha256::sha256_file(&canon_file) {
                    Ok(digest) => VerifyEntry::Done(digest),
                    Err(err) => VerifyEntry::Failed(format!("计算失败：{err}")),
                };
                lock(&verifier.entries).insert(key, outcome);
            })
        {
            lock(&self.entries).remove(&display);
            return Err(format!("启动后台校验线程失败：{e}"));
        }
        Ok(display)
    }

    pub fn last_banner(&self) -> Option<(String, VerifyEntry)> {
        let key = lock(&self.last_target).clone()?;
        let entry = lock(&self.entries).get(&key)?.clone();
        Some((key, entry))
    }

    pub fn status_of(&self, display_path: &str) -> Option<VerifyEntry> {
        lock(&self.entries).get(display_path).cloned()
    }
}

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
    /// 同目录已有原生 `.nncoss` 时，对应的 `.gguf` 标为次要源权重，避免主次混淆。
    pub secondary_source: bool,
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

/// 扫描 `root` 下全部本地模型（LLM、Vision、TTS、ASR），供 `/models` 与侧边栏共用同一口径。
pub fn scan_all_models(root: &Path) -> Vec<RegisteredModel> {
    let mut items = Vec::new();
    let mut seen: HashSet<PathBuf> = HashSet::new();

    // 1. 对话大模型（.nncoss 与 .gguf）
    let llm_list = workbench::scan(root);
    let nncoss_stems: HashSet<(Option<PathBuf>, String)> = llm_list
        .iter()
        .filter(|m| m.format() != "gguf")
        .filter_map(|m| {
            let stem = m.path.file_stem()?.to_string_lossy().into_owned();
            Some((m.path.parent().map(Path::to_path_buf), stem))
        })
        .collect();

    for info in llm_list {
        let params_b = info.parameters() as f64 / 1e9;
        let detail = if params_b >= 0.05 {
            format!("总权重 {params_b:.1}B")
        } else {
            format!("总权重 {:.1}M", info.parameters() as f64 / 1e6)
        };
        let is_secondary_gguf = info.format() == "gguf"
            && info.path.file_stem().is_some_and(|stem| {
                nncoss_stems.contains(&(
                    info.path.parent().map(Path::to_path_buf),
                    stem.to_string_lossy().into_owned(),
                ))
            });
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
            secondary_source: is_secondary_gguf,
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
            secondary_source: false,
        });
    }

    // 3. 目录形式回退（未打包为 .nncoss 的本地目录）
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
                secondary_source: false,
            });
        }
    }

    items
}

fn resolve_safe_model_file(requested_path: &str) -> Result<(String, PathBuf, u64), String> {
    const DENIED: &str = "仅允许校验 model/ 目录内已存在的常规模型文件";
    let root = Path::new(MODEL_ROOT);
    let canon_root = std::fs::canonicalize(root).map_err(|_| DENIED.to_string())?;
    let candidate = Path::new(requested_path);
    let canon_file = std::fs::canonicalize(candidate).map_err(|_| DENIED.to_string())?;
    if !canon_file.starts_with(&canon_root) || !canon_file.is_file() {
        return Err(DENIED.into());
    }
    let bytes = std::fs::metadata(&canon_file).map(|m| m.len()).unwrap_or(0);
    let display = canon_file
        .strip_prefix(&canon_root)
        .map(|rel| format!("{MODEL_ROOT}/{}", rel.display()))
        .unwrap_or_else(|_| requested_path.to_string());
    Ok((display, canon_file, bytes))
}

/// `/models` 模型中心页面渲染上下文。
pub struct ModelsPageCtx<'a> {
    pub current_llm_path: &'a str,
    pub current_llm_desc: &'a str,
    pub active_device: Device,
    pub gpu_name: Option<&'a str>,
    pub verifier: &'a ModelVerifier,
    pub notice: Option<&'a str>,
    pub verify_error: Option<&'a str>,
    pub shell_status: &'a ShellStatus,
    pub models: Option<&'a [RegisteredModel]>,
}

/// 渲染 `/models` 模型与运行时中心页面（按模态分组，全部模型网页内 1 键切换，支持设备即时切换）。
pub fn render_page(ctx: &ModelsPageCtx<'_>) -> String {
    let ModelsPageCtx {
        current_llm_path,
        current_llm_desc,
        active_device,
        gpu_name,
        verifier,
        notice,
        verify_error,
        shell_status,
        models,
    } = *ctx;
    let scanned;
    let models: &[RegisteredModel] = match models {
        Some(cached) => cached,
        None => {
            scanned = scan_all_models(Path::new(MODEL_ROOT));
            &scanned
        }
    };
    let mut synced_status = shell_status.clone();
    synced_status.model_count = models.len();

    let llms: Vec<&RegisteredModel> = models.iter().filter(|m| m.kind == "llm").collect();
    let visions: Vec<&RegisteredModel> = models.iter().filter(|m| m.kind == "vision").collect();
    let audios: Vec<&RegisteredModel> = models
        .iter()
        .filter(|m| m.kind == "tts" || m.kind == "asr")
        .collect();
    let total_bytes: u64 = models.iter().map(|m| m.bytes).sum();
    let cpu_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);

    let mut html = shell::start(
        "模型中心 · nncoss Studio",
        false,
        Section::Models,
        "stage-scroll",
        &synced_status,
    );

    let device_bar = page::device_switcher(active_device, synced_status.gpu_available, "/models");

    html.push_str(&format!(
        "<header class=\"bar\">\
           <div class=\"bar-heading\">\
             <h1>模型中心</h1>\
             <span class=\"bar-sub\">当前对话：{}</span>\
           </div>\
           <div class=\"bar-actions\">\
             {device_bar}\
             <a class=\"action-link btn-sm\" href=\"/\">返回对话</a>\
           </div>\
         </header>\n\
         <main class=\"workspace\">\n",
        escape_html(current_llm_desc),
    ));

    if let Some(msg) = notice {
        html.push_str(&format!(
            "<div class=\"banner banner-info\">{}</div>\n",
            escape_html(msg)
        ));
    }

    if let Some(err) = verify_error {
        html.push_str(&format!(
            "<div class=\"banner banner-error\">校验失败：{}</div>\n",
            escape_html(err)
        ));
    } else if let Some((path, entry)) = verifier.last_banner() {
        match entry {
            VerifyEntry::Running { size_label } => {
                html.push_str(&format!(
                    "<div class=\"banner banner-info\">\
                       正在后台计算 <code>{}</code>（{size_label}）的 SHA-256，不阻塞页面操作。\
                       <a class=\"action-link btn-sm\" href=\"/models\">刷新查看进度</a>\
                     </div>\n",
                    escape_html(&path),
                ));
            }
            VerifyEntry::Done(digest) => {
                html.push_str(&format!(
                    "<div class=\"banner banner-info\">\
                       <strong>SHA-256 已计算（请与发布摘要核对）</strong> · <code>{}</code><br>\
                       <span class=\"mono\">{digest}</span>\
                     </div>\n",
                    escape_html(&path),
                ));
            }
            VerifyEntry::Failed(err) => {
                html.push_str(&format!(
                    "<div class=\"banner banner-error\"><code>{}</code> 校验失败：{}</div>\n",
                    escape_html(&path),
                    escape_html(&err),
                ));
            }
        }
    }

    let gpu_val = match gpu_name {
        Some(name) if !name.is_empty() => escape_html(name),
        _ if synced_status.gpu_available => "Vulkan GPU 就绪".into(),
        _ => "仅 CPU".into(),
    };
    let gpu_cls = if synced_status.gpu_available {
        "kpi-card kpi-good"
    } else {
        "kpi-card"
    };
    let disk_sub = if total_bytes > 0 {
        format!(
            "共占用 {} · <code>{MODEL_ROOT}/</code>",
            format_bytes(total_bytes)
        )
    } else {
        format!("目录：<code>{MODEL_ROOT}/</code>")
    };

    html.push_str(&format!(
        "<section class=\"kpi-grid\">\
           <div class=\"kpi-card kpi-accent\"><div class=\"kpi-label\">本地模型总数</div><div class=\"kpi-value\">{}</div><div class=\"kpi-sub\">{disk_sub}</div></div>\
           <div class=\"kpi-card\"><div class=\"kpi-label\">对话大模型 (LLM)</div><div class=\"kpi-value\">{}</div><div class=\"kpi-sub\">.nncoss / .gguf</div></div>\
           <div class=\"kpi-card\"><div class=\"kpi-label\">视觉 &amp; 语音</div><div class=\"kpi-value\">{} / {}</div><div class=\"kpi-sub\">Vision / ASR·TTS</div></div>\
           <div class=\"{gpu_cls}\"><div class=\"kpi-label\">本机 GPU / 运行时</div><div class=\"kpi-value kpi-value-sm\">{gpu_val}</div><div class=\"kpi-sub\">CPU {cpu_threads} 线程 · WASM 同构</div></div>\
         </section>\n",
        models.len(),
        llms.len(),
        visions.len(),
        audios.len(),
    ));

    if models.is_empty() {
        html.push_str(
            "<section class=\"card\">\
               <h2 class=\"card-title\">未在 <code>model/</code> 目录下发现模型文件</h2>\
               <p class=\"card-sub\">可参考 <code>docs/models.md</code> 下载或打包对话模型、视觉质检模型与语音模型，放入 <code>model/</code> 后刷新即可自动识别。</p>\
             </section>\n",
        );
    } else {
        let render_group = |out: &mut String,
                            title: &str,
                            subtitle: &str,
                            group: &[&RegisteredModel]| {
            if group.is_empty() {
                return;
            }
            out.push_str(&format!(
                "<section class=\"section-group\">\
                   <div class=\"section-head\"><h2 class=\"section-title\">{title}（{}）</h2><span class=\"muted\">{subtitle}</span></div>\
                   <div class=\"model-grid\">\n",
                group.len(),
            ));
            for m in group {
                out.push_str(&render_model_card(
                    m,
                    current_llm_path,
                    active_device,
                    verifier,
                ));
            }
            out.push_str("</div></section>\n");
        };
        render_group(
            &mut html,
            "对话大模型（LLM）",
            "原生 .nncoss 优先展示，同目录源 .gguf 弱化标出",
            &llms,
        );
        render_group(
            &mut html,
            "视觉质检模型（Vision）",
            "实时检测、追踪锁定、不可逆坏果锁存与跨图 Re-ID",
            &visions,
        );
        render_group(
            &mut html,
            "语音模型（ASR & TTS）",
            "本地语音转写与 24 kHz 多说话人合成",
            &audios,
        );
    }

    html.push_str("</main>\n");
    html.push_str(shell::END);
    html
}

fn render_model_card(
    m: &RegisteredModel,
    current_llm_path: &str,
    active_device: Device,
    verifier: &ModelVerifier,
) -> String {
    let path_str = m.path.display().to_string();
    let is_current = m.kind == "llm"
        && nncoss_chat::workbench::same_model_path(&m.path, Path::new(current_llm_path));
    let card_cls = if m.secondary_source {
        "model-card is-secondary"
    } else {
        "model-card"
    };
    let kind_pill = match m.kind {
        "llm" => "pill pill-accent",
        "vision" => "pill pill-good",
        "tts" | "asr" => "pill pill-info",
        _ => "pill",
    };
    let current_badge = if is_current {
        "<span class=\"pill pill-good\">✓ 当前对话中</span>"
    } else if m.secondary_source {
        "<span class=\"pill\">源权重（推荐用 .nncoss）</span>"
    } else {
        ""
    };
    let device_tag = if m.gpu_supported {
        "<span class=\"pill\">CPU / GPU</span>"
    } else {
        "<span class=\"pill pill-warn\">自动协同 / CPU</span>"
    };
    let size_tag = if m.bytes > 0 {
        format!("<span class=\"pill\">{}</span>", format_bytes(m.bytes))
    } else {
        String::new()
    };

    let auto_hybrid = m.kind == "llm" && active_device == Device::Gpu && !m.gpu_supported;
    let primary_action = match m.kind {
        "llm" if is_current => {
            "<a class=\"action-link btn-sm btn-primary\" href=\"/\">继续对话</a>".into()
        }
        "llm" => {
            let label = if auto_hybrid {
                "切换使用（自动协同）"
            } else {
                "立即切换使用"
            };
            format!(
                "<form method=\"post\" action=\"/model\">\
                   <input type=\"hidden\" name=\"model\" value=\"{}\">\
                   <button class=\"btn-sm btn-primary\" type=\"submit\">{label}</button>\
                 </form>",
                escape_html(&path_str),
            )
        }
        "vision" => {
            "<a class=\"action-link btn-sm btn-primary\" href=\"/vision\">打开视觉质检</a>".into()
        }
        "tts" | "asr" => {
            "<a class=\"action-link btn-sm btn-primary\" href=\"/audio\">打开语音工作台</a>".into()
        }
        _ => String::new(),
    };

    let verify_btn = if m.path.is_file() {
        let label = match verifier.status_of(&path_str) {
            Some(VerifyEntry::Running { .. }) => "后台校验中…",
            Some(VerifyEntry::Done(_)) => "已校验 SHA-256",
            _ if m.bytes > SYNC_HASH_LIMIT_BYTES => "后台校验 SHA-256",
            _ => "校验 SHA-256",
        };
        format!(
            "<form method=\"post\" action=\"/models/verify\">\
               <input type=\"hidden\" name=\"path\" value=\"{}\">\
               <button class=\"btn-sm btn-ghost\" type=\"submit\">{label}</button>\
             </form>",
            escape_html(&path_str),
        )
    } else {
        String::new()
    };

    format!(
        "<article class=\"{card_cls}\">\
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
    )
}
