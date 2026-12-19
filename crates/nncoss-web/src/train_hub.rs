//! 训练与自治进化工作台（`/train`，零 JS 后台任务管理）。
//!
//! 直接调用当前同目录的 `nncoss` / `nncoss-edit` 可执行文件（不经 shell 拼接，严格校验路径与数值参数），
//! 支持在浏览器内一键启动、停止并实时查看日志：
//! - **LLM SFT / LoRA**：`nncoss train`（支持 CPU / GPU）
//! - **LLM DPO 偏好对齐**：`nncoss train dpo`（支持 CPU / GPU）
//! - **非传统训练自治进化**：`nncoss-edit evolve`（猜测式编辑 + 宕机自动复原 + 适者生存）
//! - **视觉质检训练**：`nncoss vision train`

use std::collections::VecDeque;
use std::io::{BufRead, BufReader};
use std::path::{Component, Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex, MutexGuard};

use crate::markdown::escape_html;
use crate::shell::{self, Section, ShellStatus};

const MAX_LOG_LINES: usize = 160;

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

#[derive(Default)]
struct JobState {
    running: bool,
    mode: String,
    command_preview: String,
    logs: VecDeque<String>,
    status: Option<String>,
    error: Option<String>,
    child: Option<Arc<Mutex<Option<Child>>>>,
}

impl JobState {
    fn push_log(&mut self, line: String) {
        if self.logs.len() >= MAX_LOG_LINES {
            self.logs.pop_front();
        }
        self.logs.push_back(line);
    }
}

/// 全局受控训练/进化任务管理器（单次最多运行一个任务，避免争抢显存与磁盘）。
pub struct TrainStudio {
    state: Arc<Mutex<JobState>>,
}

impl Default for TrainStudio {
    fn default() -> Self {
        Self::new()
    }
}

impl TrainStudio {
    pub fn new() -> Self {
        Self {
            state: Arc::new(Mutex::new(JobState::default())),
        }
    }

    pub fn is_running(&self) -> bool {
        lock(&self.state).running
    }

    fn safe_rel_path(raw: &str, label: &str) -> Result<String, String> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err(format!("请填写{label}。"));
        }
        if trimmed.len() > 260 || trimmed.contains('\0') {
            return Err(format!("{label}路径无效。"));
        }
        let p = Path::new(trimmed);
        if p.is_absolute() || p.components().any(|c| matches!(c, Component::ParentDir)) {
            return Err(format!(
                "{label}只允许工作区内的相对路径（不能包含 `..` 或绝对路径）。"
            ));
        }
        Ok(trimmed.to_string())
    }

    fn sibling_exe(name: &str) -> PathBuf {
        if let Ok(cur) = std::env::current_exe()
            && let Some(dir) = cur.parent()
        {
            let candidate = dir.join(if cfg!(windows) {
                format!("{name}.exe")
            } else {
                name.to_string()
            });
            if candidate.is_file() {
                return candidate;
            }
        }
        PathBuf::from(name)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn start(
        &self,
        mode: &str,
        model: &str,
        data: &str,
        out: &str,
        device: &str,
        method: &str,
        proposer: &str,
        steps_str: &str,
        extra: &str,
    ) {
        let build = || -> Result<(PathBuf, Vec<String>), String> {
            let steps: usize = steps_str.trim().parse().unwrap_or(20).clamp(1, 100_000);
            let dev = match device.trim() {
                "gpu" => "gpu",
                "hybrid" => "hybrid",
                _ => "cpu",
            };
            let meth = if method.trim() == "full" {
                "full"
            } else {
                "lora"
            };
            let out_p = Self::safe_rel_path(out, "输出路径")?;
            let data_p = Self::safe_rel_path(data, "数据/探针路径")?;
            match mode.trim() {
                "llm-sft" => {
                    let model_p = Self::safe_rel_path(model, "基础模型")?;
                    Ok((
                        Self::sibling_exe("nncoss"),
                        vec![
                            "train".into(),
                            "--model".into(),
                            model_p,
                            "--data".into(),
                            data_p,
                            "--method".into(),
                            meth.into(),
                            "--device".into(),
                            dev.into(),
                            "--steps".into(),
                            steps.to_string(),
                            "--out".into(),
                            out_p,
                        ],
                    ))
                }
                "llm-dpo" => {
                    let model_p = Self::safe_rel_path(model, "基础模型")?;
                    let beta: f64 = extra.trim().parse::<f64>().unwrap_or(0.1).clamp(0.01, 5.0);
                    Ok((
                        Self::sibling_exe("nncoss"),
                        vec![
                            "train".into(),
                            "dpo".into(),
                            "--model".into(),
                            model_p,
                            "--data".into(),
                            data_p,
                            "--method".into(),
                            meth.into(),
                            "--device".into(),
                            dev.into(),
                            "--beta".into(),
                            format!("{beta:.3}"),
                            "--steps".into(),
                            steps.to_string(),
                            "--out".into(),
                            out_p,
                        ],
                    ))
                }
                "evolve" => {
                    let model_p = Self::safe_rel_path(model, "基础模型")?;
                    let prop_arg = match proposer.trim() {
                        "" | "mutate" => "mutate".to_string(),
                        "self" => "self".to_string(),
                        other => {
                            let ext = other.strip_prefix("external:").unwrap_or(other);
                            let safe = Self::safe_rel_path(ext, "外部裁判模型")?;
                            format!("external:{safe}")
                        }
                    };
                    let mut args = vec![
                        "evolve".into(),
                        "--model".into(),
                        model_p,
                        "--probes".into(),
                        data_p,
                        "--proposer".into(),
                        prop_arg,
                        "--workdir".into(),
                        "tmp/evolve-web".into(),
                        "--generations".into(),
                        steps.to_string(),
                        "--out".into(),
                        out_p,
                    ];
                    let goal = extra.trim();
                    if !goal.is_empty() && goal.len() <= 240 {
                        args.push("--goal".into());
                        args.push(goal.to_string());
                    }
                    Ok((Self::sibling_exe("nncoss"), args))
                }
                "vision" => {
                    let mut args = vec![
                        "vision".into(),
                        "train".into(),
                        "--dataset".into(),
                        data_p,
                        "--steps".into(),
                        steps.to_string(),
                        "--out".into(),
                        out_p,
                    ];
                    if matches!(dev, "gpu" | "hybrid") {
                        args.push("--gpu".into());
                    }
                    if !model.trim().is_empty() {
                        let resume_p = Self::safe_rel_path(model, "续训基础模型")?;
                        args.push("--resume".into());
                        args.push(resume_p);
                    }
                    Ok((Self::sibling_exe("nncoss"), args))
                }
                "vision-jepa" => {
                    let resume_p = Self::safe_rel_path(model, "基础视觉模型")?;
                    let mut args = vec![
                        "vision".into(),
                        "self-train".into(),
                        "--resume".into(),
                        resume_p,
                        "--unlabeled-dir".into(),
                        data_p,
                        "--jepa-steps".into(),
                        steps.to_string(),
                        "--out".into(),
                        out_p,
                    ];
                    if matches!(dev, "gpu" | "hybrid") {
                        args.push("--gpu".into());
                    }
                    let seq = extra.trim();
                    if !seq.is_empty() {
                        let seq_p = Self::safe_rel_path(seq, "视频帧序列目录")?;
                        args.push("--seq-dir".into());
                        args.push(seq_p);
                    }
                    Ok((Self::sibling_exe("nncoss"), args))
                }
                other => Err(format!("不支持的训练模式：{other}")),
            }
        };

        let (exe, args) = match build() {
            Ok(pair) => pair,
            Err(err) => {
                lock(&self.state).error = Some(err);
                return;
            }
        };
        let preview = format!("{} {}", exe.display(), args.join(" "));
        {
            let mut st = lock(&self.state);
            if st.running {
                st.error = Some("已有训练/进化任务正在运行，请先等待完成或点击停止。".into());
                return;
            }
            st.running = true;
            st.mode = mode.to_string();
            st.command_preview = preview.clone();
            st.logs.clear();
            st.status = Some("正在启动任务…".into());
            st.error = None;
            st.push_log(format!("$ {preview}"));
        }

        let spawned = Command::new(&exe)
            .args(&args)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn();
        let mut child = match spawned {
            Ok(c) => c,
            Err(err) => {
                let mut st = lock(&self.state);
                st.running = false;
                st.error = Some(format!("启动 {} 失败：{err}", exe.display()));
                return;
            }
        };
        let stdout = child.stdout.take();
        let stderr = child.stderr.take();
        let child_slot = Arc::new(Mutex::new(Some(child)));
        lock(&self.state).child = Some(Arc::clone(&child_slot));

        let pump = |reader: Box<dyn std::io::Read + Send>, state: Arc<Mutex<JobState>>| {
            let _ = std::thread::Builder::new()
                .name("nncoss-train-log".into())
                .spawn(move || {
                    for line in BufReader::new(reader).lines().map_while(Result::ok) {
                        lock(&state).push_log(line);
                    }
                });
        };
        if let Some(out) = stdout {
            pump(Box::new(out), Arc::clone(&self.state));
        }
        if let Some(err) = stderr {
            pump(Box::new(err), Arc::clone(&self.state));
        }
        let state = Arc::clone(&self.state);
        let _ = std::thread::Builder::new()
            .name("nncoss-train-wait".into())
            .spawn(move || {
                loop {
                    std::thread::sleep(std::time::Duration::from_millis(200));
                    let finished = {
                        let mut guard = lock(&child_slot);
                        match guard.as_mut() {
                            Some(c) => match c.try_wait() {
                                Ok(Some(status)) => {
                                    *guard = None;
                                    Some(Ok(status))
                                }
                                Ok(None) => None,
                                Err(e) => {
                                    *guard = None;
                                    Some(Err(e.to_string()))
                                }
                            },
                            None => Some(Err("任务已被手动停止".into())),
                        }
                    };
                    if let Some(outcome) = finished {
                        let mut st = lock(&state);
                        st.running = false;
                        st.child = None;
                        match outcome {
                            Ok(code) if code.success() => {
                                st.status = Some("任务已完成（退出码 0）。".into());
                            }
                            Ok(code) => {
                                st.error = Some(format!("任务结束，退出码：{code}"));
                            }
                            Err(msg) => {
                                st.status = Some(msg);
                            }
                        }
                        break;
                    }
                }
            });
    }

    pub fn stop(&self) {
        let slot = lock(&self.state).child.clone();
        if let Some(slot) = slot
            && let Some(mut child) = lock(&slot).take()
        {
            let _ = child.kill();
            let _ = child.wait();
        }
        let mut st = lock(&self.state);
        st.running = false;
        st.child = None;
        st.status = Some("已发送停止信号。".into());
    }

    pub fn render_page(&self, shell_status: &ShellStatus) -> String {
        let (running, mode, preview, logs, status, error) = {
            let st = lock(&self.state);
            (
                st.running,
                st.mode.clone(),
                st.command_preview.clone(),
                st.logs.iter().cloned().collect::<Vec<_>>().join("\n"),
                st.status.clone(),
                st.error.clone(),
            )
        };
        let mut html = shell::start(
            "训练与进化 · nncoss Studio",
            false,
            Section::Train,
            "stage-scroll",
            shell_status,
        );
        if running {
            html = html.replacen(
                "<meta charset=\"utf-8\">\n",
                "<meta charset=\"utf-8\">\n<meta http-equiv=\"refresh\" content=\"2\">\n",
                1,
            );
        }
        let pill = if running {
            format!(
                "<span class=\"pill pill-live\">运行中 · {}</span>",
                escape_html(&mode)
            )
        } else {
            "<span class=\"pill\">空闲</span>".into()
        };
        html.push_str(&format!(
            "<header class=\"bar\">\
               <div class=\"bar-heading\"><h1>训练与自治进化</h1>{pill}</div>\
               <div class=\"bar-actions\">\
                 <a class=\"action-link btn-sm btn-ghost\" href=\"/models\">查看本地模型</a>\
               </div>\
             </header>\n<main class=\"workspace\">\n"
        ));
        if let Some(err) = error {
            html.push_str(&format!(
                "<div class=\"banner banner-error\">{}</div>\n",
                escape_html(&err)
            ));
        } else if let Some(msg) = status {
            html.push_str(&format!(
                "<div class=\"banner\">{}</div>\n",
                escape_html(&msg)
            ));
        }
        let stop_btn = if running {
            "<form method=\"post\" action=\"/train/stop\" style=\"display:inline\"><button class=\"btn btn-danger\" type=\"submit\">停止任务</button></form>"
        } else {
            ""
        };
        let ledger_html = render_ledger_summary(Path::new("tmp/evolve-web/ledger.jsonl"));
        html.push_str(&format!(
            "<div class=\"grid-2\">\
               <section class=\"card\">\
                 <h2>启动任务</h2>\
                 <p class=\"muted\">支持传统 SFT/LoRA、DPO 偏好对齐（含 GPU 矩阵乘）、视觉质检训练，以及非传统训练的猜测式自治自我进化（带宕机自动复原与适者生存）。</p>\
                 <form method=\"post\" action=\"/train/start\" class=\"stack\">\
                   <label>模式<select name=\"mode\">\
                     <option value=\"evolve\">自治自我进化（nncoss evolve · 无反向传播）</option>\
                     <option value=\"llm-sft\">LLM 微调 / SFT（nncoss train）</option>\
                     <option value=\"llm-dpo\">LLM 偏好对齐 / DPO（nncoss train dpo）</option>\
                     <option value=\"vision\">视觉质检模型训练（nncoss vision train）</option>\
                     <option value=\"vision-jepa\">视觉 JEPA 融合与无标签自训练（nncoss vision self-train）</option>\
                   </select></label>\
                   <label>基础模型 / 视觉续训模型（相对路径；视觉从头训练可留空）<input type=\"text\" name=\"model\" placeholder=\"model/Qwen3-0.6B/qwen3-0.6b-q4.nncoss\"></label>\
                   <label>数据 / 探针 / 视觉数据集路径（相对路径）<input type=\"text\" name=\"data\" placeholder=\"tmp/probes.jsonl\" required></label>\
                   <label>输出模型包（相对路径）<input type=\"text\" name=\"out\" value=\"tmp/evolved.nncoss\" required></label>\
                   <div class=\"grid-2\">\
                     <label>设备<select name=\"device\"><option value=\"cpu\">CPU</option><option value=\"gpu\">GPU</option><option value=\"hybrid\">Hybrid</option></select></label>\
                     <label>训练方式<select name=\"method\"><option value=\"lora\">LoRA</option><option value=\"full\">全参数</option></select></label>\
                   </div>\
                   <div class=\"grid-2\">\
                     <label>进化提案器（mutate / self / external:路径）<input type=\"text\" name=\"proposer\" value=\"mutate\" placeholder=\"mutate 或 self 或 external:model/ref.nncoss\"></label>\
                     <label>步数 / 世代数<input type=\"number\" name=\"steps\" value=\"20\" min=\"1\" max=\"100000\"></label>\
                   </div>\
                   <label>进化目标 / DPO β<input type=\"text\" name=\"extra\" placeholder=\"提升准确率并减少重复 / 0.1\"></label>\
                   <div><button class=\"btn btn-primary\" type=\"submit\">开始运行</button> {stop_btn}</div>\
                 </form>\
               </section>\
               <section class=\"card\">\
                 <h2>实时日志</h2>\
                 <p class=\"muted\">{}</p>\
                 <pre class=\"code-block\" style=\"max-height:420px;overflow:auto;white-space:pre-wrap\">{}</pre>\
               </section>\
             </div>\n{ledger_html}</main>\n{}",
            escape_html(if preview.is_empty() { "尚未启动任务。" } else { &preview }),
            escape_html(if logs.is_empty() { "等待输出…" } else { &logs }),
            shell::END
        ));
        html
    }
}

fn render_ledger_summary(path: &Path) -> String {
    let Ok(text) = std::fs::read_to_string(path) else {
        return String::new();
    };
    let records: Vec<serde_json::Value> = text
        .lines()
        .filter_map(|l| serde_json::from_str::<serde_json::Value>(l.trim()).ok())
        .collect();
    if records.is_empty() {
        return String::new();
    }
    let (mut promoted, mut rejected, mut rolled_back) = (0usize, 0, 0);
    for r in &records {
        match r["verdict"].as_str() {
            Some("promoted") => promoted += 1,
            Some("rejected") => rejected += 1,
            Some("rolled_back") => rolled_back += 1,
            _ => {}
        }
    }
    let last = records.last().expect("non-empty");
    let gens = last["generation"].as_u64().unwrap_or(records.len() as u64);
    let score = last["champion_score"]
        .as_f64()
        .map_or_else(|| "-".into(), |s| format!("{s:.5}"));
    let layers = last["layers"]
        .as_u64()
        .map_or_else(|| "-".into(), |l| l.to_string());
    let mut rows = String::new();
    for r in records.iter().rev().take(12) {
        let g = r["generation"].as_u64().unwrap_or(0);
        let verdict = escape_html(r["verdict"].as_str().unwrap_or("-"));
        let sc = r["score"]
            .as_f64()
            .map_or_else(|| "-".into(), |s| format!("{s:.5}"));
        let cs = r["champion_score"]
            .as_f64()
            .map_or_else(|| "-".into(), |s| format!("{s:.5}"));
        let hyp = escape_html(r["hypothesis"].as_str().unwrap_or(""));
        let note = escape_html(r["note"].as_str().unwrap_or(""));
        rows.push_str(&format!(
            "<tr><td>{g}</td><td>{verdict}</td><td>{sc}</td><td>{cs}</td><td>{hyp}</td><td>{note}</td></tr>"
        ));
    }
    format!(
        "<section class=\"card\" style=\"margin-top:16px\">\
           <h2>自治进化账本（tmp/evolve-web/ledger.jsonl）</h2>\
           <p class=\"muted\">总世代：<strong>{gens}</strong> · 晋升：<strong>{promoted}</strong> · 淘汰：<strong>{rejected}</strong> · 宕机回滚：<strong>{rolled_back}</strong> · 最优分：<strong>{score}</strong> · 层数：<strong>{layers}</strong></p>\
           <div style=\"overflow:auto\"><table class=\"table\"><thead><tr><th>世代</th><th>判决</th><th>候选分</th><th>最优分</th><th>假设</th><th>说明</th></tr></thead><tbody>{rows}</tbody></table></div>\
         </section>\n"
    )
}

impl Drop for TrainStudio {
    fn drop(&mut self) {
        self.stop();
    }
}
