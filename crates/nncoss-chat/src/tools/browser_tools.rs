//! 受控 AI 浏览器交互工具（`browser`）：支持打开、跳转、点击、输入、滚动、快照与截图。
//!
//! 仅在启用 `browser` feature 并显式加入 [`crate::tools::Toolbox`] 后生效；
//! 底层复用 [`crate::browser::BrowserSession`]（CDP `Fetch` SSRF 拦截 + 验证码自动停止）。

use std::sync::{Arc, Mutex};
use std::time::Duration;

use serde_json::json;

use crate::browser::BrowserSession;
use crate::tools::{Context, Spec, Tool, ToolCall};

const TIMEOUT: Duration = Duration::from_secs(20);

/// 跨回合复用单个受控浏览器标签页的交互工具。
pub struct BrowserControl {
    session: Arc<Mutex<Option<BrowserSession>>>,
    allow_js: bool,
}

impl BrowserControl {
    pub fn new(allow_js: bool) -> Self {
        Self {
            session: Arc::new(Mutex::new(None)),
            allow_js,
        }
    }
}

impl Tool for BrowserControl {
    fn spec(&self) -> Spec {
        Spec {
            name: "browser".into(),
            description: "Interactively control a sandboxed local browser tab (open public URL, \
                          click CSS selector, type into input, scroll, take text+elements snapshot, \
                          capture PNG screenshot, or close). Refuses private/local IPs and stops \
                          on CAPTCHA."
                .into(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["open", "click", "type", "scroll", "snapshot", "screenshot", "close"],
                        "description": "Browser operation to perform."
                    },
                    "url": { "type": "string", "description": "Public http/https URL (for open)." },
                    "selector": { "type": "string", "description": "CSS selector (for click/type)." },
                    "text": { "type": "string", "description": "Text to insert (for type)." },
                    "submit": { "type": "boolean", "description": "Press Enter after typing (default false)." },
                    "delta_y": { "type": "number", "description": "Vertical scroll pixels, positive=down (default 600)." },
                    "filename": { "type": "string", "description": "Output PNG name inside tmp/nncoss-browser/." }
                },
                "required": ["action"]
            }),
        }
    }

    fn call(&self, call: &ToolCall, _context: &mut Context<'_>) -> Result<String, String> {
        let action = call.required("action")?;
        let mut guard = self.session.lock().unwrap_or_else(|e| e.into_inner());
        match action {
            "open" => {
                let url = call.required("url")?;
                match guard.as_mut() {
                    Some(sess) => {
                        let final_url = sess.navigate(url, TIMEOUT)?;
                        Ok(format!("已跳转到：{final_url}"))
                    }
                    None => {
                        let sess = BrowserSession::open(url, self.allow_js, TIMEOUT)?;
                        *guard = Some(sess);
                        Ok(format!(
                            "已打开受控浏览器页面：{url}（JS={}）",
                            if self.allow_js { "开" } else { "关" }
                        ))
                    }
                }
            }
            "click" => {
                let sess = guard
                    .as_mut()
                    .ok_or("浏览器未打开，请先调用 action=\"open\"")?;
                let sel = call.required("selector")?;
                let (x, y) = sess.click_selector(sel, TIMEOUT)?;
                Ok(format!("已点击 {sel}（坐标 {x:.0}, {y:.0}）"))
            }
            "type" => {
                let sess = guard
                    .as_mut()
                    .ok_or("浏览器未打开，请先调用 action=\"open\"")?;
                let sel = call.required("selector")?;
                let text = call.required("text")?;
                let submit = call
                    .arguments
                    .get("submit")
                    .and_then(serde_json::Value::as_bool)
                    .unwrap_or(false);
                sess.type_selector(sel, text, submit, TIMEOUT)?;
                Ok(format!(
                    "已在 {sel} 输入 {} 字符{}",
                    text.chars().count(),
                    if submit { "并按回车" } else { "" }
                ))
            }
            "scroll" => {
                let sess = guard
                    .as_mut()
                    .ok_or("浏览器未打开，请先调用 action=\"open\"")?;
                let dy = call
                    .arguments
                    .get("delta_y")
                    .and_then(serde_json::Value::as_f64)
                    .unwrap_or(600.0)
                    .clamp(-5000.0, 5000.0);
                sess.scroll(0.0, dy, TIMEOUT)?;
                Ok(format!("已滚动页面 delta_y={dy:.0}"))
            }
            "snapshot" => {
                let sess = guard
                    .as_mut()
                    .ok_or("浏览器未打开，请先调用 action=\"open\"")?;
                let snap = sess.snapshot(1800, TIMEOUT)?;
                let mut out = format!(
                    "URL: {}\nTitle: {}\n\n{}\n\nInteractive elements:\n",
                    snap.url, snap.title, snap.text
                );
                for (idx, el) in snap.elements.iter().take(25).enumerate() {
                    if let Some(href) = &el.href {
                        out.push_str(&format!(
                            "[{}] <{}> `{}` — {} ({})\n",
                            idx + 1,
                            el.tag,
                            el.selector,
                            el.label,
                            href
                        ));
                    } else {
                        out.push_str(&format!(
                            "[{}] <{}> `{}` — {}\n",
                            idx + 1,
                            el.tag,
                            el.selector,
                            el.label
                        ));
                    }
                }
                Ok(out)
            }
            "screenshot" => {
                let sess = guard
                    .as_mut()
                    .ok_or("浏览器未打开，请先调用 action=\"open\"")?;
                let name = call.text("filename").unwrap_or("page.png");
                let (path, bytes) = sess.screenshot(name, TIMEOUT)?;
                Ok(format!("已保存截图：{}（{bytes} 字节）", path.display()))
            }
            "close" => {
                *guard = None;
                Ok("已关闭受控浏览器会话。".into())
            }
            other => Err(format!("未知浏览器操作：{other}")),
        }
    }
}
