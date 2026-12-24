//! 统一工作台插件中心（`/plugins`）：零 JavaScript 发现、启停、回滚与调用受信任外部插件。

use nncoss_plugin::PluginSummary;

use crate::markdown::escape_html;
use crate::shell::{self, Section, ShellStatus};

pub struct PluginsPageCtx<'a> {
    pub plugin_root: &'a str,
    pub builtin_kinds: &'a [&'static str],
    pub plugins: &'a [PluginSummary],
    pub notice: Option<&'a str>,
    pub error: Option<&'a str>,
    pub op_output: Option<&'a str>,
    pub shell_status: &'a ShellStatus,
}

pub fn render_page(ctx: &PluginsPageCtx<'_>) -> String {
    let mut html = shell::start(
        "插件中心 · 吻灵枢 nncoss Studio",
        false,
        Section::Plugins,
        "scroll-stage",
        ctx.shell_status,
    );

    html.push_str("<div class=\"page-head\"><div><h1>插件中心</h1><p class=\"muted\">");
    html.push_str(
        "受信任本地插件仓库（零 JS 安全页 · 仅加载显式启用且 SHA-256 校验通过的插件）：<code>",
    );
    html.push_str(&escape_html(ctx.plugin_root));
    html.push_str("</code></p></div></div>");

    if let Some(note) = ctx.notice {
        html.push_str("<div class=\"banner good\">");
        html.push_str(&escape_html(note));
        html.push_str("</div>");
    }
    if let Some(err) = ctx.error {
        html.push_str("<div class=\"banner bad\">");
        html.push_str(&escape_html(err));
        html.push_str("</div>");
    }

    // 内置零开销静态种类
    html.push_str(
        "<section class=\"card\"><h2>内置模型种类（零开销静态快路径）</h2><div class=\"chips\">",
    );
    for &k in ctx.builtin_kinds {
        html.push_str("<span class=\"chip\">");
        html.push_str(&escape_html(k));
        html.push_str("</span>");
    }
    html.push_str("</div></section>");

    // 已安装外部插件
    html.push_str(
        "<section class=\"card\"><h2>已安装外部插件（原生 DLL/.dylib/.so 与 WASM 沙箱）</h2>",
    );
    if ctx.plugins.is_empty() {
        html.push_str(
            "<p class=\"muted\">当前未安装外部插件。可在命令行执行 <code>nncoss plugin install &lt;插件目录&gt; --enable</code> 安装并启用受信任插件，无需重新编译主程序。</p>",
        );
    } else {
        html.push_str("<div class=\"table-wrap\"><table><thead><tr>");
        html.push_str("<th>插件</th><th>版本</th><th>类型</th><th>状态</th><th>任务 / 算子</th><th>SHA-256</th><th>操作</th>");
        html.push_str("</tr></thead><tbody>");
        for p in ctx.plugins {
            let status_badge = if p.enabled {
                "<span class=\"badge good\">已启用</span>"
            } else {
                "<span class=\"badge\">已停用</span>"
            };
            let mut caps = Vec::new();
            if !p.tasks.is_empty() {
                caps.push(format!("task: {}", p.tasks.join(", ")));
            }
            if !p.ops.is_empty() {
                caps.push(format!("op: {}", p.ops.join(", ")));
            }
            let cap_str = if caps.is_empty() {
                "-".to_string()
            } else {
                caps.join(" · ")
            };
            let sha_short = &p.trusted_sha256[..p.trusted_sha256.len().min(16)];
            let id_esc = escape_html(&p.id);
            html.push_str("<tr>");
            html.push_str(&format!(
                "<td><strong>{}</strong><div class=\"muted small\">{}</div></td>",
                escape_html(&p.name),
                id_esc
            ));
            html.push_str(&format!(
                "<td><code>{}</code></td>",
                escape_html(&p.version)
            ));
            html.push_str(&format!("<td><code>{}</code></td>", p.kind.as_str()));
            html.push_str(&format!("<td>{status_badge}</td>"));
            html.push_str(&format!("<td><code>{}</code></td>", escape_html(&cap_str)));
            html.push_str(&format!(
                "<td><code title=\"{}\">{}…</code></td>",
                escape_html(&p.trusted_sha256),
                escape_html(sha_short)
            ));
            html.push_str("<td class=\"actions\">");
            if p.enabled {
                html.push_str(&format!(
                    "<form method=\"post\" action=\"/plugins/disable\" style=\"display:inline\">\
                     <input type=\"hidden\" name=\"id\" value=\"{id_esc}\">\
                     <button class=\"btn small\" type=\"submit\">停用</button></form>"
                ));
            } else {
                html.push_str(&format!(
                    "<form method=\"post\" action=\"/plugins/enable\" style=\"display:inline\">\
                     <input type=\"hidden\" name=\"id\" value=\"{id_esc}\">\
                     <button class=\"btn small primary\" type=\"submit\">启用</button></form>"
                ));
            }
            if !p.previous_versions.is_empty() {
                html.push_str(&format!(
                    " <form method=\"post\" action=\"/plugins/rollback\" style=\"display:inline\">\
                     <input type=\"hidden\" name=\"id\" value=\"{id_esc}\">\
                     <button class=\"btn small\" type=\"submit\">回滚</button></form>"
                ));
            }
            html.push_str("</td></tr>");
        }
        html.push_str("</tbody></table></div>");
    }
    html.push_str("</section>");

    // 在线调用已启用插件自定义算子
    let enabled_ops: Vec<&str> = ctx
        .plugins
        .iter()
        .filter(|p| p.enabled)
        .flat_map(|p| p.ops.iter().map(String::as_str))
        .collect();
    html.push_str("<section class=\"card\"><h2>自定义算子在线调用测试</h2>");
    if enabled_ops.is_empty() {
        html.push_str("<p class=\"muted\">暂无已启用的外部算子插件。启用包含自定义算子的插件后可在此直接验证调用。</p>");
    } else {
        html.push_str("<form method=\"post\" action=\"/plugins/run-op\" class=\"stack\">");
        html.push_str("<label>算子名称 <select name=\"op\">");
        for op in enabled_ops {
            let esc = escape_html(op);
            html.push_str(&format!("<option value=\"{esc}\">{esc}</option>"));
        }
        html.push_str("</select></label>");
        html.push_str("<label>输入向量（逗号分隔 f32）<input type=\"text\" name=\"input\" value=\"1.0, 2.0, 3.0, 4.0\" required></label>");
        html.push_str("<label>可选属性 JSON <input type=\"text\" name=\"attrs\" value='{\"scale\": 2.0, \"bias\": 0.5}'></label>");
        html.push_str("<button class=\"btn primary\" type=\"submit\">执行插件算子</button>");
        html.push_str("</form>");
    }
    if let Some(out) = ctx.op_output {
        html.push_str("<pre class=\"code-out\">");
        html.push_str(&escape_html(out));
        html.push_str("</pre>");
    }
    html.push_str("</section>");

    html.push_str(shell::END);
    html
}
