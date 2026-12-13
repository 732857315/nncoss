//! 统一设计系统样式表（纯 CSS3，零 JavaScript）：
//! 面向亮色／暗色双主题的现代多模态工作台布局，防溢出、零闪烁、无双层滚动条。

pub const STYLE: &str = r#"<style>
:root {
  color-scheme: light dark;
  --font-sans: "Inter", "SF Pro Text", "PingFang SC", "Noto Sans SC", "Hiragino Sans GB", "Microsoft YaHei", system-ui, -apple-system, sans-serif;
  --font-mono: "JetBrains Mono", "SF Mono", ui-monospace, Menlo, Consolas, monospace;

  --bg-app: #f5f7fa;
  --bg-rail: #ffffff;
  --bg-surface: #ffffff;
  --bg-surface-2: #f8fafc;
  --bg-subtle: #edf1f7;
  --bg-hover: #e2e8f2;
  --bg-bar: rgba(255, 255, 255, 0.88);
  --bg-viewport: #0b1120;

  --border: rgba(15, 23, 42, 0.09);
  --border-strong: rgba(15, 23, 42, 0.16);
  --shadow-sm: 0 1px 2px rgba(15, 23, 42, 0.05);
  --shadow-md: 0 6px 20px rgba(15, 23, 42, 0.07);
  --shadow-focus: 0 0 0 3px rgba(15, 118, 110, 0.18);

  --text: #0f172a;
  --text-muted: #475569;
  --text-subtle: #64748b;

  --accent: #0f766e;
  --accent-hover: #0d9488;
  --accent-text: #ffffff;
  --accent-soft: rgba(15, 118, 110, 0.10);
  --accent-border: rgba(15, 118, 110, 0.30);

  --good: #059669;
  --good-soft: rgba(5, 150, 105, 0.12);
  --bad: #dc2626;
  --bad-soft: rgba(220, 38, 38, 0.11);
  --warn: #b45309;
  --warn-soft: rgba(217, 119, 6, 0.13);
  --info: #1d4ed8;
  --info-soft: rgba(37, 99, 235, 0.11);

  --radius-sm: 8px;
  --radius-md: 12px;
  --radius-lg: 16px;
  --radius-pill: 999px;
}

@media (prefers-color-scheme: dark) {
  :root:not([data-theme="light"]) {
    --bg-app: #0a0e17;
    --bg-rail: #0f1523;
    --bg-surface: #141c2e;
    --bg-surface-2: #182236;
    --bg-subtle: #1c273d;
    --bg-hover: #25334e;
    --bg-bar: rgba(15, 21, 35, 0.88);
    --bg-viewport: #05080f;

    --border: rgba(148, 163, 184, 0.13);
    --border-strong: rgba(148, 163, 184, 0.24);
    --shadow-sm: 0 1px 2px rgba(0, 0, 0, 0.32);
    --shadow-md: 0 10px 28px rgba(0, 0, 0, 0.38);
    --shadow-focus: 0 0 0 3px rgba(20, 184, 166, 0.24);

    --text: #f1f5f9;
    --text-muted: #cbd5e1;
    --text-subtle: #94a3b8;

    --accent: #14b8a6;
    --accent-hover: #2dd4bf;
    --accent-text: #042f2e;
    --accent-soft: rgba(20, 184, 166, 0.15);
    --accent-border: rgba(45, 212, 191, 0.38);

    --good: #34d399;
    --good-soft: rgba(16, 185, 129, 0.16);
    --bad: #f87171;
    --bad-soft: rgba(248, 113, 113, 0.16);
    --warn: #fbbf24;
    --warn-soft: rgba(251, 191, 36, 0.16);
    --info: #60a5fa;
    --info-soft: rgba(96, 165, 250, 0.16);
  }
}

:root[data-theme="dark"] {
  color-scheme: dark;
  --bg-app: #0a0e17;
  --bg-rail: #0f1523;
  --bg-surface: #141c2e;
  --bg-surface-2: #182236;
  --bg-subtle: #1c273d;
  --bg-hover: #25334e;
  --bg-bar: rgba(15, 21, 35, 0.88);
  --bg-viewport: #05080f;

  --border: rgba(148, 163, 184, 0.13);
  --border-strong: rgba(148, 163, 184, 0.24);
  --shadow-sm: 0 1px 2px rgba(0, 0, 0, 0.32);
  --shadow-md: 0 10px 28px rgba(0, 0, 0, 0.38);
  --shadow-focus: 0 0 0 3px rgba(20, 184, 166, 0.24);

  --text: #f1f5f9;
  --text-muted: #cbd5e1;
  --text-subtle: #94a3b8;

  --accent: #14b8a6;
  --accent-hover: #2dd4bf;
  --accent-text: #042f2e;
  --accent-soft: rgba(20, 184, 166, 0.15);
  --accent-border: rgba(45, 212, 191, 0.38);

  --good: #34d399;
  --good-soft: rgba(16, 185, 129, 0.16);
  --bad: #f87171;
  --bad-soft: rgba(248, 113, 113, 0.16);
  --warn: #fbbf24;
  --warn-soft: rgba(251, 191, 36, 0.16);
  --info: #60a5fa;
  --info-soft: rgba(96, 165, 250, 0.16);
}
:root[data-theme="light"] { color-scheme: light; }

* { box-sizing: border-box; }
html, body { height: 100%; margin: 0; padding: 0; }
body {
  font-family: var(--font-sans);
  font-size: 14.5px;
  line-height: 1.62;
  background: var(--bg-app);
  color: var(--text);
  -webkit-font-smoothing: antialiased;
}
form { margin: 0; }
a { color: var(--accent); text-decoration: none; }
a:hover { text-decoration: underline; }
:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }

/* ---------------- 统一外壳：左侧导航轨 + 主工作区 ---------------- */
.app {
  display: flex;
  height: 100dvh;
  width: 100%;
  overflow: hidden;
}

.rail {
  width: 244px;
  flex: 0 0 244px;
  background: var(--bg-rail);
  border-right: 1px solid var(--border);
  display: flex;
  flex-direction: column;
  padding: 1rem 0.85rem;
  gap: 1rem;
  overflow-y: auto;
}

.brand {
  display: flex;
  align-items: center;
  gap: 0.7rem;
  padding: 0.3rem 0.45rem 0.7rem;
  border-bottom: 1px solid var(--border);
  text-decoration: none;
  color: var(--text);
}
.brand:hover { text-decoration: none; }
.brand-mark {
  width: 34px;
  height: 34px;
  border-radius: 10px;
  background: linear-gradient(135deg, var(--accent), #0284c7);
  color: #fff;
  display: grid;
  place-items: center;
  flex: 0 0 34px;
  box-shadow: var(--shadow-sm);
}
.brand-text { min-width: 0; }
.brand-name { font-size: 0.96rem; font-weight: 700; letter-spacing: -0.01em; line-height: 1.2; }
.brand-sub { font-size: 0.72rem; color: var(--text-subtle); letter-spacing: 0.02em; }

.nav-group { display: flex; flex-direction: column; gap: 0.25rem; }
.nav-label {
  font-size: 0.7rem;
  font-weight: 600;
  text-transform: uppercase;
  letter-spacing: 0.08em;
  color: var(--text-subtle);
  padding: 0.2rem 0.6rem;
}
.nav-item {
  display: flex;
  align-items: center;
  gap: 0.65rem;
  padding: 0.6rem 0.68rem;
  border-radius: var(--radius-md);
  color: var(--text-muted);
  text-decoration: none;
  border: 1px solid transparent;
  transition: background 0.14s ease, color 0.14s ease, border-color 0.14s ease;
}
.nav-item:hover { background: var(--bg-subtle); color: var(--text); text-decoration: none; }
.nav-item.active {
  background: var(--accent-soft);
  color: var(--accent);
  border-color: var(--accent-border);
  font-weight: 600;
}
.nav-icon { width: 18px; height: 18px; flex: 0 0 18px; opacity: 0.9; }
.nav-meta { display: flex; flex-direction: column; min-width: 0; flex: 1; }
.nav-title { font-size: 0.88rem; line-height: 1.25; }
.nav-desc {
  font-size: 0.71rem;
  color: var(--text-subtle);
  font-weight: 400;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}
.nav-badge {
  font-size: 0.68rem;
  font-weight: 600;
  padding: 0.12rem 0.45rem;
  border-radius: var(--radius-pill);
  background: var(--bg-subtle);
  color: var(--text-subtle);
  white-space: nowrap;
}
.nav-badge.live { background: var(--good-soft); color: var(--good); }

.rail-footer {
  margin-top: auto;
  padding: 0.75rem 0.8rem;
  border-radius: var(--radius-md);
  background: var(--bg-surface-2);
  border: 1px solid var(--border);
  display: grid;
  gap: 0.35rem;
}
.rail-footer-title {
  font-size: 0.76rem;
  font-weight: 650;
  color: var(--text);
  display: flex;
  align-items: center;
  gap: 0.45rem;
}
.rail-footer-sub { font-size: 0.72rem; color: var(--text-subtle); line-height: 1.45; }

/* 商业级左侧会话列表与分段切换控件 */
.thread-section {
  display: flex;
  flex-direction: column;
  gap: 0.35rem;
  min-height: 0;
  flex: 1;
  overflow-y: auto;
  padding-top: 0.55rem;
  border-top: 1px solid var(--border);
}
.new-chat-btn {
  width: 100%;
  justify-content: flex-start;
  padding: 0.5rem 0.72rem;
  border-radius: var(--radius-md);
  background: var(--accent-soft);
  border-color: var(--accent-border);
  color: var(--accent);
  font-weight: 650;
  font-size: 0.83rem;
}
.new-chat-btn:hover { background: var(--accent); color: var(--accent-text); }
.thread-list { display: flex; flex-direction: column; gap: 0.2rem; }
.thread-row {
  display: flex;
  align-items: center;
  gap: 0.25rem;
  border-radius: var(--radius-sm);
}
.thread-row.active { background: var(--bg-subtle); }
.thread-select { flex: 1; min-width: 0; }
.thread-btn {
  width: 100%;
  justify-content: space-between;
  padding: 0.4rem 0.55rem;
  border: 1px solid transparent;
  background: transparent;
  color: var(--text-muted);
  font-size: 0.8rem;
  font-weight: 500;
  text-align: left;
}
.thread-btn:hover { background: var(--bg-subtle); color: var(--text); }
.thread-row.active .thread-btn { color: var(--text); font-weight: 650; }
.thread-title {
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
  min-width: 0;
  flex: 1;
}
.thread-del {
  padding: 0.2rem 0.42rem;
  border: none;
  background: transparent;
  color: var(--text-subtle);
  font-size: 0.85rem;
  border-radius: 6px;
}
.thread-del:hover { background: var(--bad-soft); color: var(--bad); }

.seg-group {
  display: inline-flex;
  align-items: center;
  gap: 0.18rem;
  padding: 0.18rem;
  border-radius: var(--radius-sm);
  background: var(--bg-subtle);
  border: 1px solid var(--border);
}
.seg-group.seg-full { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); width: 100%; }
.seg-btn {
  width: 100%;
  padding: 0.24rem 0.52rem;
  font-size: 0.75rem;
  font-weight: 600;
  border: 1px solid transparent;
  border-radius: 6px;
  background: transparent;
  color: var(--text-subtle);
}
.seg-btn:hover { color: var(--text); background: var(--bg-hover); }
.seg-btn.is-active {
  background: var(--bg-surface);
  color: var(--text);
  border-color: var(--border);
  box-shadow: var(--shadow-sm);
}

/* 商业级一键浮层（模型切换 / 参数设置） */
.popover { position: relative; }
.popover > summary {
  list-style: none;
  cursor: pointer;
  display: inline-flex;
  align-items: center;
  gap: 0.45rem;
  padding: 0.36rem 0.72rem;
  border-radius: var(--radius-sm);
  border: 1px solid var(--border-strong);
  background: var(--bg-surface);
  color: var(--text);
  font-size: 0.84rem;
  font-weight: 650;
  box-shadow: var(--shadow-sm);
  user-select: none;
}
.popover > summary::-webkit-details-marker { display: none; }
.popover > summary:hover { border-color: var(--accent-border); background: var(--bg-surface-2); }
.popover[open] > summary { border-color: var(--accent); box-shadow: var(--shadow-focus); }
.popover-caret { font-size: 0.72rem; color: var(--text-subtle); }
.popover-menu {
  position: absolute;
  top: calc(100% + 0.45rem);
  left: 0;
  z-index: 40;
  width: min(24rem, 90vw);
  max-height: 70vh;
  overflow-y: auto;
  background: var(--bg-surface);
  border: 1px solid var(--border-strong);
  border-radius: var(--radius-md);
  padding: 0.6rem;
  box-shadow: var(--shadow-md);
  display: grid;
  gap: 0.5rem;
}
.popover-right .popover-menu { left: auto; right: 0; width: min(21rem, 90vw); }
.popover-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 0.5rem;
  padding: 0.2rem 0.35rem 0.45rem;
  border-bottom: 1px solid var(--border);
  font-size: 0.76rem;
  font-weight: 650;
  color: var(--text-subtle);
}
.menu-list { display: grid; gap: 0.28rem; }
.menu-item {
  width: 100%;
  display: flex;
  flex-direction: column;
  align-items: flex-start;
  gap: 0.16rem;
  padding: 0.52rem 0.65rem;
  border-radius: var(--radius-sm);
  border: 1px solid transparent;
  background: transparent;
  color: var(--text);
  text-align: left;
  white-space: normal;
}
.menu-item:hover { background: var(--bg-subtle); border-color: var(--border); }
.menu-item.is-active {
  background: var(--accent-soft);
  border-color: var(--accent-border);
}
.menu-item-top {
  width: 100%;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 0.5rem;
  font-size: 0.84rem;
  font-weight: 650;
}
.menu-item-sub { font-size: 0.73rem; color: var(--text-subtle); font-weight: 400; }

/* 顶部工作区子标签栏（Vision 模式切换 / 源类型切换） */
.tab-bar {
  display: inline-flex;
  align-items: center;
  gap: 0.28rem;
  padding: 0.22rem;
  border-radius: var(--radius-md);
  background: var(--bg-subtle);
  border: 1px solid var(--border);
  flex-wrap: wrap;
}
.tab-link {
  display: inline-flex;
  align-items: center;
  gap: 0.35rem;
  padding: 0.38rem 0.78rem;
  border-radius: var(--radius-sm);
  font-size: 0.82rem;
  font-weight: 600;
  color: var(--text-muted);
  text-decoration: none;
}
.tab-link:hover { color: var(--text); background: var(--bg-hover); text-decoration: none; }
.tab-link.is-active {
  background: var(--bg-surface);
  color: var(--accent);
  box-shadow: var(--shadow-sm);
}

.dot {
  width: 8px;
  height: 8px;
  border-radius: 999px;
  display: inline-block;
  flex: 0 0 8px;
  background: var(--text-subtle);
}
.dot.good { background: var(--good); box-shadow: 0 0 0 3px var(--good-soft); }
.dot.bad { background: var(--bad); box-shadow: 0 0 0 3px var(--bad-soft); }
.dot.warn { background: var(--warn); }
.dot.pulse { background: var(--good); animation: pulse-ring 1.8s ease-out infinite; }
@keyframes pulse-ring {
  0% { box-shadow: 0 0 0 0 var(--good-soft); }
  70% { box-shadow: 0 0 0 7px transparent; }
  100% { box-shadow: 0 0 0 0 transparent; }
}

/* ---------------- 主舞台 ---------------- */
.stage {
  flex: 1;
  min-width: 0;
  height: 100%;
  display: flex;
  flex-direction: column;
  background: var(--bg-app);
}
.stage-chat { overflow: hidden; }
.stage-scroll { overflow-y: auto; }

.bar {
  order: 0;
  position: sticky;
  top: 0;
  z-index: 10;
  display: flex;
  align-items: center;
  gap: 0.75rem;
  flex-wrap: wrap;
  min-height: 56px;
  padding: 0.6rem 1.4rem;
  background: var(--bg-bar);
  backdrop-filter: blur(12px);
  border-bottom: 1px solid var(--border);
}
.bar-heading {
  display: flex;
  align-items: center;
  gap: 0.6rem;
  flex-wrap: wrap;
  min-width: 0;
}
.bar h1 { margin: 0; font-size: 1rem; font-weight: 700; letter-spacing: -0.01em; }
.bar-sub { font-size: 0.8rem; color: var(--text-subtle); }
.bar-actions {
  margin-left: auto;
  display: flex;
  align-items: center;
  gap: 0.45rem;
  flex-wrap: wrap;
}
.bar > .bar-actions > form,
.bar .seg-group form { display: flex; align-items: center; gap: 0.4rem; }
.popover-menu .menu-list form { display: block; width: 100%; }
.popover-menu .field-grid { display: grid; gap: 0.72rem; }

/* ---------------- 通用控件与防溢出基线 ---------------- */
.btn, button, .action-link {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: 0.38rem;
  padding: 0.46rem 0.9rem;
  font: inherit;
  font-size: 0.84rem;
  font-weight: 550;
  line-height: 1.25;
  border-radius: var(--radius-sm);
  border: 1px solid var(--border-strong);
  background: var(--bg-surface);
  color: var(--text);
  cursor: pointer;
  text-decoration: none;
  transition: background 0.14s ease, border-color 0.14s ease;
  white-space: nowrap;
}
.btn:hover, button:hover, .action-link:hover {
  background: var(--bg-subtle);
  text-decoration: none;
}
button:disabled { opacity: 0.45; cursor: not-allowed; }

.btn-primary, .send button[type="submit"] {
  background: var(--accent);
  border-color: var(--accent);
  color: var(--accent-text);
  font-weight: 600;
}
.btn-primary:hover, .send button[type="submit"]:hover {
  background: var(--accent-hover);
  border-color: var(--accent-hover);
}
.btn-danger, .stop button {
  background: var(--bad-soft);
  border-color: rgba(220, 38, 38, 0.35);
  color: var(--bad);
}
.btn-danger:hover, .stop button:hover {
  background: var(--bad);
  border-color: var(--bad);
  color: #fff;
}
.btn-ghost { background: transparent; border-color: var(--border); color: var(--text-muted); }
.btn-sm { padding: 0.34rem 0.68rem; font-size: 0.8rem; }

select, input[type=text], input[type=number], input[type=url], textarea {
  width: 100%;
  max-width: 100%;
  min-width: 0;
  font: inherit;
  font-size: 0.87rem;
  color: var(--text);
  background: var(--bg-surface);
  border: 1px solid var(--border-strong);
  border-radius: var(--radius-sm);
  padding: 0.48rem 0.7rem;
  transition: border-color 0.14s ease, box-shadow 0.14s ease;
}
select:focus, input:focus, textarea:focus {
  outline: none;
  border-color: var(--accent);
  box-shadow: var(--shadow-focus);
}
.bar select { width: auto; max-width: 15rem; padding: 0.34rem 0.6rem; font-size: 0.82rem; }

.pill {
  display: inline-flex;
  align-items: center;
  gap: 0.32rem;
  padding: 0.16rem 0.56rem;
  border-radius: var(--radius-pill);
  font-size: 0.74rem;
  font-weight: 600;
  line-height: 1.35;
  background: var(--bg-subtle);
  color: var(--text-muted);
  border: 1px solid transparent;
}
.pill-good { background: var(--good-soft); color: var(--good); }
.pill-bad { background: var(--bad-soft); color: var(--bad); }
.pill-warn { background: var(--warn-soft); color: var(--warn); }
.pill-info { background: var(--info-soft); color: var(--info); }
.pill-accent { background: var(--accent-soft); color: var(--accent); border-color: var(--accent-border); }

.banner {
  padding: 0.72rem 1rem;
  border-radius: var(--radius-md);
  border: 1px solid var(--border);
  background: var(--bg-surface);
  font-size: 0.85rem;
  line-height: 1.55;
  box-shadow: var(--shadow-sm);
  overflow-wrap: anywhere;
}
.banner-info { border-color: var(--accent-border); background: var(--accent-soft); color: var(--text); }
.banner-error { border-color: rgba(220, 38, 38, 0.35); background: var(--bad-soft); color: var(--bad); }

/* ---------------- 对话工作台（/） ---------------- */
.scroller {
  order: 1;
  flex: 1;
  overflow-y: auto;
  display: flex;
  flex-direction: column-reverse;
}
.scroller.scroller-empty {
  flex-direction: column;
  justify-content: center;
}
.chat {
  width: min(48rem, 100% - 2.5rem);
  margin: 0 auto;
  padding: 1.25rem 0 1.65rem;
  display: grid;
  gap: 1.1rem;
}
.notice {
  margin: 0 auto;
  padding: 0.45rem 0.95rem;
  border-radius: var(--radius-pill);
  background: var(--accent-soft);
  border: 1px solid var(--accent-border);
  color: var(--text);
  font-size: 0.83rem;
  text-align: center;
}

.empty-hero {
  margin: 0 auto;
  max-width: 40rem;
  text-align: center;
  display: grid;
  gap: 0.8rem;
  justify-items: center;
}
.empty-emblem {
  width: 48px;
  height: 48px;
  border-radius: 14px;
  background: linear-gradient(135deg, var(--accent), #0284c7);
  color: #fff;
  display: grid;
  place-items: center;
  box-shadow: var(--shadow-md);
}
.empty-hero h2 { margin: 0; font-size: 1.3rem; font-weight: 700; letter-spacing: -0.02em; }
.empty { margin: 0; color: var(--text-subtle); font-size: 0.88rem; }
.starter-grid {
  width: 100%;
  margin-top: 0.65rem;
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 0.65rem;
}
.starter-card {
  width: 100%;
  text-align: left;
  padding: 0.82rem 0.95rem;
  border-radius: var(--radius-md);
  border: 1px solid var(--border);
  background: var(--bg-surface);
  color: var(--text);
  display: flex;
  flex-direction: column;
  align-items: flex-start;
  gap: 0.2rem;
  box-shadow: var(--shadow-sm);
  white-space: normal;
}
.starter-card:hover { border-color: var(--accent-border); background: var(--bg-surface-2); }
.starter-title { font-size: 0.85rem; font-weight: 650; color: var(--text); }
.starter-sub { font-size: 0.77rem; color: var(--text-subtle); font-weight: 400; }

.message { display: grid; gap: 0.36rem; }
.message .who {
  display: inline-flex;
  align-items: center;
  gap: 0.45rem;
  font-size: 0.76rem;
  font-weight: 650;
  color: var(--text-subtle);
}
.assistant .who::before {
  content: "n";
  width: 20px;
  height: 20px;
  border-radius: 6px;
  background: linear-gradient(135deg, var(--accent), #0284c7);
  color: #fff;
  font-size: 0.72rem;
  font-weight: 800;
  display: inline-grid;
  place-items: center;
  flex: 0 0 20px;
}
.ctx-pill {
  display: inline-flex;
  align-items: center;
  gap: 0.45rem;
  padding: 0.18rem 0.6rem;
  border-radius: var(--radius-pill);
  background: var(--bg-subtle);
  color: var(--text-muted);
  font-size: 0.75rem;
  font-family: var(--font-mono);
}
.ctx-meter {
  width: 3.8rem;
  height: 0.42rem;
  border-radius: 999px;
  overflow: hidden;
  accent-color: var(--accent);
}
.user .who { justify-self: end; padding-right: 0.35rem; }
.user .body {
  justify-self: end;
  max-width: 82%;
  background: var(--accent);
  color: var(--accent-text);
  border-radius: 16px 16px 4px 16px;
  padding: 0.68rem 1.02rem;
  white-space: pre-wrap;
  overflow-wrap: anywhere;
  box-shadow: var(--shadow-sm);
}
.assistant {
  background: var(--bg-surface);
  border: 1px solid var(--border);
  border-radius: var(--radius-lg);
  padding: 1rem 1.18rem;
  box-shadow: var(--shadow-sm);
}
.assistant .body { overflow-wrap: anywhere; }
.assistant .body > :first-child { margin-top: 0; }
.assistant .body > :last-child { margin-bottom: 0; }
.live { white-space: pre-wrap; }
.live::after {
  content: "▍";
  color: var(--accent);
  margin-left: 1px;
  animation: blink 1s steps(2, start) infinite;
}
@keyframes blink { to { opacity: 0; } }
.rendered { display: none; }
@supports selector(:has(*)) {
  .rendered { display: block; }
  .live:has(+ .rendered) { display: none; }
}

.thinking {
  border-left: 3px solid var(--accent-border);
  background: var(--bg-surface-2);
  border-radius: 0 var(--radius-sm) var(--radius-sm) 0;
  padding: 0.45rem 0.85rem;
  margin: 0.25rem 0;
}
.thinking summary { cursor: pointer; font-size: 0.82rem; font-weight: 600; color: var(--text-muted); }
.thought { margin-top: 0.4rem; white-space: pre-wrap; font-size: 0.86rem; color: var(--text-subtle); }

.tool {
  border-left: 3px solid var(--warn);
  background: var(--warn-soft);
  border-radius: 0 var(--radius-sm) var(--radius-sm) 0;
  padding: 0.45rem 0.85rem;
  margin: 0.25rem 0;
}
.tool summary {
  cursor: pointer;
  font-size: 0.82rem;
  font-weight: 600;
  overflow-wrap: anywhere;
  font-family: var(--font-mono);
  color: var(--text);
}
.tool-output {
  margin-top: 0.4rem;
  white-space: pre-wrap;
  overflow-wrap: anywhere;
  font-size: 0.82rem;
  font-family: var(--font-mono);
  color: var(--text-muted);
  max-height: 18rem;
  overflow-y: auto;
}

.meta { margin: 0.25rem 0 0; font-size: 0.76rem; color: var(--text-subtle); }
.speech { display: block; height: 2.15rem; width: min(20rem, 100%); margin-top: 0.25rem; }
.sources { margin: 0.45rem 0 0; padding-left: 1.35rem; font-size: 0.8rem; color: var(--text-muted); }
.sources a { color: var(--accent); }
.error { color: var(--bad); font-weight: 550; }

pre {
  position: relative;
  background: var(--bg-subtle);
  border: 1px solid var(--border);
  padding: 0.85rem 1rem;
  border-radius: var(--radius-md);
  overflow-x: auto;
  font-size: 0.84rem;
  line-height: 1.55;
}
pre[data-lang] { padding-top: 2.05rem; }
pre[data-lang]::before {
  content: attr(data-lang);
  position: absolute;
  top: 0.42rem;
  right: 0.65rem;
  font-family: var(--font-mono);
  font-size: 0.68rem;
  font-weight: 650;
  text-transform: uppercase;
  letter-spacing: 0.05em;
  padding: 0.1rem 0.45rem;
  border-radius: 5px;
  background: var(--bg-surface);
  border: 1px solid var(--border);
  color: var(--text-subtle);
}
code { font-family: var(--font-mono); font-size: 0.87em; }
:not(pre) > code { background: var(--bg-subtle); padding: 0.14em 0.36em; border-radius: 5px; }
table { border-collapse: collapse; width: 100%; font-size: 0.84rem; }
th, td { border-bottom: 1px solid var(--border); padding: 0.5rem 0.65rem; text-align: left; }
th { font-size: 0.74rem; font-weight: 650; color: var(--text-subtle); background: var(--bg-surface-2); }
blockquote {
  margin: 0.5rem 0;
  padding: 0.25rem 0.9rem;
  border-left: 3px solid var(--accent-border);
  color: var(--text-muted);
}

/* ---------------- 悬浮输入坞（标准流式布局，零 display:contents 风险） ---------------- */
.composer {
  order: 2;
  padding: 0.75rem 1.4rem 1rem;
  background: linear-gradient(to top, var(--bg-app) 82%, transparent);
}
.composer-dock {
  width: min(48rem, 100%);
  margin: 0 auto;
  background: var(--bg-surface);
  border: 1px solid var(--border-strong);
  border-radius: var(--radius-lg);
  padding: 0.65rem 0.8rem;
  box-shadow: var(--shadow-md);
  display: flex;
  flex-direction: column;
  gap: 0.5rem;
  transition: border-color 0.15s ease, box-shadow 0.15s ease;
}
.composer-dock:focus-within {
  border-color: var(--accent);
  box-shadow: var(--shadow-md), var(--shadow-focus);
}
.send { display: flex; flex-direction: column; gap: 0.5rem; }
.send-row {
  display: flex;
  gap: 0.5rem;
  align-items: center;
}
.send input[type=text] {
  width: auto;
  flex: 1;
  min-width: 0;
  border: none;
  background: transparent;
  padding: 0.42rem 0.45rem;
  font-size: 0.95rem;
  box-shadow: none;
}
.send input[type=text]:focus { box-shadow: none; }
.send-toggles {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 0.5rem;
  flex-wrap: wrap;
  padding-top: 0.45rem;
  border-top: 1px solid var(--border);
}
.toggle-group {
  display: flex;
  align-items: center;
  gap: 0.4rem;
  flex-wrap: wrap;
}
.composer-actions {
  display: flex;
  align-items: center;
  justify-content: flex-end;
  gap: 0.4rem;
  flex-wrap: wrap;
}
.hidden-form { display: none; }
.think {
  font-size: 0.8rem;
  font-weight: 550;
  white-space: nowrap;
  display: inline-flex;
  gap: 0.35rem;
  align-items: center;
  padding: 0.26rem 0.6rem;
  border-radius: var(--radius-pill);
  background: var(--bg-subtle);
  color: var(--text-muted);
  border: 1px solid transparent;
  cursor: pointer;
  user-select: none;
}
.think:hover { background: var(--bg-hover); color: var(--text); }
.think input[type=checkbox] { accent-color: var(--accent); margin: 0; }
@supports selector(:has(*)) {
  .think:has(input[type=checkbox]:checked) {
    background: var(--accent-soft);
    color: var(--accent);
    border-color: var(--accent-border);
  }
}
.voice input[type=file] { max-width: 11.5rem; font-size: 0.74rem; }
.stop { display: none; }
body.streaming:not(:has(#done)) .stop { display: inline-flex; }
.after-done { display: inline-flex; gap: 0.4rem; align-items: center; flex-wrap: wrap; }
body.streaming:not(:has(#done)) .after-done { display: none; }

/* ---------------- 工作台卡片与网格（Vision / Audio / Models） ---------------- */
.workspace {
  width: min(82rem, 100%);
  margin: 0 auto;
  padding: 1.3rem 1.5rem 2.5rem;
  display: grid;
  gap: 1.15rem;
}

.kpi-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(11.5rem, 1fr));
  gap: 0.85rem;
}
.kpi-card {
  background: var(--bg-surface);
  border: 1px solid var(--border);
  border-radius: var(--radius-md);
  padding: 0.88rem 1.05rem;
  box-shadow: var(--shadow-sm);
  display: grid;
  gap: 0.18rem;
}
.kpi-label { font-size: 0.75rem; font-weight: 600; color: var(--text-subtle); }
.kpi-value { font-size: 1.4rem; font-weight: 750; letter-spacing: -0.02em; line-height: 1.2; }
.kpi-value-sm { font-size: 1.12rem; }
.kpi-sub { font-size: 0.75rem; color: var(--text-subtle); }
.kpi-good .kpi-value { color: var(--good); }
.kpi-bad .kpi-value { color: var(--bad); }
.kpi-warn .kpi-value { color: var(--warn); }
.kpi-accent .kpi-value { color: var(--accent); }

.card {
  background: var(--bg-surface);
  border: 1px solid var(--border);
  border-radius: var(--radius-lg);
  padding: 1.1rem 1.2rem;
  box-shadow: var(--shadow-sm);
  display: grid;
  gap: 0.85rem;
  align-content: start;
  min-width: 0;
}
.card-inset { background: var(--bg-surface-2); box-shadow: none; }
.card-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 0.65rem;
  flex-wrap: wrap;
}
.card-title { margin: 0; font-size: 0.94rem; font-weight: 700; letter-spacing: -0.01em; }
.card-sub { margin: 0; font-size: 0.82rem; color: var(--text-subtle); line-height: 1.5; }

.grid-2 {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 1.1rem;
  align-items: start;
}

.drawer {
  background: var(--bg-surface);
  border: 1px solid var(--border);
  border-radius: var(--radius-md);
  box-shadow: var(--shadow-sm);
  overflow: hidden;
}
.drawer summary {
  cursor: pointer;
  padding: 0.82rem 1.1rem;
  font-size: 0.86rem;
  font-weight: 650;
  color: var(--text);
  list-style: none;
  display: flex;
  align-items: center;
  justify-content: space-between;
}
.drawer summary::-webkit-details-marker { display: none; }
.drawer summary::after { content: "▾"; color: var(--text-subtle); font-size: 0.85rem; }
.drawer[open] summary { border-bottom: 1px solid var(--border); background: var(--bg-surface-2); }
.drawer[open] summary::after { content: "▴"; }
.drawer-body { padding: 1rem 1.1rem; }

/* ---------------- 视觉质检工作台（/vision，零溢出零 iframe） ---------------- */
.vision-layout {
  display: grid;
  grid-template-columns: minmax(0, 1.15fr) minmax(20rem, 1fr);
  gap: 1.15rem;
  align-items: start;
}
.vision-left { display: grid; gap: 0.95rem; min-width: 0; }
.telemetry-card { min-width: 0; }

.viewport-card {
  background: var(--bg-viewport);
  border: 1px solid var(--border-strong);
  border-radius: var(--radius-lg);
  overflow: hidden;
  box-shadow: var(--shadow-md);
}
.viewport-bar {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 0.6rem;
  flex-wrap: wrap;
  padding: 0.65rem 1rem;
  background: rgba(15, 23, 42, 0.84);
  border-bottom: 1px solid rgba(148, 163, 184, 0.14);
  color: #e2e8f0;
  font-size: 0.82rem;
}
.viewport-stage {
  min-height: 22rem;
  display: grid;
  place-items: center;
  padding: 1rem;
}
.viewport-img {
  width: auto;
  max-width: min(100%, 512px);
  max-height: 56vh;
  height: auto;
  border-radius: 10px;
  display: block;
}
.viewport-empty {
  text-align: center;
  color: #94a3b8;
  max-width: 28rem;
  display: grid;
  gap: 0.85rem;
  justify-items: center;
  padding: 1.8rem 1rem;
}
.viewport-empty h3 { margin: 0; color: #f8fafc; font-size: 1.02rem; }
.viewport-empty p { margin: 0; font-size: 0.84rem; line-height: 1.55; }
.viewport-actions { display: flex; gap: 0.6rem; flex-wrap: wrap; justify-content: center; }

.field-grid { display: grid; gap: 0.72rem; min-width: 0; }
.field-row { display: flex; gap: 0.6rem; align-items: flex-end; flex-wrap: wrap; min-width: 0; }
.field-label {
  display: grid;
  gap: 0.28rem;
  font-size: 0.8rem;
  font-weight: 600;
  color: var(--text-muted);
  flex: 1 1 12rem;
  min-width: 0;
}
.field-narrow { flex: 0 1 6.5rem; }
.file-drop {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 0.65rem;
  flex-wrap: wrap;
  padding: 0.65rem 0.85rem;
  border-radius: var(--radius-md);
  border: 1.5px dashed var(--border-strong);
  background: var(--bg-surface-2);
}
.file-drop input[type=file] { font-size: 0.82rem; max-width: 100%; min-width: 0; flex: 1 1 12rem; }
.check-line {
  display: flex;
  align-items: flex-start;
  gap: 0.45rem;
  font-size: 0.82rem;
  color: var(--text-muted);
  line-height: 1.45;
  white-space: normal;
  cursor: pointer;
}
.check-line input[type=checkbox] { accent-color: var(--accent); margin-top: 0.2rem; flex: 0 0 auto; }

.panel-body {
  height: auto;
  min-height: 100%;
  background: var(--bg-surface);
  padding: 1rem;
  display: grid;
  gap: 0.9rem;
  align-content: start;
}
.empty-panel {
  padding: 1.5rem 0.5rem;
  text-align: center;
  display: grid;
  gap: 0.45rem;
}
.panel-kpis {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 0.6rem;
}
.mini-kpi {
  background: var(--bg-surface-2);
  border: 1px solid var(--border);
  border-radius: var(--radius-sm);
  padding: 0.58rem 0.72rem;
}
.mini-kpi-label { font-size: 0.71rem; color: var(--text-subtle); font-weight: 600; }
.mini-kpi-val { font-size: 1.15rem; font-weight: 750; line-height: 1.25; }

.obj-list { display: grid; gap: 0.65rem; }
.obj-card {
  border: 1px solid var(--border);
  border-left-width: 4px;
  border-radius: var(--radius-md);
  padding: 0.75rem 0.9rem;
  background: var(--bg-surface-2);
  display: grid;
  gap: 0.42rem;
}
.obj-card.is-good { border-left-color: var(--good); }
.obj-card.is-bad { border-left-color: var(--bad); }
.obj-card.is-pending { border-left-color: var(--warn); }
.obj-top { display: flex; align-items: center; justify-content: space-between; gap: 0.5rem; flex-wrap: wrap; }
.obj-id { font-weight: 750; font-size: 0.9rem; }
.obj-metrics {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 0.45rem;
}
.metric-cell {
  background: var(--bg-surface);
  border: 1px solid var(--border);
  border-radius: var(--radius-sm);
  padding: 0.42rem 0.55rem;
  display: grid;
  gap: 0.1rem;
}
.metric-k { font-size: 0.68rem; color: var(--text-subtle); font-weight: 600; }
.metric-v { font-size: 0.8rem; font-weight: 700; font-family: var(--font-mono); color: var(--text); }
.rank-bar {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 0.5rem;
  font-size: 0.76rem;
  color: var(--text-muted);
}
.size-meter {
  flex: 1;
  height: 0.45rem;
  min-width: 4rem;
  accent-color: var(--accent);
}
.defect-meter-list { display: grid; gap: 0.35rem; }
.defect-meter-row {
  display: grid;
  grid-template-columns: minmax(4.5rem, auto) 1fr auto;
  align-items: center;
  gap: 0.5rem;
  font-size: 0.76rem;
}
.defect-meter-row meter { width: 100%; height: 0.45rem; accent-color: var(--bad); }

/* 7 步可视化质检时间轴 */
.stepper {
  display: grid;
  grid-template-columns: repeat(7, minmax(0, 1fr));
  gap: 0.35rem;
  padding: 0.65rem 0.8rem;
  background: var(--bg-surface);
  border: 1px solid var(--border);
  border-radius: var(--radius-md);
  box-shadow: var(--shadow-sm);
}
.step-btn {
  width: 100%;
  padding: 0.42rem 0.25rem;
  border-radius: var(--radius-sm);
  border: 1px solid var(--border);
  background: var(--bg-surface-2);
  color: var(--text-subtle);
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 0.12rem;
  font-size: 0.7rem;
  font-weight: 600;
  white-space: nowrap;
}
.step-btn:hover { border-color: var(--accent-border); color: var(--text); }
.step-num { font-family: var(--font-mono); font-size: 0.72rem; }
.step-btn.is-done {
  background: var(--good-soft);
  border-color: rgba(5, 150, 105, 0.28);
  color: var(--good);
}
.step-btn.is-latch {
  background: var(--bad-soft);
  border-color: rgba(220, 38, 38, 0.3);
  color: var(--bad);
}
.step-btn.is-active {
  background: var(--accent);
  border-color: var(--accent);
  color: var(--accent-text);
  box-shadow: var(--shadow-sm);
}
.section-group { display: grid; gap: 0.75rem; }
.section-head {
  display: flex;
  align-items: baseline;
  justify-content: space-between;
  gap: 0.5rem;
  flex-wrap: wrap;
}
.section-title {
  margin: 0;
  font-size: 0.88rem;
  font-weight: 700;
  color: var(--text-muted);
  letter-spacing: 0.01em;
}
.cmd-snippet {
  margin: 0;
  padding: 0.45rem 0.65rem;
  font-size: 0.74rem;
  background: var(--bg-subtle);
  border: 1px solid var(--border);
  border-radius: var(--radius-sm);
  overflow-x: auto;
}
.defect-row { display: flex; flex-wrap: wrap; gap: 0.35rem; }
.archive-block {
  padding-top: 0.85rem;
  border-top: 1px solid var(--border);
  display: grid;
  gap: 0.65rem;
}

/* ---------------- 模型中心卡片（/models） ---------------- */
.model-grid {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(20rem, 1fr));
  gap: 0.95rem;
}
.model-card {
  background: var(--bg-surface);
  border: 1px solid var(--border);
  border-radius: var(--radius-md);
  padding: 1rem 1.1rem;
  box-shadow: var(--shadow-sm);
  display: flex;
  flex-direction: column;
  gap: 0.68rem;
  min-width: 0;
}
.model-card.is-secondary { opacity: 0.84; }
.model-card-head { display: flex; align-items: flex-start; justify-content: space-between; gap: 0.5rem; }
.model-name { font-weight: 700; font-size: 0.94rem; overflow-wrap: anywhere; }
.model-path { font-family: var(--font-mono); font-size: 0.73rem; color: var(--text-subtle); overflow-wrap: anywhere; }
.model-tags { display: flex; flex-wrap: wrap; gap: 0.35rem; }
.model-actions {
  margin-top: auto;
  padding-top: 0.55rem;
  border-top: 1px solid var(--border);
  display: flex;
  gap: 0.45rem;
  flex-wrap: wrap;
  align-items: center;
}

.mono { font-family: var(--font-mono); font-size: 0.81rem; }
.muted { color: var(--text-subtle); font-size: 0.82rem; }
.audio-player { width: 100%; height: 2.35rem; }
.transcript-box {
  background: var(--bg-surface-2);
  border: 1px solid var(--border);
  border-radius: var(--radius-md);
  padding: 0.9rem 1rem;
  white-space: pre-wrap;
  line-height: 1.65;
}
.setup-cmd {
  margin: 0;
  font-size: 0.8rem;
  line-height: 1.5;
}

/* ---------------- 响应式断点 ---------------- */
@media (max-width: 1080px) {
  .vision-layout { grid-template-columns: 1fr; }
}
@media (max-width: 900px) {
  .app { flex-direction: column; }
  .rail {
    width: 100%;
    flex: 0 0 auto;
    flex-direction: row;
    align-items: center;
    border-right: none;
    border-bottom: 1px solid var(--border);
    padding: 0.5rem 0.75rem;
    gap: 0.6rem;
    overflow-x: auto;
    overflow-y: hidden;
  }
  .brand { border-bottom: none; padding: 0 0.35rem 0 0; }
  .brand-sub, .nav-label, .nav-desc, .thread-section, .rail-footer { display: none; }
  .nav-group { flex-direction: row; gap: 0.35rem; }
  .nav-item { padding: 0.44rem 0.68rem; }
  .grid-2, .starter-grid { grid-template-columns: 1fr; }
  .stepper { grid-template-columns: repeat(4, minmax(0, 1fr)); }
  .obj-metrics { grid-template-columns: 1fr; }
  .workspace { padding: 1rem; }
  .bar { padding: 0.55rem 1rem; }
  .composer { padding: 0.65rem 0.85rem 0.85rem; }
  .chat { width: calc(100% - 1.5rem); }
}
</style>"#;
