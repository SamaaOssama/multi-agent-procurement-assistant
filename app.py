"""
app.py — PROCURE
Gradio studio for the 4-agent CrewAI procurement crew.

    python app.py            -> http://127.0.0.1:7860
"""

from __future__ import annotations

import html
import json
import queue
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import gradio as gr
from dotenv import load_dotenv

# Load API keys from a .env file next to app.py (before anything reads os.environ)
load_dotenv(Path(__file__).resolve().parent / ".env")

from procurement_crew import (
    AGENTS,
    PRESETS,
    REPORT_PATH,
    CompanyContext,
    ProgressEvent,
    missing_live_keys,
    run_procurement,
)

HERE = Path(__file__).resolve().parent
DEFAULT_PRESET = "Enterprise Tech Startup"

# --------------------------------------------------------------------------- #
#  Small inline icons (stroke icons, currentColor)
# --------------------------------------------------------------------------- #
ICONS = {
    "search": '<path d="M11 4a7 7 0 1 1 0 14 7 7 0 0 1 0-14Zm9 16-4.2-4.2"/>',
    "scrape": '<path d="M4 6h16M4 12h10M4 18h7"/><path d="M17 15l3 3-3 3"/>',
    "rank": '<path d="M5 20V10M12 20V4M19 20v-7"/>',
    "report": '<path d="M7 3h7l5 5v13H7z"/><path d="M14 3v5h5M10 13h6M10 17h6"/>',
}
ICON_ORDER = ["search", "scrape", "rank", "report"]


def icon(name: str) -> str:
    return (
        '<svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" '
        f'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">{ICONS[name]}</svg>'
    )


# --------------------------------------------------------------------------- #
#  Run state -> HTML
# --------------------------------------------------------------------------- #
@dataclass
class RunState:
    statuses: list[str] = field(default_factory=lambda: ["idle"] * 4)
    started: list[float | None] = field(default_factory=lambda: [None] * 4)
    finished: list[float | None] = field(default_factory=lambda: [None] * 4)
    metrics: list[int] = field(default_factory=lambda: [0, 0, 0, 0])
    logs: list[ProgressEvent] = field(default_factory=list)
    t0: float = field(default_factory=time.time)

    def apply(self, ev: ProgressEvent) -> None:
        i = ev.agent_index
        if i is not None and ev.status:
            self.statuses[i] = ev.status
            if ev.status == "running":
                self.started[i], self.finished[i] = time.time(), None
                self.metrics[i] = 0
            elif ev.status in ("done", "error"):
                self.finished[i] = time.time()
        if i is None and ev.status == "error":
            self.statuses = ["error" if s == "running" else s for s in self.statuses]
        if i is not None:
            if ev.kind == "url" and i == 0:
                self.metrics[0] += 1
            elif ev.kind == "json" and i == 1:
                self.metrics[1] += 1
            elif i == 1 and ev.log_line.endswith("products ready for analysis"):
                self.metrics[1] = int(ev.log_line.split()[0])
            elif i == 2 and ev.kind == "info" and ev.log_line.startswith("#"):
                self.metrics[2] += 1
            elif i == 3 and ev.status == "done":
                self.metrics[3] = 1
        self.logs.append(ev)
        self.logs = self.logs[-400:]


STATUS_LABEL = {"idle": "Idle", "running": "Running", "done": "Done", "error": "Stopped"}
METRIC_LABEL = ["product URLs found", "products structured", "products ranked", "report saved"]


def render_cards(st: RunState) -> str:
    cards = []
    for i, ag in enumerate(AGENTS):
        s = st.statuses[i]
        if st.started[i]:
            end = st.finished[i] or time.time()
            elapsed = f"{end - st.started[i]:.1f}s"
        else:
            elapsed = "—"
        metric = st.metrics[i]
        metric_txt = ("Yes" if metric else "No") if i == 3 else str(metric)
        cards.append(
            f"""<article class="tcard tc-{ag['accent']} is-{s}" aria-label="{html.escape(ag['name'])}: {STATUS_LABEL[s]}">
  <div class="tc-top">
    <span class="tc-icon">{icon(ICON_ORDER[i])}</span>
    <span class="tc-chip"><i></i>{STATUS_LABEL[s]}</span>
  </div>
  <div class="tc-name"><span class="tc-code">{ag['code']}</span> {html.escape(ag['name'])}</div>
  <div class="tc-tool">{html.escape(ag['tool'])}</div>
  <div class="tc-foot"><strong>{metric_txt}</strong><span>{METRIC_LABEL[i]}</span><em>{elapsed}</em></div>
  <div class="tc-progress"><i></i></div>
</article>"""
        )
    return f'<div class="tgrid">{"".join(cards)}</div>'


def render_status(st: RunState | None, mode: str = "", done: bool = False) -> str:
    if st is None:
        return '<div class="runpill is-idle"><i></i>Ready</div>'
    if done:
        return f'<div class="runpill is-done"><i></i>Finished in {time.time() - st.t0:.1f}s · {mode}</div>'
    running = next((AGENTS[i]["name"] for i, s in enumerate(st.statuses) if s == "running"), None)
    label = f"{running} working" if running else "Starting crew"
    return f'<div class="runpill is-running"><i></i>{label}</div>'


KIND_ICON = {
    "system": "◆", "info": "·", "thought": "≈", "tool": "›", "url": "↗",
    "json": "{}", "success": "✓", "error": "!",
}


def render_logs(st: RunState | None) -> str:
    if st is None or not st.logs:
        return """<div class="term empty">
  <div class="term-bar"><span></span><span></span><span></span><b>crew.log</b></div>
  <div class="term-empty">
    <p class="te-title">No run yet</p>
    <p>Pick a company profile, describe what you need to buy, then run the crew.
    Each agent's reasoning, the Tavily URLs it finds and the product JSON ScrapeGraph extracts stream here.</p>
  </div>
</div>"""
    rows = []
    for ev in st.logs:
        who = AGENTS[ev.agent_index] if ev.agent_index is not None else None
        tag = (f'<span class="lg-agent ag-{who["accent"]}">{who["code"]} {html.escape(who["name"].split()[0])}</span>'
               if who else '<span class="lg-agent ag-sys">crew</span>')
        text = html.escape(ev.log_line)
        if ev.kind == "url":
            text = f'<a href="{text}" target="_blank" rel="noopener">{text}</a>'
        body = f'<span class="lg-text">{text}</span>'
        if ev.kind == "json" and ev.payload is not None:
            pretty = html.escape(json.dumps(ev.payload, indent=2, ensure_ascii=False))
            body += f'<details class="lg-json"><summary>product JSON</summary><pre>{pretty}</pre></details>'
        rows.append(
            f'<div class="lg k-{ev.kind}"><time>{ev.ts}</time>{tag}'
            f'<span class="lg-kind" aria-hidden="true">{KIND_ICON.get(ev.kind, "·")}</span>{body}</div>'
        )
    return (
        '<div class="term"><div class="term-bar"><span></span><span></span><span></span>'
        f'<b>crew.log</b><em>{len(st.logs)} events</em></div>'
        f'<div class="term-body">{"".join(rows)}</div></div>'
    )


def render_report(report_html: str | None, mode: str = "") -> str:
    if not report_html:
        return """<div class="report-frame empty"><div class="report-empty">
  <p class="te-title">The report appears here</p>
  <p>When the Report Agent finishes, the full HTML procurement report renders in this frame and is saved as
  <code>procurement_report.html</code>.</p></div></div>"""
    src = html.escape(report_html, quote=True)
    badge = "Demo data" if mode == "demo" else "Live data"
    return f"""<div class="report-frame">
  <div class="report-chrome"><span></span><span></span><span></span>
    <b>procurement_report.html</b><em class="mode-{mode}">{badge}</em></div>
  <iframe title="Procurement report preview" srcdoc="{src}" sandbox="allow-popups allow-popups-to-escape-sandbox"></iframe>
</div>"""


def render_context(name, industry, budget, qty, specs, priority, regions, vendors, compliance) -> str:
    ctx = build_ctx(name, industry, budget, qty, specs, priority, regions, vendors, compliance)
    return f"""<div class="ctxview">
  <p class="ctx-note">This block is injected into every agent's backstory and every task description,
  so all four agents reason against the same constraints.</p>
  <pre>{html.escape(ctx.as_prompt_block())}</pre>
</div>"""


def build_ctx(name, industry, budget, qty, specs, priority, regions, vendors, compliance) -> CompanyContext:
    return CompanyContext(
        name=(name or "Unnamed company").strip(),
        industry=(industry or "General").strip(),
        budget_per_unit=float(budget or 0) or 1.0,
        quantity=int(qty or 1),
        required_specs=(specs or "").strip(),
        priority=priority or "Best value",
        preferred_regions=(regions or "").strip(),
        preferred_vendors=(vendors or "").strip(),
        compliance=(compliance or "").strip(),
    )


def key_status_html() -> str:
    missing = missing_live_keys()
    if not missing:
        return '<p class="keys ok">Live keys found — turn off demo mode to search the real web.</p>'
    return f'<p class="keys">Demo mode is on because these keys are missing: {html.escape(", ".join(missing))}.</p>'


# --------------------------------------------------------------------------- #
#  Event handlers
# --------------------------------------------------------------------------- #
def apply_preset(preset: str):
    p = PRESETS[preset]
    return (p["name"], p["industry"], p["budget_per_unit"], p["quantity"], p["required_specs"],
            p["priority"], p["preferred_regions"], p["preferred_vendors"], p["compliance"], p["query"])


def run_crew(name, industry, budget, qty, specs, priority, regions, vendors, compliance, query, demo):
    ctx = build_ctx(name, industry, budget, qty, specs, priority, regions, vendors, compliance)
    st = RunState()
    q: queue.Queue = queue.Queue()
    holder: dict = {}

    def worker():
        try:
            holder["result"] = run_procurement(ctx, query, q.put, demo_mode=bool(demo))
        except Exception as exc:  # surfaced in the log, never crashes the UI
            holder["error"] = exc
        finally:
            q.put(None)

    threading.Thread(target=worker, daemon=True).start()
    busy = gr.update(value="Crew running…", interactive=False)
    yield (render_cards(st), render_status(st), render_logs(st), gr.update(), gr.update(),
           gr.update(), busy, gr.Tabs(selected="logs"))

    finished = False
    last = 0.0
    while not finished:
        try:
            ev = q.get(timeout=0.5)
        except queue.Empty:
            yield (render_cards(st), render_status(st), render_logs(st), gr.update(), gr.update(),
                   gr.update(), busy, gr.update())
            continue
        if ev is None:
            finished = True
        else:
            st.apply(ev)
            # drain anything else already queued so the UI updates in batches
            while True:
                try:
                    nxt = q.get_nowait()
                except queue.Empty:
                    break
                if nxt is None:
                    finished = True
                    break
                st.apply(nxt)
        if not finished and time.time() - last < 0.08:
            continue
        last = time.time()
        if not finished:
            yield (render_cards(st), render_status(st), render_logs(st), gr.update(), gr.update(),
                   gr.update(), busy, gr.update())

    idle = gr.update(value="Run procurement crew", interactive=True)
    if "error" in holder:
        st.apply(ProgressEvent(None, "error", f"Run failed: {holder['error']}", "error"))
        yield (render_cards(st), '<div class="runpill is-error"><i></i>Run failed — see log</div>',
               render_logs(st), gr.update(), gr.update(), gr.update(), idle, gr.update())
        return

    res = holder["result"]
    path = str(res.report_path)
    gr.Info(f"Report ready — recommends {res.analysis.recommended}")
    yield (render_cards(st), render_status(st, res.mode, done=True), render_logs(st),
           render_report(res.report_html, res.mode),
           gr.update(value=path, interactive=True), gr.update(value=path, interactive=True),
           idle, gr.Tabs(selected="report"))


# --------------------------------------------------------------------------- #
#  Static HTML blocks
# --------------------------------------------------------------------------- #
BRAND_HTML = """<div class="brand">
  <span class="wordmark" aria-label="Procure"><span class="slash"><b>/</b><b>/</b></span>PROCURE</span>
  <span class="crewbadge"><i></i>CrewAI Sequential</span>
</div>"""

HERO_HTML = """<section class="hero" aria-labelledby="hero-title">
  <div class="ghost" aria-hidden="true">PROCURE</div>
  <div class="rays" aria-hidden="true"></div>
  <p class="hero-pill">Autonomous multi-agent procurement engine</p>
  <h1 id="hero-title">Next-Gen Procurement Intelligence<br><span>Powered by Sequential AI Agents</span></h1>
  <p class="hero-sub">Four agents search vendors, scrape prices and specs, rank every option against your
  company's budget and priorities, then hand you a report finance can sign off on.</p>
  <div class="horizon" aria-hidden="true"><div class="hz-glow"></div><div class="hz-rim"></div><div class="hz-planet"></div></div>
</section>"""

RAIL_HEAD = """<div class="rail-head">
  <span class="rail-mark">PC<span>//</span></span>
  <div><p class="rail-title">Procurement brief</p><p class="rail-sub">Company context for the crew</p></div>
</div>"""

WORK_HEAD = """<div class="work-head">
  <h2><svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" stroke-width="1.6"
    stroke-linejoin="round" aria-hidden="true"><path d="M12 2l2.2 6.6L21 11l-6.8 2.4L12 20l-2.2-6.6L3 11l6.8-2.4z"/></svg>
    Procurement crew</h2>
</div>"""

FONTS = """
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Geist:wght@300;400;500;600;700&family=Geist+Mono:wght@400;500&display=swap" rel="stylesheet">
"""

FORCE_DARK = """
() => {
  document.body.classList.add('dark');
  document.documentElement.classList.add('dark');
}
"""


# --------------------------------------------------------------------------- #
#  Layout
# --------------------------------------------------------------------------- #
def build_app() -> gr.Blocks:
    p0 = PRESETS[DEFAULT_PRESET]
    has_keys = not missing_live_keys()
    existing = str(REPORT_PATH) if REPORT_PATH.exists() else None

    with gr.Blocks(title="PROCURE — Multi-Agent Procurement Studio", fill_width=True) as demo:
        # ---------------- top navigation ----------------
        with gr.Row(elem_id="topnav", equal_height=True):
            gr.HTML(BRAND_HTML, elem_classes="nav-left")
            with gr.Row(elem_classes="nav-pills"):
                nav_studio = gr.Button("Procurement Studio", elem_classes=["pill", "is-active"], size="sm")
                nav_ctx = gr.Button("Company Context", elem_classes="pill", size="sm")
                nav_report = gr.Button("HTML Report", elem_classes="pill", size="sm")
            with gr.Row(elem_classes="nav-right"):
                nav_export = gr.DownloadButton(
                    "Export HTML Report", value=existing, interactive=existing is not None,
                    elem_classes="btn-white", size="sm",
                )

        # ---------------- hero ----------------
        gr.HTML(HERO_HTML, elem_id="hero-wrap")

        # ---------------- dashboard window ----------------
        with gr.Row(elem_id="dash", equal_height=False):
            # left rail
            with gr.Column(elem_id="rail", scale=0, min_width=272):
                gr.HTML(RAIL_HEAD)
                preset = gr.Radio(
                    list(PRESETS.keys()), value=DEFAULT_PRESET, label="Company profile",
                    elem_classes="presets",
                )
                company = gr.Textbox(p0["name"], label="Company name", max_lines=1)
                with gr.Row(elem_classes="tight"):
                    budget = gr.Number(p0["budget_per_unit"], label="Budget / unit (USD)", minimum=1, precision=0)
                    qty = gr.Number(p0["quantity"], label="Quantity", minimum=1, precision=0)
                specs = gr.Textbox(p0["required_specs"], label="Required specs", lines=2)
                priority = gr.Radio(["Best value", "Lowest price"], value=p0["priority"],
                                    label="Priority", elem_classes="seg")
                with gr.Accordion("More constraints", open=False, elem_classes="more"):
                    industry = gr.Textbox(p0["industry"], label="Industry", max_lines=1)
                    regions = gr.Textbox(p0["preferred_regions"], label="Preferred regions", max_lines=1)
                    vendors = gr.Textbox(p0["preferred_vendors"], label="Preferred vendors",
                                         placeholder="Leave empty for open market", max_lines=1)
                    compliance = gr.Textbox(p0["compliance"], label="Compliance & quality", lines=2)
                query = gr.Textbox(p0["query"], label="What do you need to buy?", lines=3,
                                   elem_id="query")
                demo_mode = gr.Checkbox(value=not has_keys, label="Demo mode (offline data, no API keys)",
                                        elem_classes="demo-toggle")
                gr.HTML(key_status_html())
                run_btn = gr.Button("Run procurement crew", elem_id="run-btn")

            # main workspace
            with gr.Column(elem_id="work", scale=1):
                with gr.Row(elem_classes="work-top", equal_height=True):
                    gr.HTML(WORK_HEAD)
                    run_status = gr.HTML(render_status(None), elem_classes="status-slot")
                cards = gr.HTML(render_cards(RunState()), elem_id="cards")
                with gr.Tabs(selected="logs", elem_id="studio-tabs") as tabs:
                    with gr.Tab("Live crew log", id="logs"):
                        logs = gr.HTML(render_logs(None), elem_id="logs", autoscroll=True)
                    with gr.Tab("HTML report", id="report"):
                        report_view = gr.HTML(
                            render_report(REPORT_PATH.read_text("utf-8") if existing else None,
                                          "demo" if existing else ""),
                            elem_id="report",
                        )
                        with gr.Row(elem_classes="report-actions"):
                            dl_tab = gr.DownloadButton(
                                "Download procurement_report.html", value=existing,
                                interactive=existing is not None, elem_classes="btn-glow", size="sm",
                            )
                    with gr.Tab("Company context", id="context"):
                        ctx_view = gr.HTML(render_context(
                            p0["name"], p0["industry"], p0["budget_per_unit"], p0["quantity"],
                            p0["required_specs"], p0["priority"], p0["preferred_regions"],
                            p0["preferred_vendors"], p0["compliance"]))

        gr.HTML('<p class="foot">CrewAI Process.sequential · Tavily search · ScrapeGraph extraction · '
                'Prices change daily: confirm with vendors before ordering.</p>')

        # ---------------- wiring ----------------
        ctx_fields = [company, industry, budget, qty, specs, priority, regions, vendors, compliance]
        preset.change(apply_preset, preset, ctx_fields + [query])
        gr.on([f.change for f in ctx_fields], render_context, ctx_fields, ctx_view,
              show_progress="hidden", queue=False)

        run_btn.click(
            run_crew,
            ctx_fields + [query, demo_mode],
            [cards, run_status, logs, report_view, dl_tab, nav_export, run_btn, tabs],
            concurrency_limit=1,
            show_progress="hidden",
        )

        nav_btns = [nav_studio, nav_ctx, nav_report]
        tab_ids = ["logs", "context", "report"]

        def go(tab_id: str):
            pills = [gr.update(elem_classes=["pill", "is-active"] if t == tab_id else ["pill"])
                     for t in tab_ids]
            return [gr.Tabs(selected=tab_id), *pills]

        for btn, tab_id in zip(nav_btns, tab_ids):
            btn.click(lambda t=tab_id: go(t), None, [tabs, *nav_btns],
                      js=_scroll_js("#dash"), show_progress="hidden", queue=False)

    return demo


def _scroll_js(selector: str) -> str:
    return f"() => {{ document.querySelector('{selector}')?.scrollIntoView({{behavior: 'smooth', block: 'start'}}); }}"


THEME = gr.themes.Base(
    primary_hue=gr.themes.colors.amber,
    neutral_hue=gr.themes.colors.zinc,
    font=[gr.themes.GoogleFont("Geist"), "ui-sans-serif", "system-ui", "sans-serif"],
    font_mono=[gr.themes.GoogleFont("Geist Mono"), "ui-monospace", "monospace"],
).set(
    body_background_fill="#070709",
    body_background_fill_dark="#070709",
    body_text_color="#ececf1",
    body_text_color_dark="#ececf1",
    body_text_color_subdued="#9a9cab",
    body_text_color_subdued_dark="#9a9cab",
    block_background_fill="transparent",
    block_background_fill_dark="transparent",
    block_border_color="rgba(255,255,255,0.09)",
    block_border_color_dark="rgba(255,255,255,0.09)",
    block_label_text_color="#9a9cab",
    block_label_text_color_dark="#9a9cab",
    block_title_text_color="#9a9cab",
    block_title_text_color_dark="#9a9cab",
    input_background_fill="rgba(255,255,255,0.035)",
    input_background_fill_dark="rgba(255,255,255,0.035)",
    input_border_color="rgba(255,255,255,0.10)",
    input_border_color_dark="rgba(255,255,255,0.10)",
    input_border_color_focus="rgba(245,158,11,0.55)",
    input_border_color_focus_dark="rgba(245,158,11,0.55)",
    border_color_primary="rgba(255,255,255,0.09)",
    border_color_primary_dark="rgba(255,255,255,0.09)",
    background_fill_primary="transparent",
    background_fill_primary_dark="transparent",
    background_fill_secondary="rgba(255,255,255,0.03)",
    background_fill_secondary_dark="rgba(255,255,255,0.03)",
    checkbox_background_color="rgba(255,255,255,0.05)",
    checkbox_background_color_dark="rgba(255,255,255,0.05)",
    checkbox_background_color_selected="#d97706",
    checkbox_background_color_selected_dark="#d97706",
    color_accent_soft="rgba(217,119,6,0.15)",
    color_accent_soft_dark="rgba(217,119,6,0.15)",
)

if __name__ == "__main__":
    app = build_app()
    app.queue(default_concurrency_limit=1).launch(
        server_name="127.0.0.1",
        server_port=7860,
        theme=THEME,
        css_paths=[HERE / "style.css"],
        head=FONTS,
        js=FORCE_DARK,
        allowed_paths=[str(HERE)],
        footer_links=["api"],
    )