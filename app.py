"""FlowWork: an AI agent that learns digital workflows by watching human demonstrations."""
import html
import importlib.util
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd
import streamlit as st

import config
from execution.olostep_client import OlostepClient, OlostepError
from execution.workflow_executor import WorkflowExecutor
from learning.workflow_learner import LearningError, learn_workflow
from learning.workflow_schema import FIELD_TYPES, normalize_search_recipe, normalize_workflow
from observation.event_logger import demo_stats, event_rows, load_demonstration
from storage import workflow_storage as store
from utils.helpers import make_id, now_iso, parse_urls
from utils.llm_client import LLMError, get_llm
from verification.result_validator import (
    NOT_FOUND,
    deduplicate_rows,
    resolve_conflict,
    summarize,
    to_dataframe,
    validate_record,
)

config.ensure_dirs()
st.set_page_config(page_title="FlowWork · AI Workflow Agent", page_icon="⚡", layout="wide")

PAGES = ["Dashboard", "Demonstrate", "My Workflows", "Review", "Run", "Results", "History", "Settings"]
STAGES = ["Record", "Understand", "Review", "Execute", "Verify", "Results"]
NAV_LABELS = {
    "Dashboard": "🏠  Dashboard",
    "Demonstrate": "🎬  Record Workflow",
    "My Workflows": "📂  My Workflows",
    "Review": "📝  Review Draft",
    "Run": "⚡  Execute Workflow",
    "Results": "📊  Results",
    "History": "🕒  Execution History",
    "Settings": "⚙️  Settings",
}
PRESET_JOB_SITES = [
    "https://internshala.com/jobs/",
    "https://www.python.org/jobs/",
    "https://www.naukri.com/",
    "https://www.foundit.in/",
    "https://www.linkedin.com/jobs/",
]

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@500;600;700;800&family=Inter:wght@400;500;600&display=swap');
:root {
    --bg: #0B1020;
    --card: #131B2E;
    --card-2: #172038;
    --ink: #F1F5F9;
    --muted: #94A3B8;
    --line: rgba(148, 163, 184, 0.18);
    --accent: #6366F1;
    --purple: #8B5CF6;
    --blue: #3B82F6;
    --ok: #10B981;
    --warn: #F59E0B;
    --err: #EF4444;
}
html, body, [class*="css"], .stApp {
    font-family: 'Inter', system-ui, sans-serif;
    color: var(--ink);
    background: radial-gradient(circle at 12% 8%, rgba(99,102,241,0.16), transparent 36%),
                radial-gradient(circle at 88% 4%, rgba(139,92,246,0.14), transparent 32%),
                linear-gradient(180deg, #0B1120 0%, #0F172A 100%);
}
header[data-testid="stHeader"],
div[data-testid="stToolbar"],
div[data-testid="stDecoration"] {
    background: transparent !important;
    color: var(--ink) !important;
}
.block-container {
    max-width: 100% !important;
    padding: 1rem 2.5rem 2.5rem 2.5rem !important;
}
#MainMenu, footer { visibility: hidden; }
h1, h2, h3, h4 {
    font-family: 'Plus Jakarta Sans', 'Inter', sans-serif !important;
    letter-spacing: -0.02em;
    color: var(--ink) !important;
}
p, label, .stMarkdown { color: var(--ink); }
.stCaption, [data-testid="stCaptionContainer"] { color: var(--muted) !important; }

/* Fixed, tidy Sidebar */
section[data-testid="stSidebar"] {
    min-width: 270px !important;
    max-width: 270px !important;
    background: linear-gradient(180deg, #0D1326 0%, #080C18 100%);
    border-right: 1px solid var(--line);
}
section[data-testid="stSidebar"] .stRadio > div[role="radiogroup"] { gap: 5px; }
section[data-testid="stSidebar"] .stRadio > div[role="radiogroup"] label {
    padding: 0.5rem 0.8rem;
    border-radius: 10px;
    border: 1px solid transparent;
    color: var(--muted);
    transition: all 0.16s ease;
    font-weight: 500;
}
section[data-testid="stSidebar"] .stRadio > div[role="radiogroup"] label:hover {
    background: rgba(99, 102, 241, 0.14);
    border-color: rgba(99, 102, 241, 0.28);
    color: #fff;
}
section[data-testid="stSidebar"] .stRadio > div[role="radiogroup"] label:has(input:checked) {
    background: linear-gradient(90deg, rgba(99,102,241,0.32), rgba(139,92,246,0.22));
    border-color: rgba(139, 92, 246, 0.55);
    color: #FFFFFF !important;
    font-weight: 600;
}

/* Header & Stepper */
.fw-logo {
    display: flex; align-items: center; gap: .65rem;
    font-family: 'Plus Jakarta Sans', sans-serif; font-weight: 800; font-size: 1.75rem; color: #FFFFFF;
}
.fw-logo .mark {
    width: 36px; height: 36px; border-radius: 10px;
    background: linear-gradient(135deg, #6366F1, #8B5CF6);
    display: inline-flex; align-items: center; justify-content: center;
    box-shadow: 0 4px 18px rgba(99, 102, 241, 0.4);
}
.fw-logo .mark i { width: 11px; height: 11px; border-radius: 50%; background: #fff; display: block; }
.fw-tag { color: var(--muted); margin: .25rem 0 1rem 0; font-size: .94rem; }

.stepper { display: flex; gap: 8px; margin: .4rem 0 1.4rem 0; flex-wrap: wrap; }
.step {
    flex: 1 1 120px; display: flex; align-items: center; gap: .55rem;
    padding: .58rem .8rem; border-radius: 10px;
    border: 1px solid var(--line); background: var(--card); font-size: .85rem; color: var(--muted);
}
.step .mark {
    width: 22px; height: 22px; border-radius: 50%;
    display: inline-flex; align-items: center; justify-content: center;
    font-size: .74rem; font-weight: 700; background: rgba(148,163,184,0.16); color: var(--muted);
}
.step.done { background: rgba(16, 185, 129, 0.12); border-color: rgba(16, 185, 129, 0.35); color: #A7F3D0; }
.step.done .mark { background: var(--ok); color: #052E16; }
.step.now {
    background: linear-gradient(90deg, rgba(99,102,241,0.3), rgba(139,92,246,0.22));
    border-color: rgba(139, 92, 246, 0.6); color: #FFFFFF; font-weight: 600;
}
.step.now .mark { background: var(--accent); color: #fff; }

/* Hero & Stat Cards */
.hero {
    background: linear-gradient(135deg, rgba(99,102,241,0.22) 0%, rgba(139,92,246,0.16) 55%, rgba(19,27,46,0.95) 100%);
    border: 1px solid rgba(139, 92, 246, 0.35);
    border-radius: 16px; padding: 1.4rem 1.6rem; margin-bottom: 1.2rem;
    display: flex; justify-content: space-between; align-items: center; gap: 1.5rem; flex-wrap: wrap;
}
.hero-flow { display: flex; align-items: center; gap: .6rem; flex-wrap: wrap; }
.flow-pill {
    padding: .4rem .85rem; border-radius: 999px; font-size: .82rem; font-weight: 600;
    background: rgba(15, 23, 42, 0.7); border: 1px solid rgba(148,163,184,0.25); color: #E2E8F0;
}
.stat-card {
    background: linear-gradient(180deg, var(--card-2) 0%, var(--card) 100%);
    border: 1px solid var(--line); border-radius: 14px; padding: 1rem 1.15rem;
}
.stat-label { font-size: .78rem; color: var(--muted); text-transform: uppercase; letter-spacing: .04em; }
.stat-val { font-size: 1.85rem; font-weight: 800; color: #FFFFFF; margin-top: .2rem; font-family: 'Plus Jakarta Sans', sans-serif; }

.panel, .fw-card {
    background: var(--card); border: 1px solid var(--line); border-radius: 12px;
    padding: 1rem 1.2rem; margin-bottom: .85rem;
}
.sb-card {
    background: rgba(19, 27, 46, 0.9); border: 1px solid var(--line);
    border-radius: 10px; padding: .7rem .85rem; margin: .6rem 0; font-size: .84rem;
}
.sb-card-title { font-size: .7rem; text-transform: uppercase; letter-spacing: .06em; color: var(--muted); font-weight: 600; margin-bottom: .25rem; }

/* Chips & Badges */
.chip {
    display: inline-block; padding: .2rem .62rem; border-radius: 999px; font-size: .76rem;
    margin: 0 .3rem .3rem 0; background: rgba(99, 102, 241, 0.16); color: #C7D2FE; border: 1px solid rgba(99,102,241,0.32);
}
.chip.ok { background: rgba(16, 185, 129, 0.16); color: #6EE7B7; border-color: rgba(16,185,129,0.34); }
.chip.warn { background: rgba(245, 158, 11, 0.16); color: #FCD34D; border-color: rgba(245,158,11,0.35); }
.chip.blue { background: rgba(59, 130, 246, 0.16); color: #93C5FD; border-color: rgba(59,130,246,0.35); }
.chip.off { background: rgba(239, 68, 68, 0.16); color: #FCA5A5; border-color: rgba(239,68,68,0.35); }

.api-badge { display: inline-block; padding: .18rem .55rem; border-radius: 6px; font-size: .78rem; font-weight: 600; margin-right: .4rem; }
.api-gemini { background: rgba(59, 130, 246, 0.2); color: #93C5FD; border: 1px solid rgba(59,130,246,0.4); }
.api-olostep { background: rgba(16, 185, 129, 0.2); color: #6EE7B7; border: 1px solid rgba(16,185,129,0.4); }
.api-stage { background: rgba(139, 92, 246, 0.22); color: #DDD6FE; border: 1px solid rgba(139,92,246,0.45); }

/* Job Cards */
.job-card {
    background: var(--card); border: 1px solid var(--line); border-radius: 14px;
    padding: 1.05rem 1.25rem; margin-bottom: .85rem; transition: border-color .18s ease, transform .18s ease;
}
.job-card:hover { border-color: rgba(139, 92, 246, 0.6); transform: translateY(-1px); }
.avatar {
    width: 42px; height: 42px; border-radius: 11px; flex-shrink: 0;
    background: linear-gradient(135deg, #6366F1, #8B5CF6);
    display: inline-flex; align-items: center; justify-content: center;
    font-weight: 800; font-size: 1.05rem; color: #fff;
}
.job-title { font-size: 1.08rem; font-weight: 700; color: #FFFFFF; margin-bottom: .15rem; }
.job-sub { color: var(--muted); font-size: .86rem; margin-bottom: .45rem; }
.apply-btn {
    display: inline-block; padding: .45rem .95rem; border-radius: 9px;
    background: linear-gradient(90deg, #6366F1, #8B5CF6); color: #FFFFFF !important;
    text-decoration: none; font-size: .84rem; font-weight: 600;
}
.apply-btn:hover { opacity: 0.92; }

.empty-box {
    text-align: center; padding: 2.2rem 1.5rem; border-radius: 14px;
    border: 1px dashed rgba(148,163,184,0.3); background: rgba(19,27,46,0.5); margin: 1rem 0;
}
.rec-dot { display: inline-block; width: 10px; height: 10px; border-radius: 50%; background: var(--err); margin-right: .5rem; animation: pulse 1.3s infinite; }
@keyframes pulse { 0%{opacity:1} 50%{opacity:.25} 100%{opacity:1} }

div[data-testid="stMetric"] {
    background: var(--card); border: 1px solid var(--line); border-radius: 12px; padding: .85rem 1rem;
}
div[data-testid="stMetricLabel"] { color: var(--muted) !important; }
div[data-testid="stMetricValue"] { color: #FFFFFF !important; }
.stButton > button[kind="primary"],
div[data-testid="stDownloadButton"] > button {
    background: linear-gradient(90deg, #6366F1, #8B5CF6) !important;
    border: 1px solid rgba(139, 92, 246, 0.5) !important;
    color: #FFFFFF !important;
    border-radius: 9px !important;
    font-weight: 600 !important;
}
.stButton > button[kind="primary"]:hover,
div[data-testid="stDownloadButton"] > button:hover {
    opacity: 0.92 !important;
    color: #FFFFFF !important;
}
.stButton > button[kind="secondary"] {
    border-radius: 9px; border: 1px solid var(--line); color: var(--ink); background: var(--card);
}
.stButton > button[kind="secondary"]:hover { border-color: var(--accent); color: #fff; }

/* Consistent Dark Inputs, Dropdowns, Expanders & Containers */
div[data-baseweb="input"] > div,
div[data-baseweb="textarea"] > div,
div[data-baseweb="select"] > div,
div[data-testid="stNumberInput"] > div > div {
    background-color: #131B2E !important;
    border-color: rgba(148, 163, 184, 0.22) !important;
    color: #F1F5F9 !important;
    border-radius: 9px !important;
}
div[data-baseweb="input"] input,
div[data-baseweb="textarea"] textarea,
div[data-baseweb="select"] span {
    color: #F1F5F9 !important;
}
ul[data-baseweb="menu"],
div[data-baseweb="popover"] > div {
    background-color: #131B2E !important;
    border: 1px solid rgba(148, 163, 184, 0.22) !important;
    color: #F1F5F9 !important;
}
div[data-testid="stExpander"],
div[data-testid="stStatusWidget"] {
    background-color: #131B2E !important;
    border: 1px solid var(--line) !important;
    border-radius: 12px !important;
}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

# ---------------- session state ----------------
ss = st.session_state
ss.setdefault("nav", "Dashboard")
ss.setdefault("observer", None)
ss.setdefault("demo_path", None)
ss.setdefault("draft", None)
ss.setdefault("workflow_id", None)
ss.setdefault("run", None)
ss.setdefault("demo_name_hint", "")
ss.setdefault("demo_goal_hint", "")
ss.setdefault("browser_mode", "persistent")
ss.setdefault("cdp_port", 9222)
ss.setdefault("login_proc", None)

if ss.get("_goto"):
    ss["nav"] = ss.pop("_goto")


def _s(value):
    return "" if value is None or (isinstance(value, float) and value != value) else str(value).strip()


def go(page):
    ss["_goto"] = page
    st.rerun()


def observer_running():
    ob = ss.observer
    return bool(ob and ob["proc"].poll() is None)


def current_stage():
    if ss.run:
        return 5
    if ss.workflow_id:
        return 3
    if ss.draft:
        return 2
    if ss.demo_path:
        return 1
    return 0


def stepper(cur):
    items = []
    for i, name in enumerate(STAGES):
        cls = "done" if i < cur else "now" if i == cur else "next"
        mark = "✓" if i < cur else str(i + 1)
        items.append(f'<div class="step {cls}"><span class="mark">{mark}</span><span>{name}</span></div>')
    st.markdown(f'<div class="stepper">{"".join(items)}</div>', unsafe_allow_html=True)


def header():
    st.markdown(
        '<div class="fw-logo"><span class="mark"><i></i></span>FlowWork AI</div>'
        '<div class="fw-tag">Show it once. FlowWork observes your search & extraction demonstration, learns a reusable search recipe, '
        'and executes it across new websites with live structured results.</div>',
        unsafe_allow_html=True,
    )
    stepper(current_stage())


def system_status():
    return [
        ("Gemini API", bool(config.GEMINI_API_KEY)),
        ("Olostep API", bool(config.OLOSTEP_API_KEY)),
        ("Playwright", importlib.util.find_spec("playwright") is not None),
        (f"{len(store.list_workflows())} Workflows", len(store.list_workflows()) > 0),
    ]


def status_chips():
    html_chips = "".join(
        f'<span class="chip {"ok" if ok else "off"}">{"●" if ok else "○"} {label}</span>'
        for label, ok in system_status()
    )
    st.markdown(html_chips, unsafe_allow_html=True)


# ---------------- sidebar ----------------
with st.sidebar:
    st.markdown(
        '<div class="fw-logo" style="font-size:1.35rem"><span class="mark" style="width:28px;height:28px">'
        '<i style="width:9px;height:9px"></i></span>FlowWork</div>'
        '<div style="color:var(--muted);font-size:.8rem;margin:.15rem 0 .9rem 0">Autonomous Workflow Agent</div>',
        unsafe_allow_html=True,
    )
    st.radio("Navigation", PAGES, key="nav", label_visibility="collapsed", format_func=lambda p: NAV_LABELS.get(p, p))

    wfs_all = store.list_workflows()
    active_wf = ss.draft or (store.load_workflow(ss.workflow_id) if ss.workflow_id and any(w["id"] == ss.workflow_id for w in wfs_all) else None)
    if active_wf:
        recipe = active_wf.get("search_recipe") or {}
        st.markdown(
            f'<div class="sb-card"><div class="sb-card-title">Active workflow</div>'
            f'<b>{html.escape(active_wf["workflow_name"])}</b><br>'
            f'<span style="color:var(--muted)">{len(active_wf["fields"])} fields · {html.escape(recipe.get("domain") or "auto-discover")}</span></div>',
            unsafe_allow_html=True,
        )

    st.divider()
    st.caption("Agent Connections")
    status_chips()
    missing = config.missing_keys()
    if missing:
        st.warning("Missing in .env: " + ", ".join(missing))

header()
page = ss.nav


# ---------------- pages ----------------
def page_dashboard():
    wfs = store.list_workflows()
    runs = store.list_runs()
    ok_runs = sum(1 for r in runs if r.get("status") == "Success")
    fail_runs = sum(1 for r in runs if r.get("status") == "Failed")
    total_items = sum(r.get("results", 0) for r in runs)

    st.markdown(
        '<div class="hero">'
        '<div><h2 style="margin:0 0 .35rem 0">Teach once. Search & extract everywhere.</h2>'
        '<p style="color:#CBD5E1;margin:0;max-width:60ch">Demonstrate a job search in a real browser. '
        'FlowWork learns both <b>how to search</b> and <b>what to extract</b>, then runs across new websites automatically.</p></div>'
        '<div class="hero-flow">'
        '<span class="flow-pill">1. 🎬 Record</span> → '
        '<span class="flow-pill">2. 🧠 Learn Recipe</span> → '
        '<span class="flow-pill">3. ⚡ Run Anywhere</span>'
        '</div></div>',
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns(4)
    for col, icon, label, val in [
        (c1, "📂", "Workflows Recorded", len(wfs)),
        (c2, "✅", "Successful Runs", ok_runs),
        (c3, "⚠️", "Failed Runs", fail_runs),
        (c4, "📊", "Results Extracted", total_items),
    ]:
        with col:
            st.markdown(
                f'<div class="stat-card"><div class="stat-label">{icon} {label}</div>'
                f'<div class="stat-val">{val}</div></div>',
                unsafe_allow_html=True,
            )

    st.write("")
    qa1, qa2 = st.columns(2)
    with qa1:
        if st.button("🎬  Record New Workflow", type="primary", use_container_width=True):
            go("Demonstrate")
    with qa2:
        if st.button("⚡  Execute Workflow", use_container_width=True):
            go("Run")

    st.markdown("### Saved Workflows")
    if not wfs:
        st.markdown(
            '<div class="empty-box"><div style="font-size:2rem">🎬</div>'
            '<h4>No workflows recorded yet</h4>'
            '<p style="color:var(--muted)">Click <b>Record New Workflow</b> to demonstrate a search & extraction task.</p></div>',
            unsafe_allow_html=True,
        )
    else:
        cols = st.columns(2)
        for idx, wf in enumerate(wfs[:4]):
            with cols[idx % 2]:
                with st.container(border=True):
                    st.markdown(f"**{wf['workflow_name']}**")
                    st.caption(wf["objective"])
                    st.markdown("".join(f'<span class="chip">{html.escape(f["label"])}</span>' for f in wf["fields"]), unsafe_allow_html=True)
                    if st.button("⚡ Run this workflow", key=f"dash_run_{wf['id']}"):
                        ss.workflow_id = wf["id"]
                        go("Run")

    st.markdown("### Recent Workflow Activity")
    if runs:
        st.dataframe(pd.DataFrame(runs[:6])[["run_id", "workflow", "websites", "results", "status", "duration", "created_at"]], hide_index=True, use_container_width=True)
    else:
        st.caption("No executions yet.")


@st.fragment(run_every=2)
def live_counter():
    ob = ss.observer
    if not ob:
        return
    try:
        events = load_demonstration(ob["demo_path"])["events"]
    except (OSError, ValueError, KeyError):
        events = []
    s = demo_stats(events)
    a, b, c, d = st.columns(4)
    a.metric("Pages opened", s["pages"])
    b.metric("Search inputs", s.get("inputs", 0))
    c.metric("Clicks", s["clicks"])
    d.metric("Highlights", s["highlights"])


def start_demo(start_url):
    demo_id = make_id("demo")
    demo_path = config.DEMO_DIR / f"{demo_id}.json"
    stop_file = config.DEMO_DIR / f"{demo_id}.stop"
    log_path = config.DEMO_DIR / f"{demo_id}.log"
    cmd = [
        sys.executable, "-m", "observation.browser_observer",
        "--out", str(demo_path),
        "--stop-file", str(stop_file),
        "--mode", ss.browser_mode,
        "--cdp-port", str(int(ss.cdp_port)),
    ]
    if start_url:
        cmd += ["--start-url", start_url]
    log = open(log_path, "w")
    proc = subprocess.Popen(cmd, cwd=str(config.BASE_DIR), stdout=log, stderr=subprocess.STDOUT)
    ss.observer = {"proc": proc, "demo_path": demo_path, "stop_file": stop_file, "log_path": log_path}
    ss.demo_path = None
    time.sleep(1.5)


def stop_demo():
    ob = ss.observer
    ob["stop_file"].write_text("stop")
    try:
        ob["proc"].wait(timeout=25)
    except subprocess.TimeoutExpired:
        ob["proc"].terminate()
    if ob["demo_path"].exists():
        ss.demo_path = str(ob["demo_path"])
    ss.observer = None


def page_demonstrate():
    st.subheader("Step 1 · Record Workflow Demonstration")
    if ss.observer and not observer_running():
        ob = ss.observer
        if ob["demo_path"].exists() and ob["proc"].returncode == 0:
            ss.demo_path = str(ob["demo_path"])
            st.success("Browser closed. Demonstration saved.")
        else:
            tail = ob["log_path"].read_text()[-600:] if ob["log_path"].exists() else ""
            st.error("The browser could not start or stopped unexpectedly.\n\n" + tail)
        ss.observer = None

    if observer_running():
        st.markdown(
            '<div class="panel"><span class="rec-dot"></span><b>Recording live browser session.</b> '
            "Search for a role (e.g. <i>Python Developer</i>), optionally filter by location, open a result, and "
            "<b>highlight</b> the fields you want (title, company, salary, experience, location). Click Stop when done.</div>",
            unsafe_allow_html=True,
        )
        live_counter()
        if st.button("⏹ Stop demonstration", type="primary"):
            with st.spinner("Saving demonstration…"):
                stop_demo()
            st.rerun()
        return

    c1, c2 = st.columns(2)
    with c1:
        ss.demo_name_hint = st.text_input("Workflow name", value=ss.demo_name_hint, placeholder="e.g. Python Developer Job Search")
    with c2:
        start_url = st.text_input("Start website (optional)", placeholder="https://unstop.com/jobs")
    ss.demo_goal_hint = st.text_input("What do you want to accomplish?", value=ss.demo_goal_hint, placeholder="e.g. Search Python Developer jobs and extract title, company, salary, experience, location")
    st.caption("FlowWork records navigation, search inputs (never passwords), GET form submits, clicks, and highlighted text.")

    if st.button("🎬 Start demonstration", type="primary"):
        if start_url and not parse_urls(start_url)[0]:
            st.error("That start page is not a valid web address.")
        else:
            start_url = parse_urls(start_url)[0][0] if start_url else None
            start_demo(start_url)
            st.rerun()

    demos = store.list_demonstrations()
    if demos:
        labels = {d["path"]: f'{d["name"]}  ·  {d["events"]} events' for d in demos}
        default = [d["path"] for d in demos].index(ss.demo_path) if ss.demo_path in labels else 0
        ss.demo_path = st.selectbox("Captured demonstration", list(labels), index=default, format_func=labels.get)

    if ss.demo_path and Path(ss.demo_path).exists():
        demo = load_demonstration(ss.demo_path)
        events = demo["events"]
        s = demo_stats(events)
        st.markdown("### Captured Actions")
        a, b, c, d = st.columns(4)
        a.metric("Pages opened", s["pages"])
        b.metric("Search inputs", s.get("inputs", 0))
        c.metric("Clicks", s["clicks"])
        d.metric("Highlights", s["highlights"])
        shown = [r for r in event_rows(events) if r["Action"] != "Read page"]
        if shown:
            st.dataframe(pd.DataFrame(shown), hide_index=True, use_container_width=True)
        if s["highlights"] == 0:
            st.warning("No highlighted text was captured. Highlight the values you care about for best results.")
        if st.button("✨ Learn workflow & search recipe", type="primary"):
            try:
                with st.status("Understanding demonstration…", expanded=True) as learn_status:
                    def on_learn_status(api, reason):
                        st.markdown(f'<span class="api-badge api-gemini">✨ {api}</span> is being used — {html.escape(reason)}', unsafe_allow_html=True)
                    ss.draft = learn_workflow(
                        ss.demo_path,
                        status_cb=on_learn_status,
                        user_name=ss.demo_name_hint,
                        user_goal=ss.demo_goal_hint,
                    )
                    learn_status.update(label="Structured workflow & search recipe generated!", state="complete")
            except (LearningError, LLMError) as exc:
                st.error(str(exc))
            else:
                ss.workflow_id = None
                go("Review")


def page_workflows():
    st.subheader("My Saved Workflows")
    wfs = store.list_workflows()
    if not wfs:
        st.markdown(
            '<div class="empty-box"><div style="font-size:2rem">📂</div>'
            '<h4>No saved workflows</h4>'
            '<p style="color:var(--muted)">Record a demonstration first to build your reusable workflow library.</p></div>',
            unsafe_allow_html=True,
        )
        if st.button("Record New Workflow", type="primary"):
            go("Demonstrate")
        return
    cols = st.columns(2)
    for idx, wf in enumerate(wfs):
        with cols[idx % 2]:
            with st.container(border=True):
                st.markdown(f"#### {wf['workflow_name']}")
                st.caption(wf["objective"])
                recipe = wf.get("search_recipe") or {}
                if recipe.get("search_url_template"):
                    st.caption(f"🔎 Recipe: `{recipe['search_url_template']}`")
                st.markdown("".join(f'<span class="chip">{html.escape(f["label"])}</span>' for f in wf["fields"]), unsafe_allow_html=True)
                b1, b2 = st.columns(2)
                with b1:
                    if st.button("⚡ Execute", key=f"wf_run_{wf['id']}", type="primary", use_container_width=True):
                        ss.workflow_id = wf["id"]
                        go("Run")
                with b2:
                    if st.button("🗑 Delete", key=f"wf_del_{wf['id']}", use_container_width=True):
                        store.delete_workflow(wf["id"])
                        if ss.workflow_id == wf["id"]:
                            ss.workflow_id = None
                        st.rerun()


def page_review():
    st.subheader("Step 2 · Review Learned Workflow & Search Recipe")
    d = ss.draft
    if not d:
        st.info("No draft workflow to review. Record a demonstration first.")
        if st.button("Go to Record Workflow"):
            go("Demonstrate")
        return
    key = d["created_at"]
    summary = d["demonstration_summary"]
    recipe = normalize_search_recipe(d.get("search_recipe"))

    left, right = st.columns(2)
    with left:
        st.markdown("**Observed Steps**")
        for step in summary["what_user_did"]:
            st.write("• " + step)
    with right:
        st.markdown("**Inferred Objective**")
        st.write(summary["why"] or "—")

    name = st.text_input("Workflow name", d["workflow_name"], key=f"name_{key}")
    objective = st.text_input("Objective", d["objective"], key=f"obj_{key}")

    with st.expander("🔎 Search Recipe (how FlowWork searches on the demonstrated site)", expanded=True):
        rc1, rc2 = st.columns(2)
        with rc1:
            rec_domain = st.text_input("Demonstrated domain", recipe["domain"], key=f"rdom_{key}", placeholder="e.g. unstop.com")
            rec_query = st.text_input("Default role / query", recipe["params"]["query"], key=f"rq_{key}", placeholder="e.g. Python Developer")
        with rc2:
            rec_tpl = st.text_input("Search URL template", recipe["search_url_template"], key=f"rtpl_{key}", placeholder="https://site.com/jobs?q={query}&l={location}")
            rec_loc = st.text_input("Default location", recipe["params"]["location"], key=f"rloc_{key}", placeholder="e.g. Remote")
        rec_steps = st.text_area("UI fallback steps (one per line)", "\n".join(recipe["ui_steps"]), height=75, key=f"rsteps_{key}")
        rec_hints = st.text_input("Result card hints", recipe["result_card_hints"], key=f"rhints_{key}")

    st.markdown("**Fields to Extract** (edit, add, or remove rows)")
    df = pd.DataFrame([{**f, "synonyms": ", ".join(f["synonyms"]), "examples_seen": ", ".join(f["examples_seen"])} for f in d["fields"]])
    edited = st.data_editor(
        df[["label", "name", "type", "required", "description", "synonyms", "examples_seen"]],
        num_rows="dynamic", key=f"fields_{key}", use_container_width=True,
        column_config={"type": st.column_config.SelectboxColumn("type", options=FIELD_TYPES, required=True),
                       "required": st.column_config.CheckboxColumn("required")},
    )
    c_r, c_v = st.columns(2)
    with c_r:
        rules = st.text_area("Reusable Rules (one per line)", "\n".join(d["rules"]), height=120, key=f"rules_{key}")
    with c_v:
        verification = st.text_area("Verification Checks (one per line)", "\n".join(d["verification"]), height=120, key=f"ver_{key}")

    clar = ""
    if d["uncertainties"]:
        st.markdown("**Open Questions**")
        for u in d["uncertainties"]:
            st.write("• " + u)
        clar = st.text_area("Clarifications (optional)", key=f"clar_{key}")

    if st.button("💾 Approve & Save Workflow", type="primary"):
        fields = []
        for _, r in edited.iterrows():
            label, fname = _s(r.get("label")), _s(r.get("name"))
            if not (label or fname):
                continue
            fields.append({"name": fname or label, "label": label or fname, "type": _s(r.get("type")) or "text",
                           "required": bool(r.get("required")) if _s(r.get("required")) else True,
                           "description": _s(r.get("description")), "synonyms": _s(r.get("synonyms")),
                           "examples_seen": _s(r.get("examples_seen"))})
        updated_recipe = normalize_search_recipe({
            "domain": rec_domain,
            "search_url_template": rec_tpl,
            "params": {"query": rec_query, "location": rec_loc},
            "ui_steps": [s.strip() for s in rec_steps.splitlines() if s.strip()],
            "result_card_hints": rec_hints,
        })
        try:
            wf = normalize_workflow({
                **d,
                "workflow_name": name,
                "objective": objective,
                "search_recipe": updated_recipe,
                "fields": fields,
                "rules": rules,
                "verification": verification,
                "clarifications": clar,
            })
            wf["rules"] = [r.strip() for r in rules.splitlines() if r.strip()]
            wf["verification"] = [r.strip() for r in verification.splitlines() if r.strip()]
        except ValueError as exc:
            st.error(str(exc))
            return
        ss.workflow_id = store.save_workflow(wf)
        ss.draft = None
        go("Run")


def page_run():
    st.subheader("Step 3 · Execute Workflow Across Websites")
    wfs = store.list_workflows()
    if not wfs:
        st.info("You have no saved workflows yet.")
        if st.button("Record New Workflow", type="primary"):
            go("Demonstrate")
        return
    ids = [w["id"] for w in wfs]
    idx = ids.index(ss.workflow_id) if ss.workflow_id in ids else 0
    wf_id = st.selectbox("Select Workflow", ids, index=idx, format_func=lambda i: next(w["workflow_name"] for w in wfs if w["id"] == i))
    wf = store.load_workflow(wf_id)
    recipe = wf.get("search_recipe") or {}
    default_role = (recipe.get("params") or {}).get("query") or "Python Developer"
    default_loc = (recipe.get("params") or {}).get("location") or "Any location"

    st.markdown("".join(f'<span class="chip">{html.escape(f["label"])}</span>' for f in wf["fields"]), unsafe_allow_html=True)

    # Search bar style layout
    with st.container(border=True):
        p1, p2, p3, p4 = st.columns([2.2, 1.5, 1.3, 1])
        with p1:
            filter_query = st.text_input("Job Role / Search Query", value=default_role, placeholder="e.g. Python Developer")
        with p2:
            location = st.text_input("Location Filter", value=default_loc, placeholder="e.g. Nagpur, Remote, Any location")
        with p3:
            experience = st.selectbox("Experience", ["Any experience", "Fresher", "0-2 years", "Experienced"])
        with p4:
            max_results = st.number_input("Results / site", min_value=1, max_value=25, value=10)

    w1, w2 = st.columns([1.2, 1])
    with w1:
        selected_presets = st.multiselect(
            "Select target websites",
            PRESET_JOB_SITES,
            default=["https://www.python.org/jobs/", "https://internshala.com/jobs/"],
        )
    with w2:
        custom_urls = st.text_area(
            "Additional or custom website URLs (one per line)",
            height=90,
            placeholder="https://weworkremotely.com/remote-python-jobs",
        )
    o1, o2 = st.columns(2)
    with o1:
        followup = st.checkbox("Use Olostep link discovery if a page has no listings", value=config.ENABLE_FOLLOWUP)
    with o2:
        use_local_browser = st.checkbox(
            "Scrape with my logged-in browser (local Playwright)",
            value=False,
            help="Use your persistent FlowWork Chrome profile instead of Olostep for sites that require login.",
        )

    if st.button("⚡ Execute Workflow Across Websites", type="primary", use_container_width=True):
        combined_raw = "\n".join(selected_presets) + "\n" + (custom_urls or "")
        valid, invalid = parse_urls(combined_raw)
        if invalid:
            st.warning("Skipped invalid addresses: " + ", ".join(invalid))
        if not valid:
            st.error("Select or enter at least one valid website URL.")
            return
        missing = [k for k in config.missing_keys() if not (use_local_browser and k == "OLOSTEP_API_KEY")]
        if missing:
            st.error("Missing settings in .env: " + ", ".join(missing))
            return

        t0 = time.time()
        bar = st.progress(0.0)
        with st.status("Initializing workflow execution…", expanded=True) as status:
            st.write(f"🎯 Objective: {wf['objective']}")
            st.write(f"🔎 Role: **{filter_query}** · Location: **{location}** · Experience: **{experience}** · Target: **{int(max_results)}/site**")

            def on_api_status(api, reason):
                if "Gemini" in api:
                    cls, icon = "api-gemini", "✨"
                elif "Olostep" in api:
                    cls, icon = "api-olostep", "🌐"
                else:
                    cls, icon = "api-stage", "⚡"
                st.markdown(f'<span class="api-badge {cls}">{icon} {html.escape(api)}</span> {html.escape(reason)}', unsafe_allow_html=True)

            try:
                executor = WorkflowExecutor(
                    wf,
                    llm=get_llm(),
                    followup=followup,
                    status_cb=on_api_status,
                    use_local_browser=use_local_browser,
                )
            except (LLMError, OlostepError) as exc:
                st.error(str(exc))
                return

            def progress(i, n, url, phase):
                bar.progress(min(1.0, (i + (0.5 if phase == "starting" else 0)) / n))
                if phase == "starting":
                    st.markdown(f"--- \n**Site {i + 1}/{n}:** `{url}`")
                else:
                    st.caption(f"✓ Completed `{url}`")

            records = executor.run(
                valid,
                progress_cb=progress,
                max_results=int(max_results),
                filter_query=filter_query,
                location=location,
                experience=experience,
            )
            rows = [validate_record(r, wf) for r in records]
            duration_sec = round(time.time() - t0, 2)
            status.update(label=f"Workflow completed in {duration_sec}s — {len(rows)} result(s) retrieved.", state="complete")

        run = {
            "created_at": now_iso(),
            "duration_sec": duration_sec,
            "params": {"role": filter_query, "location": location, "experience": experience, "max_results": int(max_results)},
            "workflow": wf,
            "rows": rows,
        }
        run["run_id"] = store.save_run(run)
        ss.run = run
        go("Results")


def _field_or_meta(row, wf, keywords, meta_key, fallback="Not Available"):
    meta = row.get("meta") or {}
    if meta.get(meta_key):
        return meta[meta_key]
    for f in wf.get("fields", []):
        low = (f["name"] + " " + f["label"]).lower()
        if any(k in low for k in keywords):
            val = row["fields"].get(f["name"], {}).get("value", "")
            if val and val != NOT_FOUND:
                return val
    return fallback


def page_results():
    st.subheader("Step 4 · Unified Results Dashboard")
    run = ss.run
    if not run:
        st.markdown(
            '<div class="empty-box"><div style="font-size:2rem">📊</div>'
            '<h4>No execution results yet</h4>'
            '<p style="color:var(--muted)">Run a workflow to see extracted listings, search URLs, and verification checks.</p></div>',
            unsafe_allow_html=True,
        )
        return
    wf, raw_rows = run["workflow"], run["rows"]
    required = [f["name"] for f in wf["fields"] if f["required"]]

    # Show search URLs used per site
    search_urls = sorted({(r.get("source_site") or r["url"], r.get("search_url") or r["url"]) for r in raw_rows})
    if search_urls:
        with st.expander("🔗 Final Search URLs used per website (click to verify)"):
            for site, s_url in search_urls:
                st.markdown(f"- **{site}**: [{s_url}]({s_url})")

    dedup = st.checkbox("Remove duplicate listings", value=True)
    rows = deduplicate_rows(raw_rows, wf) if dedup else raw_rows

    s = summarize(rows)
    a, b, c, d = st.columns(4)
    a.metric("Total Results", s["total"])
    b.metric("Complete", s["ok"])
    c.metric("Need Review / Errors", s["needs_review"] + s["error"])
    d.metric("Conflicts", s["conflict"])

    sites = sorted({r.get("source_site") or r["url"] for r in rows})
    f1, f2, f3, f4 = st.columns([2, 1.5, 1.3, 1.2])
    with f1:
        q = st.text_input("Search within results", placeholder="Filter by title, company, skill…")
    with f2:
        site_filter = st.multiselect("Source Website", sites, default=sites)
    with f3:
        loc_filter = st.text_input("Filter by Location", placeholder="e.g. Nagpur, Remote")
    with f4:
        sort_by = st.selectbox("Sort by", ["Default", "Match Score", "Title A–Z", "Source Website"])

    filtered = []
    for r in rows:
        site = r.get("source_site") or r["url"]
        if site_filter and site not in site_filter:
            continue
        blob = " ".join([r["url"], site, str(r.get("meta") or "")] + [f["value"] for f in r["fields"].values()]).lower()
        if q.strip() and q.strip().lower() not in blob:
            continue
        if loc_filter.strip():
            loc_val = _field_or_meta(r, wf, ("location", "city"), "location", "")
            if loc_filter.strip().lower() not in (loc_val + " " + blob).lower():
                continue
        filtered.append(r)

    if sort_by == "Match Score":
        filtered = sorted(filtered, key=lambda r: r.get("match_score", 0), reverse=True)
    elif sort_by == "Source Website":
        filtered = sorted(filtered, key=lambda r: (r.get("source_site") or r["url"]))
    elif sort_by == "Title A–Z" and wf["fields"]:
        first_key = wf["fields"][0]["name"]
        filtered = sorted(filtered, key=lambda r: r["fields"].get(first_key, {}).get("value", ""))

    df = to_dataframe(filtered, wf)
    t_col1, t_col2 = st.columns([3, 1])
    with t_col1:
        view_mode = st.radio("View", ["Cards", "Table"], horizontal=True)
    with t_col2:
        st.download_button(
            "⬇ Export CSV",
            df.to_csv(index=False).encode("utf-8-sig"),
            file_name=f"flowwork_{run['run_id']}.csv",
            mime="text/csv",
            use_container_width=True,
        )

    if view_mode == "Table":
        st.dataframe(df, hide_index=True, use_container_width=True, column_config={"Source": st.column_config.LinkColumn("Source", display_text=r"https?://([^/]+)")})
    else:
        for r in filtered:
            if r.get("error"):
                st.error(f"**{r.get('source_site') or r['url']}** — {r['error']}")
                continue
            title = _field_or_meta(r, wf, ("title", "role", "name", "event"), "job_title", r["url"])
            company = _field_or_meta(r, wf, ("company", "org"), "company_name")
            loc = _field_or_meta(r, wf, ("location", "city"), "location")
            exp = _field_or_meta(r, wf, ("eligib", "experience"), "experience")
            sal = _field_or_meta(r, wf, ("salary", "package", "stipend", "fee", "ctc"), "salary")
            posted = _field_or_meta(r, wf, ("posted", "date", "deadline"), "posted_date")
            desc = (r.get("meta") or {}).get("description") or r.get("notes") or "Not Available"
            site = r.get("source_site") or r["url"]
            initial = (company[0] if company and company != "Not Available" else site[0]).upper()
            score = r.get("match_score", 0)
            loc_chip = f'<span class="chip warn">📍 {html.escape(loc)} (unconfirmed)</span>' if r.get("location_uncertain") else f'<span class="chip blue">📍 {html.escape(loc)}</span>'

            st.markdown(
                f'<div class="job-card">'
                f'<div style="display:flex;justify-content:space-between;align-items:flex-start;gap:1rem;flex-wrap:wrap">'
                f'<div style="display:flex;gap:.85rem;align-items:flex-start">'
                f'<div class="avatar">{html.escape(initial)}</div>'
                f'<div><div class="job-title">{html.escape(title)}</div>'
                f'<div class="job-sub">🏢 {html.escape(company)} · 📅 {html.escape(posted)}</div>'
                f'<div>{loc_chip}'
                f'<span class="chip ok">💰 {html.escape(sal)}</span>'
                f'<span class="chip">💼 {html.escape(exp)}</span>'
                f'<span class="chip">{html.escape(site)}</span>'
                f'<span class="chip ok">Match {score}%</span></div>'
                f'</div></div>'
                f'<div><a class="apply-btn" href="{html.escape(r["url"])}" target="_blank">Apply Now ↗</a></div>'
                f'</div>'
                f'<div style="color:var(--muted);font-size:.86rem;margin-top:.55rem">{html.escape(desc[:260])}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

    conflicts = [(i, n, f) for i, r in enumerate(raw_rows) for n, f in r["fields"].items() if f["status"] == "conflict"]
    if conflicts:
        st.markdown("### Resolve Conflicts")
        st.caption("These pages showed multiple distinct values. Choose the right one.")
    for i, name, f in conflicts:
        with st.container(border=True):
            st.markdown(f"**{f['label']}** on {raw_rows[i]['url']}")
            choice = st.radio(
                "Which value is correct?",
                range(len(f["options"])),
                key=f"res_{run['run_id']}_{i}_{name}",
                format_func=lambda k, f=f: f"{f['options'][k]['value']}  —  “{f['options'][k]['evidence'][:110]}”  ({f['options'][k]['source']})",
            )
            if st.button("Use this value", key=f"apply_{run['run_id']}_{i}_{name}"):
                resolve_conflict(raw_rows[i], name, choice, required)
                store.save_run(run)
                st.rerun()

    st.markdown("### Verification & API Trace")
    for idx_r, r in enumerate(filtered):
        label_status = df.loc[idx_r, "Status"] if idx_r in df.index else r.get("status", "")
        with st.expander(f"{r['url']}  ·  {label_status}"):
            if r["error"]:
                st.error(r["error"])
                continue
            ev = [{"Field": f["label"], "Value": f["value"], "Status": f["status"], "Confidence": f["confidence"],
                   "Source": f["source"] or "—"} for f in r["fields"].values()]
            st.dataframe(pd.DataFrame(ev), hide_index=True, use_container_width=True)
            for f in r["fields"].values():
                for o in f["options"]:
                    st.caption(f"{f['label']}: “{o['value']}” — quote {'found' if o['evidence_verified'] else 'NOT found'} on page: “{o['evidence'][:160]}”")
            if r["followup_pages"]:
                st.caption("Follow-up pages read: " + ", ".join(r["followup_pages"]))
            st.caption("Trace: " + " → ".join(r["trace"]))


def page_history():
    st.subheader("Execution History")
    runs = store.list_runs()
    if not runs:
        st.info("No executions yet.")
        return
    st.dataframe(pd.DataFrame(runs)[["run_id", "workflow", "created_at", "websites", "results", "status", "duration"]], hide_index=True, use_container_width=True)
    pick = st.selectbox("Open a past run", [r["run_id"] for r in runs])
    if st.button("Open results", type="primary"):
        ss.run = store.load_run(pick)
        go("Results")


def page_settings():
    st.subheader("Settings & Browser Session")
    st.markdown("API keys are loaded securely from `.env` and never displayed in full.")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Gemini LLM")
        st.write("Status:", "✅ Connected" if config.GEMINI_API_KEY else "❌ Missing")
        st.write("Model:", f"`{config.GEMINI_MODEL}`")
    with c2:
        st.markdown("#### Olostep Web Engine")
        st.write("Status:", "✅ Connected" if config.OLOSTEP_API_KEY else "❌ Missing")
        st.write("Follow-up Link Discovery:", "Enabled" if config.ENABLE_FOLLOWUP else "Disabled")

    st.divider()
    st.markdown("### 🌐 Browser Session")
    pw_ok = importlib.util.find_spec("playwright") is not None
    prof_dir = config.BROWSER_PROFILE_DIR
    prof_exists = prof_dir.exists()
    st.write("Playwright:", "✅ Installed" if pw_ok else "❌ Not installed")
    st.write("Persistent Profile Path:", f"`{prof_dir}` — " + ("✅ Exists" if prof_exists else "○ Will be created on launch"))

    mode_options = {
        "persistent": "Persistent FlowWork profile",
        "cdp": "Attach to my running Chrome (CDP)",
    }
    chosen_mode = st.radio(
        "Browser mode for demonstrations",
        list(mode_options.keys()),
        index=0 if ss.browser_mode == "persistent" else 1,
        format_func=mode_options.get,
        horizontal=True,
    )
    ss.browser_mode = chosen_mode

    if chosen_mode == "cdp":
        ss.cdp_port = st.number_input("Chrome remote debugging port", min_value=1024, max_value=65535, value=int(ss.cdp_port))
        port = int(ss.cdp_port)
        with st.expander("How to start Chrome with remote debugging", expanded=True):
            st.caption("Close other Chrome windows using that debug profile, then run the command for your OS:")
            st.code(f'chrome.exe --remote-debugging-port={port} --user-data-dir="C:\\temp\\flowwork-chrome"', language="powershell")
            st.code(f'/Applications/Google\\ Chrome.app/Contents/MacOS/Google\\ Chrome --remote-debugging-port={port} --user-data-dir="/tmp/flowwork-chrome"', language="bash")
            st.code(f'google-chrome --remote-debugging-port={port} --user-data-dir="/tmp/flowwork-chrome"', language="bash")

    b1, b2 = st.columns(2)
    with b1:
        login_running = bool(ss.login_proc and ss.login_proc["proc"].poll() is None)
        if login_running:
            st.info("Login browser is open. Sign in to your sites, then close the browser window or click below.")
            if st.button("Close login browser", type="primary"):
                ss.login_proc["stop_file"].write_text("stop")
                try:
                    ss.login_proc["proc"].wait(timeout=15)
                except subprocess.TimeoutExpired:
                    ss.login_proc["proc"].terminate()
                ss.login_proc = None
                st.rerun()
        else:
            if st.button("🔑 Open browser to log in", type="primary", use_container_width=True):
                if observer_running():
                    st.error("A demonstration browser is already open. Stop it first.")
                else:
                    stop_file = config.DEMO_DIR / f"{make_id('login')}.stop"
                    log_path = config.DEMO_DIR / f"{make_id('login')}.log"
                    cmd = [
                        sys.executable, "-m", "observation.browser_observer",
                        "--stop-file", str(stop_file),
                        "--mode", "persistent",
                        "--login-only",
                    ]
                    log = open(log_path, "w")
                    proc = subprocess.Popen(cmd, cwd=str(config.BASE_DIR), stdout=log, stderr=subprocess.STDOUT)
                    ss.login_proc = {"proc": proc, "stop_file": stop_file, "log_path": log_path}
                    time.sleep(1.5)
                    st.rerun()

    with b2:
        confirm_clear = st.checkbox("Confirm clearing saved logins & cookies", key="confirm_clear_profile")
        if st.button("🗑 Clear saved browser session", disabled=not confirm_clear, use_container_width=True):
            if observer_running() or (ss.login_proc and ss.login_proc["proc"].poll() is None):
                st.error("Close any running FlowWork browser window before clearing the profile.")
            else:
                if prof_dir.exists():
                    shutil.rmtree(prof_dir, ignore_errors=True)
                prof_dir.mkdir(parents=True, exist_ok=True)
                st.success("Saved browser session cleared.")
                st.rerun()

    st.caption("To change API keys or model, edit `.env` in the FlowWork root folder and restart Streamlit.")


{
    "Dashboard": page_dashboard,
    "Demonstrate": page_demonstrate,
    "My Workflows": page_workflows,
    "Review": page_review,
    "Run": page_run,
    "Results": page_results,
    "History": page_history,
    "Settings": page_settings,
}[page]()
