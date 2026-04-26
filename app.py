from __future__ import annotations

import os
import time

import streamlit as st

from src.agent import build_agent, initial_state


APP_NAME = "ScholarLoop"
APP_TAGLINE = "An AI research agent that reads arXiv until it knows enough to write."


st.set_page_config(
    page_title=f"{APP_NAME} — agentic literature review",
    page_icon="🜲",
    layout="wide",
    initial_sidebar_state="expanded",
)


CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700&family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
}

.block-container {
    padding-top: 1.5rem;
    padding-bottom: 4rem;
    max-width: 1200px;
}

.sl-hero {
    margin: 0 0 2.5rem 0;
    padding: 2.5rem 2rem 2.25rem 2rem;
    border-radius: 18px;
    background: radial-gradient(ellipse at top left, rgba(167, 139, 250, 0.18), transparent 55%),
                radial-gradient(ellipse at bottom right, rgba(6, 182, 212, 0.14), transparent 55%),
                linear-gradient(180deg, #131826 0%, #0f1422 100%);
    border: 1px solid rgba(167, 139, 250, 0.18);
    position: relative;
    overflow: hidden;
}
.sl-hero::before {
    content: "";
    position: absolute;
    inset: 0;
    background-image:
        linear-gradient(rgba(167, 139, 250, 0.04) 1px, transparent 1px),
        linear-gradient(90deg, rgba(167, 139, 250, 0.04) 1px, transparent 1px);
    background-size: 28px 28px;
    pointer-events: none;
    mask-image: radial-gradient(ellipse at center, black 30%, transparent 80%);
}

.sl-brand {
    display: flex;
    align-items: center;
    gap: 0.65rem;
    font-family: 'Space Grotesk', sans-serif;
    font-weight: 700;
    font-size: 0.78rem;
    letter-spacing: 0.18em;
    text-transform: uppercase;
    color: #a78bfa;
    margin-bottom: 0.85rem;
    position: relative;
}
.sl-brand-dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: #a78bfa;
    box-shadow: 0 0 12px #a78bfa;
    animation: sl-pulse 2.4s ease-in-out infinite;
}
@keyframes sl-pulse {
    0%, 100% { opacity: 1; transform: scale(1); }
    50% { opacity: 0.4; transform: scale(0.7); }
}

.sl-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 3.25rem;
    font-weight: 700;
    line-height: 1.05;
    margin: 0 0 0.85rem 0;
    background: linear-gradient(135deg, #ffffff 0%, #c4b5fd 50%, #67e8f9 100%);
    -webkit-background-clip: text;
    background-clip: text;
    -webkit-text-fill-color: transparent;
    position: relative;
}

.sl-tagline {
    font-size: 1.08rem;
    color: #94a3b8;
    margin: 0 0 1.25rem 0;
    max-width: 640px;
    line-height: 1.55;
    position: relative;
}

.sl-pills {
    display: flex;
    flex-wrap: wrap;
    gap: 0.5rem;
    position: relative;
}
.sl-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    padding: 0.32rem 0.72rem;
    border-radius: 999px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    color: #cbd5e1;
    background: rgba(255, 255, 255, 0.04);
    border: 1px solid rgba(255, 255, 255, 0.08);
}
.sl-pill-accent {
    color: #a78bfa;
    border-color: rgba(167, 139, 250, 0.3);
    background: rgba(167, 139, 250, 0.08);
}

.sl-section-label {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.16em;
    text-transform: uppercase;
    color: #a78bfa;
    margin: 2rem 0 0.85rem 0;
    display: flex;
    align-items: center;
    gap: 0.6rem;
}
.sl-section-label::after {
    content: "";
    flex: 1;
    height: 1px;
    background: linear-gradient(90deg, rgba(167, 139, 250, 0.3), transparent);
}

.sl-input-card {
    background: linear-gradient(180deg, #131826 0%, #0f1422 100%);
    border: 1px solid rgba(255, 255, 255, 0.06);
    border-radius: 14px;
    padding: 1.5rem;
    margin-bottom: 1.5rem;
}

.stTextArea textarea, .stTextInput input {
    background: #0a0e1a !important;
    border: 1px solid rgba(255, 255, 255, 0.08) !important;
    border-radius: 10px !important;
    color: #e2e8f0 !important;
    font-family: 'Inter', sans-serif !important;
}
.stTextArea textarea:focus, .stTextInput input:focus {
    border-color: #a78bfa !important;
    box-shadow: 0 0 0 3px rgba(167, 139, 250, 0.15) !important;
}

.stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #a78bfa 0%, #06b6d4 100%) !important;
    border: none !important;
    color: #0a0e1a !important;
    font-weight: 600 !important;
    font-family: 'Space Grotesk', sans-serif !important;
    padding: 0.6rem 1.5rem !important;
    border-radius: 10px !important;
    box-shadow: 0 4px 20px rgba(167, 139, 250, 0.25) !important;
    transition: all 0.2s ease !important;
}
.stButton > button[kind="primary"]:hover {
    transform: translateY(-1px);
    box-shadow: 0 6px 24px rgba(167, 139, 250, 0.4) !important;
}
.stButton > button[kind="primary"]:disabled {
    background: #2a2f3e !important;
    color: #64748b !important;
    box-shadow: none !important;
}

.sl-stages {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 0.75rem;
    margin: 1.25rem 0 1.5rem 0;
}
.sl-stage {
    padding: 0.85rem 0.95rem;
    border-radius: 12px;
    background: #131826;
    border: 1px solid rgba(255, 255, 255, 0.06);
    position: relative;
    transition: all 0.3s ease;
}
.sl-stage-active {
    border-color: #a78bfa;
    background: linear-gradient(180deg, rgba(167, 139, 250, 0.12) 0%, #131826 100%);
    box-shadow: 0 0 24px rgba(167, 139, 250, 0.2);
}
.sl-stage-done {
    border-color: rgba(6, 182, 212, 0.4);
    background: linear-gradient(180deg, rgba(6, 182, 212, 0.06) 0%, #131826 100%);
}
.sl-stage-num {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.7rem;
    color: #64748b;
    margin-bottom: 0.25rem;
}
.sl-stage-name {
    font-family: 'Space Grotesk', sans-serif;
    font-weight: 600;
    font-size: 0.95rem;
    color: #e2e8f0;
}
.sl-stage-active .sl-stage-name { color: #a78bfa; }
.sl-stage-done .sl-stage-name { color: #06b6d4; }
.sl-stage-icon {
    position: absolute;
    top: 0.85rem;
    right: 0.95rem;
    font-size: 0.85rem;
}

.sl-paper-card {
    background: #131826;
    border: 1px solid rgba(255, 255, 255, 0.06);
    border-radius: 12px;
    padding: 1rem 1.15rem;
    margin-bottom: 0.65rem;
    transition: all 0.2s ease;
}
.sl-paper-card:hover {
    border-color: rgba(167, 139, 250, 0.3);
    transform: translateX(2px);
}
.sl-paper-meta {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    color: #64748b;
    margin-bottom: 0.35rem;
}
.sl-paper-title {
    font-weight: 600;
    color: #e2e8f0;
    margin-bottom: 0.35rem;
    line-height: 1.35;
}
.sl-paper-title a { color: inherit; text-decoration: none; }
.sl-paper-title a:hover { color: #a78bfa; }
.sl-paper-authors {
    font-size: 0.85rem;
    color: #94a3b8;
}

.sl-eval-card {
    background: #131826;
    border-left: 3px solid #a78bfa;
    border-radius: 8px;
    padding: 1rem 1.25rem;
    margin-bottom: 0.85rem;
}
.sl-eval-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 0.6rem;
}
.sl-eval-iter {
    font-family: 'Space Grotesk', sans-serif;
    font-weight: 700;
    color: #e2e8f0;
}
.sl-score {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.85rem;
    padding: 0.2rem 0.6rem;
    border-radius: 6px;
    font-weight: 600;
}
.sl-score-high { background: rgba(34, 197, 94, 0.15); color: #4ade80; }
.sl-score-mid { background: rgba(245, 158, 11, 0.15); color: #fbbf24; }
.sl-score-low { background: rgba(239, 68, 68, 0.15); color: #f87171; }
.sl-eval-reasoning {
    color: #cbd5e1;
    font-size: 0.92rem;
    line-height: 1.55;
    margin-bottom: 0.5rem;
}
.sl-eval-gap {
    color: #94a3b8;
    font-size: 0.85rem;
    margin-left: 1rem;
    padding-left: 0.5rem;
    border-left: 2px solid rgba(167, 139, 250, 0.3);
}

.sl-metric {
    background: linear-gradient(180deg, #131826 0%, #0f1422 100%);
    border: 1px solid rgba(255, 255, 255, 0.06);
    border-radius: 12px;
    padding: 1.1rem 1.25rem;
    text-align: left;
}
.sl-metric-label {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: #64748b;
    margin-bottom: 0.45rem;
}
.sl-metric-value {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.85rem;
    font-weight: 700;
    color: #e2e8f0;
    line-height: 1;
}
.sl-metric-value-accent {
    background: linear-gradient(135deg, #a78bfa 0%, #06b6d4 100%);
    -webkit-background-clip: text;
    background-clip: text;
    -webkit-text-fill-color: transparent;
}

.sl-review-frame {
    background: #131826;
    border: 1px solid rgba(255, 255, 255, 0.06);
    border-radius: 14px;
    padding: 2rem 2.25rem;
    margin: 1rem 0;
}
.sl-review-frame h1 {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.95rem;
    font-weight: 700;
    margin-top: 0;
    background: linear-gradient(135deg, #ffffff 0%, #c4b5fd 100%);
    -webkit-background-clip: text;
    background-clip: text;
    -webkit-text-fill-color: transparent;
}
.sl-review-frame h2 {
    font-family: 'Space Grotesk', sans-serif;
    color: #a78bfa;
    border-bottom: 1px solid rgba(167, 139, 250, 0.15);
    padding-bottom: 0.4rem;
    margin-top: 2rem;
}
.sl-review-frame a { color: #06b6d4; }

.sl-log-line {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.82rem;
    color: #94a3b8;
    padding: 0.25rem 0;
}

.sl-footer {
    margin-top: 3rem;
    padding-top: 1.5rem;
    border-top: 1px solid rgba(255, 255, 255, 0.06);
    text-align: center;
    color: #64748b;
    font-size: 0.85rem;
}
.sl-footer a { color: #a78bfa; text-decoration: none; }

section[data-testid="stSidebar"] {
    background: #0a0e1a !important;
    border-right: 1px solid rgba(255, 255, 255, 0.04);
}

.stSlider [data-baseweb="slider"] > div > div > div {
    background: linear-gradient(90deg, #a78bfa 0%, #06b6d4 100%) !important;
}

div[data-testid="stStatusContainer"] {
    background: #131826 !important;
    border: 1px solid rgba(167, 139, 250, 0.2) !important;
    border-radius: 12px !important;
}
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


@st.cache_resource
def get_compiled_agent():
    return build_agent()


def _resolve_api_key(user_input: str | None) -> str | None:
    if user_input:
        return user_input.strip()
    try:
        secret_key = st.secrets.get("GOOGLE_API_KEY")
        if secret_key:
            return secret_key
    except Exception:
        pass
    return os.environ.get("GOOGLE_API_KEY")


def _summarize_usage(usage_list: list[dict]) -> dict:
    if not usage_list:
        return {"calls": 0, "input_tokens": 0, "output_tokens": 0}
    return {
        "calls": len(usage_list),
        "input_tokens": sum(u.get("input_tokens", 0) for u in usage_list),
        "output_tokens": sum(u.get("output_tokens", 0) for u in usage_list),
    }


def _score_class(score: float) -> str:
    if score >= 0.75:
        return "sl-score-high"
    if score >= 0.5:
        return "sl-score-mid"
    return "sl-score-low"


def _render_stages(active: str | None, completed: set[str]) -> str:
    stages = [
        ("01", "Search arXiv", "search"),
        ("02", "Extract findings", "extract"),
        ("03", "Evaluate coverage", "evaluate"),
        ("04", "Write review", "write"),
    ]
    html = '<div class="sl-stages">'
    for num, name, key in stages:
        cls = "sl-stage"
        icon = ""
        if key in completed:
            cls += " sl-stage-done"
            icon = '<span class="sl-stage-icon" style="color:#06b6d4">✓</span>'
        elif key == active:
            cls += " sl-stage-active"
            icon = '<span class="sl-stage-icon" style="color:#a78bfa">●</span>'
        html += (
            f'<div class="{cls}">'
            f'{icon}'
            f'<div class="sl-stage-num">STAGE {num}</div>'
            f'<div class="sl-stage-name">{name}</div>'
            f'</div>'
        )
    html += '</div>'
    return html


def _classify_log_stage(line: str) -> str | None:
    if "searched arXiv" in line:
        return "search"
    if "extracted" in line and "findings" in line:
        return "extract"
    if "eval:" in line:
        return "evaluate"
    if "[write_review]" in line:
        return "write"
    return None


with st.sidebar:
    st.markdown(
        f'<div style="font-family:Space Grotesk,sans-serif;font-weight:700;'
        f'font-size:1.4rem;margin-bottom:0.25rem;">{APP_NAME}</div>'
        f'<div style="color:#64748b;font-size:0.85rem;margin-bottom:1.5rem;">'
        f'Configure your run.</div>',
        unsafe_allow_html=True,
    )

    api_key_input = st.text_input(
        "Gemini API key",
        type="password",
        help="Free key at aistudio.google.com/app/apikey. Leave blank to use the env var or Streamlit secret.",
        placeholder="AIza...",
    )

    st.markdown("**Search depth**")
    max_papers = st.slider("Papers per iteration", 1, 10, 3, label_visibility="collapsed")
    st.caption(f"{max_papers} paper{'s' if max_papers != 1 else ''} per search")

    st.markdown("**Reasoning depth**")
    max_iterations = st.slider("Max iterations", 1, 5, 2, label_visibility="collapsed")
    st.caption(f"Up to {max_iterations} search-evaluate cycles")

    st.divider()
    st.markdown(
        '<div style="font-size:0.78rem;color:#64748b;line-height:1.55;">'
        'The agent autonomously decides when it has read enough. Free tier on '
        '<code style="color:#a78bfa;background:transparent;">gemini-2.5-flash</code> '
        'allows 5 requests/min — the agent paces itself.'
        '</div>',
        unsafe_allow_html=True,
    )


st.markdown(
    f'''
    <div class="sl-hero">
        <div class="sl-brand">
            <span class="sl-brand-dot"></span>
            AGENTIC AI · arXiv literature reviews
        </div>
        <h1 class="sl-title">{APP_NAME}</h1>
        <p class="sl-tagline">{APP_TAGLINE}</p>
        <div class="sl-pills">
            <span class="sl-pill sl-pill-accent">LangGraph</span>
            <span class="sl-pill sl-pill-accent">Gemini 2.5 Flash</span>
            <span class="sl-pill">arXiv</span>
            <span class="sl-pill">Pydantic</span>
            <span class="sl-pill">Streamlit</span>
        </div>
    </div>
    ''',
    unsafe_allow_html=True,
)


st.markdown('<div class="sl-section-label">Research topic</div>', unsafe_allow_html=True)

with st.container():
    st.markdown('<div class="sl-input-card">', unsafe_allow_html=True)
    topic = st.text_area(
        "topic",
        placeholder="e.g. transformer attention mechanisms, retrieval augmented generation, vision transformers...",
        height=90,
        label_visibility="collapsed",
    )
    col_btn, col_hint = st.columns([1, 3])
    with col_btn:
        run_button = st.button("⚡ Run agent", type="primary", disabled=not topic.strip(), use_container_width=True)
    with col_hint:
        st.markdown(
            f'<div style="padding-top:0.55rem;color:#64748b;font-size:0.85rem;">'
            f'Estimated runtime: ~{max_papers * max_iterations * 12 + 30}s '
            f'(includes free-tier rate-limit waits)</div>',
            unsafe_allow_html=True,
        )
    st.markdown('</div>', unsafe_allow_html=True)


if run_button:
    api_key = _resolve_api_key(api_key_input)
    if not api_key:
        st.error("No API key found. Add one in the sidebar, set `GOOGLE_API_KEY` in your environment, or configure it as a Streamlit secret.")
        st.stop()

    os.environ["GOOGLE_API_KEY"] = api_key

    agent = get_compiled_agent()
    state = initial_state(
        topic=topic.strip(),
        max_papers=max_papers,
        max_iterations=max_iterations,
    )

    st.markdown('<div class="sl-section-label">Live progress</div>', unsafe_allow_html=True)

    stage_placeholder = st.empty()
    log_placeholder = st.empty()

    completed_stages: set[str] = set()
    active_stage: str | None = "search"
    stage_placeholder.markdown(_render_stages(active_stage, completed_stages), unsafe_allow_html=True)

    seen_log_count = 0
    final_state: dict = {}
    start_time = time.time()
    log_lines_accum: list[str] = []

    try:
        for step in agent.stream(state, stream_mode="values"):
            final_state = step
            log_lines = step.get("log", [])
            new_lines = log_lines[seen_log_count:]
            seen_log_count = len(log_lines)
            for line in new_lines:
                log_lines_accum.append(line)
                detected = _classify_log_stage(line)
                if detected:
                    if active_stage and active_stage != detected:
                        completed_stages.add(active_stage)
                    active_stage = detected

            if active_stage:
                stage_placeholder.markdown(
                    _render_stages(active_stage, completed_stages),
                    unsafe_allow_html=True,
                )
            log_html = '<div style="background:#0f1422;border:1px solid rgba(255,255,255,0.05);border-radius:10px;padding:0.85rem 1.1rem;margin-bottom:1rem;">'
            for line in log_lines_accum[-8:]:
                log_html += f'<div class="sl-log-line">› {line}</div>'
            log_html += '</div>'
            log_placeholder.markdown(log_html, unsafe_allow_html=True)

        if active_stage:
            completed_stages.add(active_stage)
        if final_state.get("final_review"):
            completed_stages.add("write")
        stage_placeholder.markdown(
            _render_stages(None, completed_stages),
            unsafe_allow_html=True,
        )

        elapsed = time.time() - start_time

    except Exception as e:
        st.error(f"Agent failed: {e}")
        st.exception(e)
        st.stop()

    review = final_state.get("final_review") or ""
    usage_summary = _summarize_usage(final_state.get("usage", []))
    papers = final_state.get("papers", [])
    history = final_state.get("evaluation_history", [])

    st.markdown('<div class="sl-section-label">Run summary</div>', unsafe_allow_html=True)
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.markdown(
            f'<div class="sl-metric"><div class="sl-metric-label">Papers</div>'
            f'<div class="sl-metric-value sl-metric-value-accent">{len(papers)}</div></div>',
            unsafe_allow_html=True,
        )
    with m2:
        st.markdown(
            f'<div class="sl-metric"><div class="sl-metric-label">Findings</div>'
            f'<div class="sl-metric-value">{len(final_state.get("findings", []))}</div></div>',
            unsafe_allow_html=True,
        )
    with m3:
        st.markdown(
            f'<div class="sl-metric"><div class="sl-metric-label">Iterations</div>'
            f'<div class="sl-metric-value">{final_state.get("iteration", 0)}</div></div>',
            unsafe_allow_html=True,
        )
    with m4:
        st.markdown(
            f'<div class="sl-metric"><div class="sl-metric-label">Runtime</div>'
            f'<div class="sl-metric-value">{elapsed:.0f}<span style="font-size:0.9rem;color:#64748b;">s</span></div></div>',
            unsafe_allow_html=True,
        )

    if review:
        st.markdown('<div class="sl-section-label">Literature review</div>', unsafe_allow_html=True)
        st.markdown('<div class="sl-review-frame">', unsafe_allow_html=True)
        st.markdown(review)
        st.markdown('</div>', unsafe_allow_html=True)

        st.download_button(
            "⬇  Download review (.md)",
            data=review,
            file_name=f"{topic.strip().lower().replace(' ', '_')[:40]}_review.md",
            mime="text/markdown",
        )

    if history:
        st.markdown('<div class="sl-section-label">Agent reasoning trail</div>', unsafe_allow_html=True)
        for i, ev in enumerate(history, 1):
            score_cls = _score_class(ev.coverage_score)
            decision = "continue" if ev.should_continue else "finish"
            decision_color = "#fbbf24" if ev.should_continue else "#4ade80"
            html = (
                f'<div class="sl-eval-card">'
                f'<div class="sl-eval-header">'
                f'<span class="sl-eval-iter">Iteration {i} · decision: '
                f'<span style="color:{decision_color}">{decision}</span></span>'
                f'<span class="sl-score {score_cls}">coverage {ev.coverage_score:.2f}</span>'
                f'</div>'
                f'<div class="sl-eval-reasoning">{ev.reasoning}</div>'
            )
            if ev.gaps:
                html += '<div style="margin-top:0.5rem;font-size:0.82rem;color:#64748b;font-weight:600;">GAPS IDENTIFIED</div>'
                for g in ev.gaps:
                    html += f'<div class="sl-eval-gap">{g}</div>'
            if ev.refined_query:
                html += (
                    f'<div style="margin-top:0.65rem;font-size:0.82rem;color:#64748b;">'
                    f'<span style="color:#a78bfa;">→ refined query:</span> '
                    f'<code style="color:#67e8f9;background:transparent;">{ev.refined_query}</code></div>'
                )
            html += '</div>'
            st.markdown(html, unsafe_allow_html=True)

    if papers:
        st.markdown('<div class="sl-section-label">Papers reviewed</div>', unsafe_allow_html=True)
        for p in papers:
            year = p.published[:4] if p.published else "n/a"
            authors_str = ", ".join(p.authors[:3]) + (" et al." if len(p.authors) > 3 else "")
            html = (
                f'<div class="sl-paper-card">'
                f'<div class="sl-paper-meta">arXiv:{p.arxiv_id} · {year}</div>'
                f'<div class="sl-paper-title"><a href="{p.pdf_url}" target="_blank">{p.title}</a></div>'
                f'<div class="sl-paper-authors">{authors_str}</div>'
                f'</div>'
            )
            st.markdown(html, unsafe_allow_html=True)

    with st.expander("Token usage and cost"):
        st.json(usage_summary)
        st.caption(
            "Gemini 2.5 Flash on the free tier — these calls cost $0. "
            f"Total: {usage_summary['calls']} calls, "
            f"{usage_summary['input_tokens']:,} input tokens, "
            f"{usage_summary['output_tokens']:,} output tokens."
        )

    with st.expander("Full agent log"):
        for line in log_lines_accum:
            st.text(line)


st.markdown(
    f'<div class="sl-footer">'
    f'{APP_NAME} · built with LangGraph + Gemini · '
    f'<a href="https://github.com" target="_blank">source</a>'
    f'</div>',
    unsafe_allow_html=True,
)
