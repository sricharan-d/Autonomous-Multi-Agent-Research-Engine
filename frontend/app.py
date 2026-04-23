"""
frontend/app.py
Streamlit frontend for the Multi-Agent Research Engine.
Provides real-time agent step visualization and report download.
"""
from __future__ import annotations

import sys
import os
import uuid
import time
from datetime import datetime
from pathlib import Path

# Ensure project root is on path when running from frontend/
sys.path.insert(0, str(Path(__file__).parent.parent))

import streamlit as st

# ── Page config (must be first Streamlit call) ────────────────────────────────
st.set_page_config(
    page_title="Research Engine",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
  /* Import Google Fonts */
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

  /* Global overrides */
  html, body, [class*="css"] { font-family: 'Inter', sans-serif !important; }

  /* App background */
  .stApp { background: #0f1117; }

  /* Header gradient */
  .hero-header {
    background: linear-gradient(135deg, #1e1b4b 0%, #0f172a 50%, #0c1a2e 100%);
    border: 1px solid #3730a322;
    border-radius: 16px;
    padding: 2.5rem 2rem;
    margin-bottom: 1.5rem;
    text-align: center;
  }
  .hero-header h1 {
    font-size: 2.4rem;
    font-weight: 800;
    background: linear-gradient(135deg, #818cf8, #c084fc, #38bdf8);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 0.5rem;
  }
  .hero-header p {
    color: #94a3b8;
    font-size: 1rem;
    margin: 0;
  }

  /* Agent step cards */
  .agent-card {
    background: #1a1d27;
    border: 1px solid #2e3144;
    border-radius: 12px;
    padding: 1rem 1.25rem;
    margin: 0.5rem 0;
    transition: border-color 0.3s;
  }
  .agent-card.active { border-color: #6366f1; box-shadow: 0 0 20px #6366f120; }
  .agent-card.done   { border-color: #22c55e40; }
  .agent-card.error  { border-color: #ef444440; }

  /* Confidence badges */
  .badge-high   { background: #22c55e18; border: 1px solid #22c55e50; color: #22c55e; border-radius: 999px; padding: 2px 10px; font-size: 0.78em; font-weight: 700; }
  .badge-medium { background: #f59e0b18; border: 1px solid #f59e0b50; color: #f59e0b; border-radius: 999px; padding: 2px 10px; font-size: 0.78em; font-weight: 700; }
  .badge-low    { background: #ef444418; border: 1px solid #ef444450; color: #ef4444; border-radius: 999px; padding: 2px 10px; font-size: 0.78em; font-weight: 700; }

  /* Metric cards */
  .metric-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 1rem; margin: 1rem 0; }
  .metric-card { background: #1a1d27; border: 1px solid #2e3144; border-radius: 10px; padding: 1rem; text-align: center; }
  .metric-value { font-size: 1.8rem; font-weight: 800; color: #818cf8; }
  .metric-label { font-size: 0.78rem; color: #64748b; text-transform: uppercase; letter-spacing: 0.08em; margin-top: 2px; }

  /* Scrollable report container */
  .report-container {
    background: #1a1d27;
    border: 1px solid #2e3144;
    border-radius: 12px;
    padding: 2rem;
    max-height: 70vh;
    overflow-y: auto;
  }

  /* Sidebar styling */
  [data-testid="stSidebar"] {
    background: #0d0f18 !important;
    border-right: 1px solid #1e2235 !important;
  }

  /* Button override */
  .stButton > button {
    background: linear-gradient(135deg, #6366f1, #8b5cf6) !important;
    color: white !important;
    border: none !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
    padding: 0.5rem 1.5rem !important;
    width: 100% !important;
    transition: opacity 0.2s !important;
  }
  .stButton > button:hover { opacity: 0.85 !important; }

  /* Divider */
  hr { border-color: #1e2235 !important; }
</style>
""", unsafe_allow_html=True)


# ── Agent metadata ─────────────────────────────────────────────────────────────
AGENTS = [
    {
        "id": "research",
        "name": "Research Agent",
        "icon": "🔍",
        "description": "Searching the web and gathering sources",
        "color": "#38bdf8",
    },
    {
        "id": "fact_check",
        "name": "Fact-Check Agent",
        "icon": "✅",
        "description": "Cross-referencing claims and assigning confidence scores",
        "color": "#a78bfa",
    },
    {
        "id": "synthesis",
        "name": "Synthesis Agent",
        "icon": "📝",
        "description": "Building the structured research report",
        "color": "#34d399",
    },
    {
        "id": "critic",
        "name": "Critic Agent",
        "icon": "🔎",
        "description": "Reviewing for gaps, bias, and logical issues",
        "color": "#fb923c",
    },
    {
        "id": "formatter",
        "name": "Formatter Agent",
        "icon": "📄",
        "description": "Producing the final formatted output",
        "color": "#f472b6",
    },
]

STATUS_ICONS = {
    "pending": "⏳",
    "running": "⚡",
    "done": "✅",
    "error": "❌",
    "skipped": "⏭️",
}


# ── Session state helpers ─────────────────────────────────────────────────────
def _init_session():
    defaults = {
        "run_id": None,
        "pipeline_running": False,
        "pipeline_done": False,
        "final_state": None,
        "agent_statuses": {a["id"]: "pending" for a in AGENTS},
        "agent_logs": {a["id"]: [] for a in AGENTS},
        "log_messages": [],
        "iteration_count": 0,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _reset_session():
    st.session_state.pipeline_running = False
    st.session_state.pipeline_done = False
    st.session_state.final_state = None
    st.session_state.agent_statuses = {a["id"]: "pending" for a in AGENTS}
    st.session_state.agent_logs = {a["id"]: [] for a in AGENTS}
    st.session_state.log_messages = []
    st.session_state.iteration_count = 0
    st.session_state.run_id = str(uuid.uuid4())[:8]


# ── Agent node name → our id mapping ─────────────────────────────────────────
NODE_TO_AGENT = {
    "research": "research",
    "fact_check": "fact_check",
    "synthesis": "synthesis",
    "critic": "critic",
    "formatter": "formatter",
}


# ── Run pipeline with streaming updates ───────────────────────────────────────
def run_pipeline(topic: str, output_format: str, agent_placeholders: dict):
    """Execute the LangGraph pipeline and update UI in real time."""
    from graph.workflow import build_graph
    from graph.state import ResearchState

    pipeline = build_graph(use_checkpointer=True)
    thread_id = st.session_state.run_id or str(uuid.uuid4())[:8]

    initial_state: ResearchState = {
        "topic": topic,
        "output_format": output_format,
        "search_results": [],
        "seen_url_hashes": [],
        "claims": [],
        "confidence_scores": {},
        "draft_report": "",
        "critique": {},
        "final_report": "",
        "final_report_bytes": b"",
        "iteration_count": 0,
        "errors": [],
        "agent_logs": [],
        "status": "running",
    }

    config = {"configurable": {"thread_id": thread_id}}

    last_node = None
    final_state = None

    try:
        for chunk in pipeline.stream(initial_state, config=config, stream_mode="updates"):
            for node_name, node_output in chunk.items():
                agent_id = NODE_TO_AGENT.get(node_name)

                # Mark previous as done
                if last_node and last_node != agent_id:
                    prev = NODE_TO_AGENT.get(last_node)
                    if prev:
                        st.session_state.agent_statuses[prev] = "done"

                # Mark current as running
                if agent_id:
                    st.session_state.agent_statuses[agent_id] = "running"
                    _refresh_agent_card(agent_id, agent_placeholders)

                # Collect logs
                logs = node_output.get("agent_logs", [])
                for log_entry in logs:
                    msg = f"[{node_name}] {log_entry.get('status', '')} {log_entry.get('error', '')}"
                    st.session_state.log_messages.append(msg)

                # Mark as done
                if agent_id:
                    has_error = bool(node_output.get("errors"))
                    st.session_state.agent_statuses[agent_id] = "error" if has_error else "done"
                    _refresh_agent_card(agent_id, agent_placeholders)

                last_node = node_name
                final_state = node_output

        # Retrieve full final state
        full_state = pipeline.get_state(config)
        if full_state and full_state.values:
            final_state = full_state.values

    except Exception as e:
        st.session_state.log_messages.append(f"[ERROR] Pipeline failed: {e}")
        for a in AGENTS:
            if st.session_state.agent_statuses[a["id"]] == "running":
                st.session_state.agent_statuses[a["id"]] = "error"
        raise

    return final_state


def _refresh_agent_card(agent_id: str, placeholders: dict):
    """Update a single agent card placeholder in the UI."""
    ph = placeholders.get(agent_id)
    if not ph:
        return
    status = st.session_state.agent_statuses.get(agent_id, "pending")
    agent_meta = next((a for a in AGENTS if a["id"] == agent_id), None)
    if not agent_meta:
        return

    icon = STATUS_ICONS.get(status, "⏳")
    color = agent_meta["color"] if status == "running" else (
        "#22c55e" if status == "done" else
        "#ef4444" if status == "error" else "#374151"
    )

    with ph.container():
        st.markdown(
            f"""<div class="agent-card {'active' if status == 'running' else 'done' if status == 'done' else ''}">
                <span style="font-size:1.1em">{agent_meta['icon']}</span>
                <strong style="color:{color};margin-left:8px">{agent_meta['name']}</strong>
                <span style="color:#64748b;font-size:0.85em;margin-left:8px">— {agent_meta['description']}</span>
                <span style="float:right;font-size:1.1em">{icon}</span>
            </div>""",
            unsafe_allow_html=True,
        )


# ── Report rendering ──────────────────────────────────────────────────────────
def _render_confidence_badge(text: str) -> str:
    """Convert [confidence: X.XX] tokens to HTML badges for st.markdown."""
    import re

    def badge(m):
        score = float(m.group(1))
        cls = "badge-high" if score >= 0.8 else "badge-medium" if score >= 0.5 else "badge-low"
        emoji = "🟢" if score >= 0.8 else "🟡" if score >= 0.5 else "🔴"
        return f'<span class="{cls}">{emoji} {score:.0%}</span>'

    return re.sub(r"\[confidence:\s*([\d.]+)\]", badge, text)


# ── Main UI ───────────────────────────────────────────────────────────────────
def main():
    _init_session()

    # ── Hero header ───────────────────────────────────────────────────────────
    st.markdown("""
    <div class="hero-header">
      <h1>🔬 Multi-Agent Research Engine</h1>
      <p>5 specialized AI agents working together to research any topic, fact-check claims, and produce a verified report</p>
    </div>
    """, unsafe_allow_html=True)

    # ── Sidebar ───────────────────────────────────────────────────────────────
    with st.sidebar:
        st.markdown("### ⚙️ Configuration")
        st.markdown("---")

        topic = st.text_area(
            "📌 Research Topic",
            placeholder="e.g. Recent breakthroughs in quantum computing",
            height=100,
            key="topic_input",
            help="Enter any topic you want researched and fact-checked",
        )

        output_format = st.selectbox(
            "📄 Output Format",
            options=["markdown", "html", "pdf"],
            index=0,
            help="PDF requires Docker deployment with WeasyPrint",
        )

        st.markdown("---")
        st.markdown("### 🤖 Agent Pipeline")
        for a in AGENTS:
            st.markdown(
                f"{a['icon']} **{a['name']}**  \n"
                f"<span style='color:#64748b;font-size:0.8em'>{a['description']}</span>",
                unsafe_allow_html=True,
            )
            st.markdown("")

        st.markdown("---")
        st.markdown("### 📊 Confidence Score Guide")
        st.markdown("""
        <div>
          <span class="badge-high">🟢 ≥80%</span> Verified, multiple sources<br><br>
          <span class="badge-medium">🟡 50–79%</span> Likely accurate<br><br>
          <span class="badge-low">🔴 &lt;50%</span> Unverified / disputed
        </div>
        """, unsafe_allow_html=True)

    # ── Main content area ─────────────────────────────────────────────────────
    col_left, col_right = st.columns([1.2, 1], gap="large")

    with col_left:
        st.markdown("### 🚀 Launch Research")

        run_btn = st.button(
            "▶ Start Research Pipeline",
            disabled=st.session_state.pipeline_running,
            key="run_btn",
        )

        if run_btn:
            if not topic.strip():
                st.error("⚠️ Please enter a research topic first.")
                st.stop()
            _reset_session()
            st.session_state.pipeline_running = True

        st.markdown("---")
        st.markdown("### 🤖 Agent Progress")

        # Create agent card placeholders
        agent_placeholders = {}
        for agent in AGENTS:
            ph = st.empty()
            agent_placeholders[agent["id"]] = ph
            _refresh_agent_card(agent["id"], agent_placeholders)

        # ── Execute pipeline ──────────────────────────────────────────────────
        if st.session_state.pipeline_running and not st.session_state.pipeline_done:
            st.markdown("---")
            progress_bar = st.progress(0, text="Initializing pipeline…")

            total_agents = len(AGENTS)
            steps_done = 0

            with st.spinner("Pipeline running…"):
                try:
                    final_state = run_pipeline(topic, output_format, agent_placeholders)
                    st.session_state.final_state = final_state
                    st.session_state.pipeline_done = True
                    st.session_state.pipeline_running = False

                    # Ensure all agents show done
                    for a in AGENTS:
                        if st.session_state.agent_statuses[a["id"]] not in ["done", "error"]:
                            st.session_state.agent_statuses[a["id"]] = "done"

                    progress_bar.progress(100, text="✅ Pipeline complete!")
                    st.success("🎉 Research complete! See the report →")

                except Exception as e:
                    st.session_state.pipeline_running = False
                    progress_bar.empty()
                    st.error(f"❌ Pipeline failed: {e}")

        # Re-render agent cards with final statuses
        if st.session_state.pipeline_done:
            for agent in AGENTS:
                _refresh_agent_card(agent["id"], agent_placeholders)

        # ── Iteration info ────────────────────────────────────────────────────
        if st.session_state.pipeline_done and st.session_state.final_state:
            fs = st.session_state.final_state
            iters = fs.get("iteration_count", 0) if isinstance(fs, dict) else 0
            claims = fs.get("claims", []) if isinstance(fs, dict) else []
            sources = fs.get("search_results", []) if isinstance(fs, dict) else []

            st.markdown("---")
            st.markdown("### 📊 Run Statistics")
            st.markdown(f"""
            <div class="metric-grid">
              <div class="metric-card"><div class="metric-value">{len(claims)}</div><div class="metric-label">Claims Verified</div></div>
              <div class="metric-card"><div class="metric-value">{len(sources)}</div><div class="metric-label">Sources Searched</div></div>
              <div class="metric-card"><div class="metric-value">{iters}</div><div class="metric-label">Review Iterations</div></div>
            </div>
            """, unsafe_allow_html=True)

            # Claim confidence distribution
            if claims:
                high = sum(1 for c in claims if c.get("confidence", 0) >= 0.8)
                med  = sum(1 for c in claims if 0.5 <= c.get("confidence", 0) < 0.8)
                low  = sum(1 for c in claims if c.get("confidence", 0) < 0.5)
                st.markdown(
                    f"**Claim confidence:** "
                    f'<span class="badge-high">🟢 {high} high</span> '
                    f'<span class="badge-medium">🟡 {med} medium</span> '
                    f'<span class="badge-low">🔴 {low} low</span>',
                    unsafe_allow_html=True,
                )

        # ── Critique summary ──────────────────────────────────────────────────
        if st.session_state.pipeline_done and st.session_state.final_state:
            fs = st.session_state.final_state
            critique = fs.get("critique", {}) if isinstance(fs, dict) else {}
            if critique:
                with st.expander("🔎 Critic Agent Report", expanded=False):
                    severity = critique.get("severity", "unknown")
                    sev_color = {"low": "#22c55e", "medium": "#f59e0b", "high": "#ef4444"}.get(severity, "#94a3b8")
                    st.markdown(
                        f"**Recommendation:** {critique.get('recommendation', '').upper()}  \n"
                        f"**Severity:** <span style='color:{sev_color};font-weight:700'>{severity.upper()}</span>",
                        unsafe_allow_html=True,
                    )
                    st.markdown(critique.get("summary", ""))
                    issues = critique.get("issues", [])
                    if issues:
                        st.markdown("**Issues identified:**")
                        for issue in issues:
                            st.markdown(f"• {issue}")

    with col_right:
        st.markdown("### 📋 Research Report")

        if not st.session_state.pipeline_done:
            st.markdown("""
            <div style="background:#1a1d27;border:1px solid #2e3144;border-radius:12px;
                        padding:3rem;text-align:center;color:#64748b;">
              <div style="font-size:3rem;margin-bottom:1rem">📭</div>
              <div style="font-size:1rem;font-weight:500">Your report will appear here</div>
              <div style="font-size:0.85rem;margin-top:0.5rem">Enter a topic and click "Start Research Pipeline"</div>
            </div>
            """, unsafe_allow_html=True)
        else:
            fs = st.session_state.final_state
            if isinstance(fs, dict):
                draft = fs.get("draft_report", "") or fs.get("final_report", "")
                final_bytes = fs.get("final_report_bytes", b"")
                errors = fs.get("errors", [])

                if errors:
                    for err in errors:
                        st.warning(f"⚠️ {err}")

                if draft:
                    # Badges tab
                    tab_report, tab_raw, tab_claims = st.tabs(["📄 Report", "📝 Raw Markdown", "🏷️ Claims"])

                    with tab_report:
                        # Render markdown with HTML badges
                        report_html = _render_confidence_badge(draft)
                        st.markdown(
                            f'<div class="report-container">{report_html}</div>',
                            unsafe_allow_html=True,
                        )

                    with tab_raw:
                        st.code(draft, language="markdown")

                    with tab_claims:
                        claims = fs.get("claims", [])
                        if claims:
                            for i, claim in enumerate(claims, 1):
                                score = claim.get("confidence", 0)
                                cls = "badge-high" if score >= 0.8 else "badge-medium" if score >= 0.5 else "badge-low"
                                emoji = "🟢" if score >= 0.8 else "🟡" if score >= 0.5 else "🔴"
                                flags = claim.get("flags", [])
                                flag_str = " · ".join(f"`{f}`" for f in flags) if flags else ""

                                with st.expander(
                                    f"{emoji} Claim {i}: {claim.get('text', '')[:80]}…",
                                    expanded=False,
                                ):
                                    st.markdown(claim.get("text", ""))
                                    st.markdown(
                                        f'**Status:** `{claim.get("status", "unknown")}` — '
                                        f'<span class="{cls}">{score:.0%} confidence</span>  \n'
                                        f"**Flags:** {flag_str or 'none'}",
                                        unsafe_allow_html=True,
                                    )
                                    if claim.get("conflict_note"):
                                        st.info(f"ℹ️ {claim['conflict_note']}")
                                    for src_url in claim.get("sources", []):
                                        st.markdown(f"- [{src_url}]({src_url})")
                        else:
                            st.info("No individual claims extracted.")

                    st.markdown("---")

                    # Download buttons
                    dl_col1, dl_col2, dl_col3 = st.columns(3)
                    with dl_col1:
                        st.download_button(
                            "⬇️ Download Markdown",
                            data=draft.encode("utf-8"),
                            file_name=f"report_{st.session_state.run_id}.md",
                            mime="text/markdown",
                        )
                    with dl_col2:
                        from export.html_exporter import render_html
                        html_out = render_html(draft, topic or "Research Report")
                        st.download_button(
                            "⬇️ Download HTML",
                            data=html_out.encode("utf-8"),
                            file_name=f"report_{st.session_state.run_id}.html",
                            mime="text/html",
                        )
                    with dl_col3:
                        if final_bytes and output_format == "pdf":
                            st.download_button(
                                "⬇️ Download PDF",
                                data=final_bytes,
                                file_name=f"report_{st.session_state.run_id}.pdf",
                                mime="application/pdf",
                            )
                        else:
                            st.button("⬇️ PDF (Docker only)", disabled=True)

                else:
                    st.error("No report was generated. Check the logs above.")

    # ── Activity log ──────────────────────────────────────────────────────────
    if st.session_state.log_messages:
        with st.expander("📜 Activity Log", expanded=False):
            st.code("\n".join(st.session_state.log_messages), language="text")


if __name__ == "__main__":
    main()
