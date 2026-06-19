"""
app.py — AI Research Gap Analyzer
A polished Streamlit interface for literature synthesis, gap analysis,
and originality checking.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import streamlit as st

from agents import (
    DEFAULT_MODEL,
    build_gap_analysis_crew, ollama_is_ready,
    run_chat_agent, run_extractor, run_plagiarism_agent,
)
from ingestion import VECTOR_DB_DIR, ingest_pdf
from plagiarism import check_draft
from rag import get_chunks_for_paper, list_ingested_papers

st.set_page_config(
    page_title="Research Gap Analyzer",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

STORE_DIR      = VECTOR_DB_DIR
SUMMARIES_FILE = os.environ.get("SUMMARIES_FILE", "./paper_summaries.json")
# Engine is fixed internally — never surfaced to the user.
MODEL = DEFAULT_MODEL

# ── global styling ────────────────────────────────────────────────────────────
st.markdown(
    """
    <style>
      /* hide Streamlit chrome for a cleaner, app-like feel */
      #MainMenu, footer, header {visibility: hidden;}

      .block-container {padding-top: 2rem; max-width: 1100px;}

      /* hero header */
      .hero {
        background: linear-gradient(135deg, #4f46e5 0%, #7c3aed 50%, #9333ea 100%);
        padding: 2.2rem 2.4rem; border-radius: 18px; color: #fff;
        margin-bottom: 1.6rem;
        box-shadow: 0 10px 30px rgba(79,70,229,0.25);
      }
      .hero h1 {color:#fff; font-size: 2.1rem; margin:0 0 .35rem 0; font-weight: 800;}
      .hero p  {color: rgba(255,255,255,.9); margin:0; font-size: 1.02rem;}

      /* stat cards */
      .stat-card {
        background: #ffffff; border: 1px solid #ececf3; border-radius: 14px;
        padding: 1.1rem 1.2rem; text-align: center;
        box-shadow: 0 2px 10px rgba(16,24,40,0.04);
      }
      .stat-num   {font-size: 1.9rem; font-weight: 800; color:#4f46e5; line-height:1;}
      .stat-label {font-size: .82rem; color:#667085; margin-top:.35rem; text-transform: uppercase; letter-spacing:.04em;}

      /* tab styling */
      .stTabs [data-baseweb="tab-list"] {gap: 6px;}
      .stTabs [data-baseweb="tab"] {
        height: 46px; border-radius: 10px 10px 0 0; padding: 0 20px;
        background: #f6f6fb; font-weight: 600;
      }
      .stTabs [aria-selected="true"] {
        background: #4f46e5 !important; color: #fff !important;
      }

      /* primary buttons */
      .stButton > button[kind="primary"] {
        background: linear-gradient(135deg,#4f46e5,#7c3aed); border:none;
        border-radius: 10px; font-weight: 700; padding:.55rem 1.4rem;
      }
      .stButton > button[kind="primary"]:hover {filter: brightness(1.08);}

      /* sidebar */
      section[data-testid="stSidebar"] {background: #fbfbfe;}

      /* status pill */
      .pill {
        display:inline-block; padding:.28rem .8rem; border-radius:999px;
        font-size:.8rem; font-weight:700;
      }
      .pill-ok   {background:#e7f8ef; color:#067647;}
      .pill-wait {background:#fef3e7; color:#b54708;}

      .paper-chip {
        display:inline-block; background:#eef2ff; color:#4338ca;
        padding:.3rem .7rem; border-radius:8px; font-size:.82rem;
        margin:.2rem .2rem 0 0; font-weight:600;
      }
    </style>
    """,
    unsafe_allow_html=True,
)

# ── session state defaults ────────────────────────────────────────────────────
for _k, _v in [
    ("kb_built", False),
    ("ingestion_statuses", []),
    ("chat_history", []),
    ("gap_report", None),
    ("originality_report", None),
    ("paper_summaries", []),
]:
    if _k not in st.session_state:
        st.session_state[_k] = _v


def _load_summaries() -> list[dict]:
    p = Path(SUMMARIES_FILE)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else []


def _save_summaries(summaries: list[dict]):
    Path(SUMMARIES_FILE).parent.mkdir(parents=True, exist_ok=True)
    Path(SUMMARIES_FILE).write_text(
        json.dumps(summaries, indent=2, ensure_ascii=False), encoding="utf-8"
    )


ready = ollama_is_ready()

# Auto-detect existing KB on first load
if not st.session_state.kb_built:
    if not st.session_state.paper_summaries:
        st.session_state.paper_summaries = _load_summaries()
    try:
        _existing = list_ingested_papers(STORE_DIR)
        if _existing:
            st.session_state.kb_built = True
    except Exception:
        pass

try:
    _papers_now = list_ingested_papers(STORE_DIR)
except Exception:
    _papers_now = []


# ── sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 📚 Research Gap Analyzer")
    st.caption("Synthesize papers · find gaps · check originality")
    st.markdown("---")

    if ready:
        st.markdown('<span class="pill pill-ok">● System ready</span>',
                    unsafe_allow_html=True)
    else:
        st.markdown('<span class="pill pill-wait">● Warming up…</span>',
                    unsafe_allow_html=True)
        st.caption("Give it a moment, then refresh.")

    st.markdown("")
    st.markdown("#### 📂 Your library")
    if _papers_now:
        for p in _papers_now:
            st.markdown(f'<span class="paper-chip">📄 {p["filename"]}</span>',
                        unsafe_allow_html=True)
    else:
        st.caption("No papers yet — upload some below.")

    st.markdown("---")
    st.markdown("#### ➕ Add papers")
    uploaded_files = st.file_uploader(
        "Drop PDFs here",
        type=["pdf"],
        accept_multiple_files=True,
        label_visibility="collapsed",
    )

    if st.button("⚙️ Build knowledge base",
                 disabled=(not uploaded_files or not ready),
                 type="primary",
                 use_container_width=True):
        statuses, summaries = [], list(st.session_state.paper_summaries)
        existing_names = {s.get("filename") for s in summaries}
        bar = st.progress(0, text="Starting…")

        for i, f in enumerate(uploaded_files):
            fname = f.name
            bar.progress(i / len(uploaded_files), text=f"Processing {fname}…")
            pdf_bytes = f.read()
            try:
                status = ingest_pdf(pdf_bytes, fname, store_dir=STORE_DIR)
                statuses.append(status)
                if not status.get("error") and status.get("paper_id"):
                    chunks = get_chunks_for_paper(status["paper_id"], store_dir=STORE_DIR)
                    summary = run_extractor(chunks, fname, model=MODEL)
                    if fname not in existing_names:
                        summaries.append(summary)
                        existing_names.add(fname)
            except Exception as exc:
                statuses.append({"filename": fname, "error": str(exc)})

        bar.progress(1.0, text="Done!")
        st.session_state.ingestion_statuses = statuses
        st.session_state.paper_summaries    = summaries
        st.session_state.kb_built           = True
        _save_summaries(summaries)
        st.success(f"✓ Library updated — {len(summaries)} paper(s) ready.")
        st.rerun()

    if st.session_state.ingestion_statuses:
        st.markdown("##### Last upload")
        for s in st.session_state.ingestion_statuses:
            fname = s.get("filename", "?")
            if s.get("error"):
                st.error(f"**{fname}** — couldn't process this file.")
            else:
                st.caption(
                    f"✓ **{fname}** · {s.get('pages_processed','?')} pages · "
                    f"{s.get('chunks_created','?')} sections"
                )


# ── hero header ───────────────────────────────────────────────────────────────
st.markdown(
    """
    <div class="hero">
      <h1>📚 Research Gap Analyzer</h1>
      <p>Turn a stack of papers into cit-backed answers, a structured gap report,
         and an instant originality check.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ── stat row ──────────────────────────────────────────────────────────────────
n_papers = len(_papers_now)
n_sum    = len(st.session_state.paper_summaries)
c1, c2, c3 = st.columns(3)
with c1:
    st.markdown(f'<div class="stat-card"><div class="stat-num">{n_papers}</div>'
                f'<div class="stat-label">Papers indexed</div></div>',
                unsafe_allow_html=True)
with c2:
    st.markdown(f'<div class="stat-card"><div class="stat-num">{n_sum}</div>'
                f'<div class="stat-label">Summaries ready</div></div>',
                unsafe_allow_html=True)
with c3:
    state = "Ready" if (ready and n_papers) else ("Warming" if not ready else "Empty")
    st.markdown(f'<div class="stat-card"><div class="stat-num">{state}</div>'
                f'<div class="stat-label">Status</div></div>',
                unsafe_allow_html=True)

st.markdown("")


def _needs_kb_guard() -> bool:
    """Render the right inline guidance; return True if blocked."""
    if not ready:
        st.info("🔄 The system is starting up. Refresh the page in a few seconds.")
        return True
    if not st.session_state.kb_built:
        st.info("👈 Upload your PDFs and click **Build knowledge base** to begin.")
        return True
    return False


# ── tabs ──────────────────────────────────────────────────────────────────────
tab_chat, tab_gap, tab_orig = st.tabs(
    ["💬  Chat Q&A", "🔍  Gap Report", "📝  Originality Check"]
)

# ─── TAB 1: Chat Q&A ──────────────────────────────────────────────────────────
with tab_chat:
    st.subheader("Ask anything about your papers")
    st.caption("Answers are drawn only from your uploaded library, with page citations.")

    if not _needs_kb_guard():
        if not st.session_state.chat_history:
            st.markdown("**Try asking:**")
            sug = st.columns(3)
            suggestions = [
                "What are the main findings?",
                "What methods were used?",
                "What limitations are noted?",
            ]
            for col, s in zip(sug, suggestions):
                if col.button(s, use_container_width=True, key=f"sug_{s}"):
                    st.session_state._pending_q = s

        for msg in st.session_state.chat_history:
            with st.chat_message(msg["role"],
                                 avatar="🧑‍🔬" if msg["role"] == "user" else "📚"):
                st.markdown(msg["content"])

        question = st.chat_input("Ask a question about your papers…")
        if not question and st.session_state.get("_pending_q"):
            question = st.session_state.pop("_pending_q")

        if question:
            with st.chat_message("user", avatar="🧑‍🔬"):
                st.markdown(question)
            st.session_state.chat_history.append({"role": "user", "content": question})

            with st.chat_message("assistant", avatar="📚"):
                with st.spinner("Reading your papers…"):
                    try:
                        answer = run_chat_agent(
                            question=question,
                            chat_history=st.session_state.chat_history[:-1],
                            model=MODEL,
                            store_dir=STORE_DIR,
                        )
                    except Exception:
                        answer = "Sorry — something went wrong answering that. Please try again."
                st.markdown(answer)
            st.session_state.chat_history.append({"role": "assistant", "content": answer})

        if st.session_state.chat_history:
            if st.button("🗑️ Clear conversation"):
                st.session_state.chat_history = []
                st.rerun()


# ─── TAB 2: Gap Report ────────────────────────────────────────────────────────
with tab_gap:
    st.subheader("Automated literature gap analysis")
    st.caption("A multi-step review: synthesis → critique → gap identification → report.")

    if not _needs_kb_guard():
        summaries = st.session_state.paper_summaries
        if not summaries:
            st.warning("No paper summaries yet. Rebuild the knowledge base from the sidebar.")
        else:
            st.markdown(f"Ready to analyze **{len(summaries)}** paper(s). "
                        "This deep review can take a few minutes.")
            if st.button("🚀 Generate gap report", type="primary"):
                st.session_state.gap_report = None
                try:
                    steps = ["Synthesizing themes", "Critiquing claims",
                             "Identifying gaps", "Writing report"]
                    with st.status("Running multi-step analysis…", expanded=True) as status:
                        for s in steps:
                            status.write(f"• {s}…")
                        crew = build_gap_analysis_crew(paper_summaries=summaries, model=MODEL)
                        result = crew.kickoff()
                        status.update(label="Analysis complete ✓", state="complete")
                    st.session_state.gap_report = str(result)
                except Exception:
                    st.error("The analysis didn't finish. Please try again.")

            if st.session_state.gap_report:
                st.markdown("---")
                st.markdown(st.session_state.gap_report)
                st.download_button(
                    "⬇️ Download report (.md)",
                    data=st.session_state.gap_report,
                    file_name="gap_analysis_report.md",
                    mime="text/markdown",
                )


# ─── TAB 3: Originality Check ─────────────────────────────────────────────────
with tab_orig:
    st.subheader("Check a draft for overlap")
    st.caption("Compares your draft against your uploaded library — not the full published literature.")

    if not _needs_kb_guard():
        draft_file = st.file_uploader("Upload your draft (PDF)", type=["pdf"], key="draft")

        if draft_file and st.button("🔎 Check originality", type="primary"):
            st.session_state.originality_report = None
            draft_bytes = draft_file.read()
            with st.spinner("Comparing against your library…"):
                try:
                    report = check_draft(draft_bytes, STORE_DIR)
                    agent_report = run_plagiarism_agent(
                        flagged_results=[
                            {
                                "draft_text":           f.draft_text,
                                "matched_text":         f.matched_text,
                                "matched_filename":     f.matched_filename,
                                "matched_page":         f.matched_page,
                                "semantic_similarity":  f.semantic_similarity,
                                "lexical_score":        f.lexical_score,
                                "label":                f.label,
                            }
                            for f in report.flagged
                        ],
                        overall_pct=report.overall_overlap_pct,
                        total_chunks=report.total_chunks,
                        model=MODEL,
                    )
                    st.session_state.originality_report = {
                        "report": report, "agent_report": agent_report
                    }
                except ValueError as exc:
                    st.error(str(exc))
                except Exception:
                    st.error("The check didn't finish. Please try again.")

        if st.session_state.originality_report:
            data         = st.session_state.originality_report
            report       = data["report"]
            agent_report = data["agent_report"]

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Sections", report.total_chunks)
            c2.metric("Overlap",   report.overlap_count)
            c3.metric("Paraphrase", report.paraphrase_count)
            c4.metric("Original",  report.original_count)

            pct = report.overall_overlap_pct
            st.progress(min(pct / 100, 1.0), text=f"Estimated overlap: {pct:.1f}%")
            if pct < 15:
                st.success("Looks largely original against your library.")
            elif pct < 40:
                st.warning("Some overlap detected — review the flagged passages.")
            else:
                st.error("Significant overlap — careful revision recommended.")

            st.markdown("---")
            st.markdown(agent_report)

            if report.flagged:
                with st.expander(f"📑 View {len(report.flagged)} flagged passage(s)"):
                    for i, f in enumerate(report.flagged, 1):
                        icon = "🔴" if f.label == "overlap" else "🟡"
                        st.markdown(
                            f"**{icon} [{i}] {f.label.upper()}** — "
                            f"Similarity {f.semantic_similarity:.2f} · "
                            f"Text match {f.lexical_score:.0f}/100"
                        )
                        col_a, col_b = st.columns(2)
                        with col_a:
                            st.markdown("**Your draft:**")
                            st.info(f.draft_text[:400])
                        with col_b:
                            st.markdown(f"**Matched:** {f.matched_filename}, p.{f.matched_page}")
                            st.warning(f.matched_text[:400])
                        st.markdown("---")
