"""
app.py
─────────────────────────────────────────────────────
PDF Analyzer AI Agent — main Streamlit application.
Claude/ChatGPT-style dark UI.
100% local. Zero paid API.
"""

import os
import logging
import tempfile
from pathlib import Path

import streamlit as st

# ── Page config — must be first Streamlit call ─────────────────────────────
st.set_page_config(
    page_title="PDF Analyzer AI",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Local imports ──────────────────────────────────────────────────────────
from pdf_processor import extract_text_from_pdf, get_text_stats
from chunker import chunk_document
from retriever import VectorRetriever
from analyzer import (
    generate_short_summary,
    generate_detailed_summary,
    generate_section_breakdown,
    generate_concept_breakdown,
    generate_deep_reasoning,
    answer_question,
)
from mcq_generator import generate_mcqs
from llm_engine import get_backend_info

logging.basicConfig(level=logging.INFO)

# ─────────────────────────────────────────────────────────────────────────────
# Custom CSS — dark modern theme
# ─────────────────────────────────────────────────────────────────────────────

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

/* ── Root ── */
html, body, [data-testid="stAppViewContainer"] {
    background: #0d1117 !important;
    color: #c9d1d9;
    font-family: 'Inter', sans-serif;
}
[data-testid="stSidebar"] {
    background: #161b22 !important;
    border-right: 1px solid #21262d;
}
[data-testid="stSidebar"] * { color: #8b949e !important; }
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3,
[data-testid="stSidebar"] strong { color: #e6edf3 !important; }

/* ── Header ── */
.app-header {
    padding: 1rem 0 1.25rem 0;
    border-bottom: 1px solid #21262d;
    margin-bottom: 1.5rem;
}
.app-title {
    font-size: 1.75rem;
    font-weight: 700;
    color: #e6edf3;
    letter-spacing: -0.025em;
    line-height: 1.2;
}
.app-sub {
    font-size: 0.8rem;
    color: #484f58;
    margin-top: 0.3rem;
    letter-spacing: 0.03em;
}

/* ── Backend badge ── */
.backend-badge {
    display: inline-block;
    padding: 0.2rem 0.6rem;
    border-radius: 999px;
    font-size: 0.72rem;
    font-weight: 600;
    background: #161b22;
    border: 1px solid #21262d;
    color: #7d8590;
    margin-top: 0.5rem;
}

/* ── Tabs ── */
.stTabs [data-baseweb="tab-list"] {
    gap: 0;
    background: #161b22;
    border-radius: 8px;
    padding: 3px;
    border: 1px solid #21262d;
}
.stTabs [data-baseweb="tab"] {
    background: transparent;
    border-radius: 6px;
    color: #484f58;
    font-size: 0.85rem;
    font-weight: 500;
    padding: 0.45rem 1.1rem;
    border: none;
    transition: all 0.15s;
}
.stTabs [aria-selected="true"] {
    background: #21262d !important;
    color: #e6edf3 !important;
    font-weight: 600 !important;
}

/* ── Stat cards ── */
.stat-row { display: flex; gap: 0.75rem; margin: 1rem 0; flex-wrap: wrap; }
.stat-card {
    flex: 1;
    min-width: 100px;
    background: #161b22;
    border: 1px solid #21262d;
    border-radius: 10px;
    padding: 0.85rem 1rem;
    text-align: center;
}
.stat-num { font-size: 1.5rem; font-weight: 700; color: #58a6ff; line-height: 1; }
.stat-lbl { font-size: 0.68rem; color: #484f58; text-transform: uppercase; letter-spacing: 0.06em; margin-top: 0.3rem; }

/* ── Content panel ── */
.content-panel {
    background: #161b22;
    border: 1px solid #21262d;
    border-radius: 10px;
    padding: 1.4rem 1.6rem;
    margin: 0.75rem 0;
    line-height: 1.75;
    color: #c9d1d9;
    font-size: 0.9rem;
}
.content-panel h1,
.content-panel h2,
.content-panel h3 { color: #e6edf3; margin-top: 1rem; }
.content-panel strong { color: #e6edf3; }
.content-panel code {
    background: #0d1117;
    padding: 0.1em 0.35em;
    border-radius: 4px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.82em;
}

/* ── Chat ── */
.chat-wrap {
    display: flex;
    flex-direction: column;
    gap: 0.9rem;
    padding: 0.5rem 0 1.5rem 0;
    max-height: 540px;
    overflow-y: auto;
    scroll-behavior: smooth;
}
.msg-user { display: flex; justify-content: flex-end; }
.bubble-user {
    background: #1f6feb;
    color: #fff;
    border-radius: 18px 18px 4px 18px;
    padding: 0.7rem 1.1rem;
    max-width: 75%;
    font-size: 0.875rem;
    line-height: 1.6;
}
.msg-ai { display: flex; gap: 0.6rem; align-items: flex-start; }
.ai-icon {
    width: 30px; height: 30px;
    border-radius: 50%;
    background: linear-gradient(135deg, #1f6feb 0%, #8957e5 100%);
    display: flex; align-items: center; justify-content: center;
    font-size: 0.7rem; color: #fff; font-weight: 700;
    flex-shrink: 0; margin-top: 2px;
}
.bubble-ai {
    background: #161b22;
    color: #c9d1d9;
    border: 1px solid #21262d;
    border-radius: 4px 18px 18px 18px;
    padding: 0.7rem 1.1rem;
    max-width: 80%;
    font-size: 0.875rem;
    line-height: 1.65;
}
.bubble-ai strong { color: #e6edf3; }

/* ── MCQ card ── */
.mcq-card {
    background: #161b22;
    border: 1px solid #21262d;
    border-radius: 10px;
    padding: 1.2rem 1.4rem;
    margin-bottom: 0.85rem;
}
.mcq-q { font-weight: 600; color: #e6edf3; font-size: 0.92rem; margin-bottom: 0.7rem; }
.opt { padding: 0.35rem 0.75rem; border-radius: 6px; font-size: 0.85rem; margin: 0.2rem 0; }
.opt-correct { background: #0a3622; color: #3fb950; border-left: 3px solid #3fb950; }
.opt-wrong   { background: transparent; color: #484f58; }
.explain {
    background: #0d1117;
    border-left: 3px solid #1f6feb;
    padding: 0.55rem 0.85rem;
    margin-top: 0.75rem;
    border-radius: 0 6px 6px 0;
    font-size: 0.8rem;
    color: #79c0ff;
    line-height: 1.55;
}
.diff-tag {
    display: inline-block;
    padding: 0.1rem 0.5rem;
    border-radius: 999px;
    font-size: 0.68rem;
    font-weight: 700;
    letter-spacing: 0.04em;
    margin-left: 0.5rem;
}
.diff-easy   { background: #0a3622; color: #3fb950; }
.diff-medium { background: #2d1f00; color: #e3b341; }
.diff-hard   { background: #3d0014; color: #f85149; }

/* ── Sidebar doc box ── */
.doc-box {
    background: #0d1117;
    border: 1px solid #21262d;
    border-radius: 8px;
    padding: 0.85rem 1rem;
    margin: 0.5rem 0;
    font-size: 0.8rem;
}
.doc-box .lbl { color: #484f58; }
.doc-box .val { color: #8b949e; font-weight: 500; }

/* ── Buttons ── */
div.stButton > button {
    width: 100%;
    border-radius: 8px;
    border: 1px solid #21262d;
    background: #161b22;
    color: #8b949e;
    font-size: 0.85rem;
    font-weight: 500;
    transition: all 0.15s ease;
    padding: 0.5rem 1rem;
}
div.stButton > button:hover {
    background: #1f6feb;
    border-color: #1f6feb;
    color: #fff;
}
div.stButton > button:active { transform: scale(0.98); }

/* ── Inputs ── */
.stTextInput > div > div > input,
.stTextArea textarea {
    background: #161b22 !important;
    border: 1px solid #21262d !important;
    color: #e6edf3 !important;
    border-radius: 8px !important;
    font-size: 0.875rem !important;
}
.stTextInput > div > div > input:focus,
.stTextArea textarea:focus {
    border-color: #1f6feb !important;
    box-shadow: 0 0 0 2px rgba(31,111,235,0.2) !important;
}

/* ── Upload ── */
[data-testid="stFileUploader"] {
    background: #161b22;
    border: 1.5px dashed #21262d;
    border-radius: 10px;
}
[data-testid="stFileUploader"]:hover { border-color: #1f6feb; }

/* ── Misc ── */
.stSpinner > div { border-top-color: #1f6feb !important; }
.stProgress > div > div { background: linear-gradient(90deg,#1f6feb,#8957e5); }
hr { border-color: #21262d !important; }
::-webkit-scrollbar { width: 4px; height: 4px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb { background: #21262d; border-radius: 4px; }
.stAlert { border-radius: 8px !important; }
[data-testid="stMarkdownContainer"] h1,
[data-testid="stMarkdownContainer"] h2,
[data-testid="stMarkdownContainer"] h3 { color: #e6edf3; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# Session state
# ─────────────────────────────────────────────────────────────────────────────

def _init():
    defaults = {
        "extraction": None,
        "chunks": None,
        "retriever": None,
        "stats": None,
        "short_summary": "",
        "detailed_summary": "",
        "section_breakdown": "",
        "concepts": "",
        "deep_reasoning": "",
        "mcqs": [],
        "chat_history": [],
        "analysis_done": False,
        "mcqs_done": False,
        "deep_done": False,
        "indexed": False,
        "uploaded_name": "",
        "tmp_path": "",
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

_init()


def _reset():
    for k in list(st.session_state.keys()):
        if k not in ("uploaded_name", "tmp_path"):
            del st.session_state[k]
    _init()


# ─────────────────────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown(
        '<div style="font-size:1.25rem;font-weight:700;color:#e6edf3;padding:0.5rem 0 0.75rem">'
        '📄 PDF Analyzer AI</div>',
        unsafe_allow_html=True,
    )

    # LLM backend badge
    backend_info = get_backend_info()
    st.markdown(f'<div class="backend-badge">{backend_info}</div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    uploaded_file = st.file_uploader("Upload PDF", type=["pdf"], help="Supports 100+ page PDFs")

    # Detect new file
    if uploaded_file:
        if st.session_state.uploaded_name != uploaded_file.name:
            _reset()
            st.session_state.uploaded_name = uploaded_file.name
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                tmp.write(uploaded_file.read())
                st.session_state.tmp_path = tmp.name

    # Doc info box
    if st.session_state.stats:
        s = st.session_state.stats
        st.markdown(
            f'<div class="doc-box">'
            f'<div><span class="lbl">File  </span><span class="val">{s["filename"][:26]}</span></div>'
            f'<div><span class="lbl">Pages </span><span class="val">{s["total_pages"]}</span></div>'
            f'<div><span class="lbl">Words </span><span class="val">{s["total_words"]:,}</span></div>'
            f'<div><span class="lbl">Chunks</span><span class="val">{st.session_state.retriever.num_chunks if st.session_state.retriever else "—"}</span></div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    st.divider()

    has_file = bool(uploaded_file)
    btn_analyze = st.button("🔍 Analyze PDF",     disabled=not has_file, use_container_width=True)
    btn_mcq     = st.button("🧩 Generate MCQs",   disabled=not has_file, use_container_width=True)
    btn_deep    = st.button("🧠 Deep Dive",        disabled=not has_file, use_container_width=True)

    st.divider()
    num_mcqs = st.slider("MCQ count", 10, 50, 20, 5) if has_file else 20

    st.divider()
    st.markdown(
        '<div style="font-size:0.72rem;color:#30363d;text-align:center">'
        'Local AI · No API · No cloud</div>',
        unsafe_allow_html=True,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Header
# ─────────────────────────────────────────────────────────────────────────────

st.markdown(
    '<div class="app-header">'
    '<div class="app-title">PDF Analyzer AI Agent</div>'
    '<div class="app-sub">DEEP ANALYSIS &nbsp;·&nbsp; CONCEPT BREAKDOWN &nbsp;·&nbsp; MCQ ENGINE &nbsp;·&nbsp; RAG CHAT &nbsp;·&nbsp; 100% LOCAL</div>'
    '</div>',
    unsafe_allow_html=True,
)


# ─────────────────────────────────────────────────────────────────────────────
# Auto-process PDF on upload
# ─────────────────────────────────────────────────────────────────────────────

if uploaded_file and st.session_state.extraction is None and st.session_state.tmp_path:
    with st.spinner("📖 Extracting text from PDF…"):
        try:
            extraction = extract_text_from_pdf(st.session_state.tmp_path)
            st.session_state.extraction = extraction
            st.session_state.stats = get_text_stats(extraction)
        except Exception as e:
            st.error(f"❌ PDF extraction failed: {e}")
            st.stop()

    with st.spinner("⚙️ Building semantic index (SentenceTransformers + FAISS)…"):
        try:
            chunks = chunk_document(
                extraction["pages"], chunk_size=600, overlap=120
            )
            st.session_state.chunks = chunks

            retriever = VectorRetriever(model_name="all-MiniLM-L6-v2")
            retriever.build_index(chunks)
            st.session_state.retriever = retriever
            st.session_state.indexed = True
        except Exception as e:
            st.error(f"❌ Indexing failed: {e}")
            st.stop()

    st.success(f"✅ Ready — {st.session_state.retriever.num_chunks} semantic chunks indexed.")


# ─────────────────────────────────────────────────────────────────────────────
# Button actions
# ─────────────────────────────────────────────────────────────────────────────

if btn_analyze and st.session_state.extraction:
    extraction = st.session_state.extraction
    meta = extraction["metadata"]

    prog = st.progress(0, text="Generating short summary…")
    st.session_state.short_summary = generate_short_summary(extraction["full_text"], meta)
    prog.progress(25, text="Generating detailed summary…")
    st.session_state.detailed_summary = generate_detailed_summary(extraction["full_text"], meta)
    prog.progress(55, text="Analysing document sections…")
    st.session_state.section_breakdown = generate_section_breakdown(extraction["full_text"])
    prog.progress(80, text="Breaking down concepts…")
    st.session_state.concepts = generate_concept_breakdown(extraction["full_text"])
    prog.progress(100, text="Done!")
    st.session_state.analysis_done = True
    prog.empty()
    st.success("✅ Analysis complete!")

if btn_mcq and st.session_state.extraction:
    easy   = max(1, int(num_mcqs * 0.30))
    hard   = max(1, int(num_mcqs * 0.30))
    medium = num_mcqs - easy - hard

    with st.spinner(f"🧩 Generating {num_mcqs} MCQs (easy={easy}, medium={medium}, hard={hard})…"):
        try:
            mcqs = generate_mcqs(
                st.session_state.extraction["full_text"],
                num_questions=num_mcqs,
                difficulty_split={"easy": easy, "medium": medium, "hard": hard},
            )
            st.session_state.mcqs = mcqs
            st.session_state.mcqs_done = True
            st.success(f"✅ {len(mcqs)} MCQs generated!")
        except Exception as e:
            st.error(f"MCQ generation failed: {e}")

if btn_deep and st.session_state.extraction:
    with st.spinner("🧠 Running deep reasoning analysis…"):
        try:
            st.session_state.deep_reasoning = generate_deep_reasoning(
                st.session_state.extraction["full_text"]
            )
            st.session_state.deep_done = True
            st.success("✅ Deep analysis complete!")
        except Exception as e:
            st.error(f"Deep analysis failed: {e}")


# ─────────────────────────────────────────────────────────────────────────────
# Tabs
# ─────────────────────────────────────────────────────────────────────────────

tab_summary, tab_concepts, tab_mcqs, tab_chat = st.tabs([
    "📌 Summary", "💡 Concepts", "🧩 MCQs", "💬 Chat"
])


# ── SUMMARY ──────────────────────────────────────────────────────────────────
with tab_summary:
    if not uploaded_file:
        st.markdown(
            '<div class="content-panel" style="text-align:center;padding:3rem;color:#30363d">'
            '<div style="font-size:2.5rem">📄</div>'
            '<div style="margin-top:0.75rem;font-size:0.95rem">Upload a PDF in the sidebar to get started</div>'
            '</div>',
            unsafe_allow_html=True,
        )
    else:
        if st.session_state.stats:
            s = st.session_state.stats
            st.markdown(
                f'<div class="stat-row">'
                f'<div class="stat-card"><div class="stat-num">📄 {s["total_pages"]}</div><div class="stat-lbl">Pages</div></div>'
                f'<div class="stat-card"><div class="stat-num">📖 {s["total_words"]:,}</div><div class="stat-lbl">Words</div></div>'
                f'<div class="stat-card"><div class="stat-num">✅ {s["readable_pages"]}</div><div class="stat-lbl">Readable</div></div>'
                f'<div class="stat-card"><div class="stat-num">📊 {s["avg_words_per_page"]}</div><div class="stat-lbl">Avg W/Page</div></div>'
                f'</div>',
                unsafe_allow_html=True,
            )

        if not st.session_state.analysis_done:
            st.info("👈 Click **Analyze PDF** in the sidebar to generate summaries.")
        else:
            st.markdown("### 🔹 Quick Summary")
            st.markdown(
                f'<div class="content-panel">{st.session_state.short_summary}</div>',
                unsafe_allow_html=True,
            )
            st.markdown("### 📝 Detailed Summary")
            st.markdown(
                f'<div class="content-panel">{st.session_state.detailed_summary}</div>',
                unsafe_allow_html=True,
            )
            st.markdown("### 🗂️ Section Breakdown")
            st.markdown(
                f'<div class="content-panel">{st.session_state.section_breakdown}</div>',
                unsafe_allow_html=True,
            )


# ── CONCEPTS ──────────────────────────────────────────────────────────────────
with tab_concepts:
    if not uploaded_file:
        st.info("Upload a PDF first.")
    elif not st.session_state.analysis_done and not st.session_state.deep_done:
        st.info("👈 Click **Analyze PDF** for concepts, or **Deep Dive** for reasoning.")
    else:
        if st.session_state.concepts:
            st.markdown("### 💡 Concept Breakdown")
            st.markdown(
                f'<div class="content-panel">{st.session_state.concepts}</div>',
                unsafe_allow_html=True,
            )
        if st.session_state.deep_reasoning:
            st.divider()
            st.markdown("### 🧠 Deep Reasoning Analysis")
            st.markdown(
                f'<div class="content-panel">{st.session_state.deep_reasoning}</div>',
                unsafe_allow_html=True,
            )


# ── MCQs ──────────────────────────────────────────────────────────────────────
with tab_mcqs:
    if not uploaded_file:
        st.info("Upload a PDF first.")
    elif not st.session_state.mcqs_done:
        st.info("👈 Click **Generate MCQs** in the sidebar.")
    else:
        mcqs = st.session_state.mcqs
        if not mcqs:
            st.warning("No MCQs generated. Try again.")
        else:
            # Controls
            c1, c2, c3 = st.columns([2, 2, 2])
            with c1:
                diff_filter = st.selectbox(
                    "Difficulty",
                    ["All", "easy", "medium", "hard"],
                    format_func=lambda x: {
                        "All":    "All Difficulties",
                        "easy":   "🟢 Easy",
                        "medium": "🟡 Medium",
                        "hard":   "🔴 Hard",
                    }[x],
                )
            with c2:
                show_answers = st.toggle("Show Answers & Explanations", value=True)
            with c3:
                counts = {d: sum(1 for q in mcqs if q.get("difficulty") == d) for d in ["easy","medium","hard"]}
                st.markdown(
                    f'<div style="padding-top:1.8rem;font-size:0.8rem;">'
                    f'🟢 {counts["easy"]} &nbsp; 🟡 {counts["medium"]} &nbsp; 🔴 {counts["hard"]} &nbsp;|&nbsp; Total: <strong>{len(mcqs)}</strong>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

            st.divider()

            filtered = mcqs if diff_filter == "All" else [q for q in mcqs if q.get("difficulty") == diff_filter]

            for q in filtered:
                diff  = q.get("difficulty", "medium")
                d_cls = f"diff-{diff}"
                d_lbl = {"easy":"EASY","medium":"MEDIUM","hard":"HARD"}.get(diff,"")

                with st.expander(f"Q{q['id']}. {q['question']}", expanded=False):
                    for key, val in q["options"].items():
                        is_correct = key == q["answer"] and show_answers
                        cls = "opt-correct" if is_correct else "opt-wrong"
                        mark = "✅ " if is_correct else f"{key}. "
                        st.markdown(
                            f'<div class="opt {cls}">{mark}{val}</div>',
                            unsafe_allow_html=True,
                        )
                    if show_answers:
                        st.markdown(
                            f'<div class="explain">💡 <strong>Answer: {q["answer"]}</strong> — {q["explanation"]}</div>',
                            unsafe_allow_html=True,
                        )
                    st.markdown(
                        f'<span class="diff-tag {d_cls}">{d_lbl}</span>',
                        unsafe_allow_html=True,
                    )


# ── CHAT ──────────────────────────────────────────────────────────────────────
with tab_chat:
    if not uploaded_file:
        st.markdown(
            '<div class="content-panel" style="text-align:center;padding:3rem;color:#30363d">'
            '<div style="font-size:2.5rem">💬</div>'
            '<div style="margin-top:0.75rem">Upload a PDF to start chatting with it</div>'
            '</div>',
            unsafe_allow_html=True,
        )
    elif not st.session_state.indexed:
        st.info("⏳ Waiting for indexing…")
    else:
        # Render existing messages
        if st.session_state.chat_history:
            html = '<div class="chat-wrap">'
            for msg in st.session_state.chat_history:
                if msg["role"] == "user":
                    html += (
                        f'<div class="msg-user">'
                        f'<div class="bubble-user">{msg["content"]}</div>'
                        f'</div>'
                    )
                else:
                    content = msg["content"].replace("\n", "<br>")
                    html += (
                        f'<div class="msg-ai">'
                        f'<div class="ai-icon">AI</div>'
                        f'<div class="bubble-ai">{content}</div>'
                        f'</div>'
                    )
            html += "</div>"
            st.markdown(html, unsafe_allow_html=True)

        # Quick-start suggestion chips
        if not st.session_state.chat_history:
            st.markdown(
                '<div style="color:#484f58;font-size:0.8rem;margin:0.75rem 0 0.5rem">💡 Suggested questions:</div>',
                unsafe_allow_html=True,
            )
            suggestions = [
                "What is the main topic of this document?",
                "What are the key findings or conclusions?",
                "Explain the methodology or approach used.",
                "What are the limitations or assumptions?",
                "Who is the target audience for this document?",
                "Summarise the most important section.",
            ]
            cols = st.columns(3)
            for i, sug in enumerate(suggestions):
                with cols[i % 3]:
                    if st.button(sug, key=f"s{i}", use_container_width=True):
                        st.session_state["_pending"] = sug
                        st.rerun()

        # Chat input
        user_input = st.chat_input("Ask anything about this document…")

        # Handle suggestion button press
        if "_pending" in st.session_state:
            user_input = st.session_state.pop("_pending")

        if user_input and user_input.strip():
            st.session_state.chat_history.append({"role": "user", "content": user_input})

            with st.spinner("Thinking…"):
                retriever: VectorRetriever = st.session_state.retriever
                context = retriever.get_context(user_input, top_k=6, max_chars=4000)
                answer  = answer_question(
                    question=user_input,
                    context=context,
                    chat_history=st.session_state.chat_history[:-1],
                )

            st.session_state.chat_history.append({"role": "assistant", "content": answer})
            st.rerun()

        # Clear chat
        if st.session_state.chat_history:
            if st.button("🗑️ Clear conversation", key="clr"):
                st.session_state.chat_history = []
                st.rerun()