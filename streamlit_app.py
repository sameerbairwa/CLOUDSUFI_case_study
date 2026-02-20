"""
Streamlit RAG Application — CLOUDSUFI Case Study

Run:  python -m streamlit run streamlit_app.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Bootstrap: load .env BEFORE any other app import
# ---------------------------------------------------------------------------
from dotenv import load_dotenv
load_dotenv()

import streamlit as st

# Page config MUST be the very first st.* call
st.set_page_config(
    page_title="📚 RAG PDF Q&A — CLOUDSUFI",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Local modules (after dotenv so env vars are available)
from ingest import ingest_pdf, collection_stats, get_collection, reset_collection
from rag_pipeline import retrieve_and_answer
from embeddings import warmup_local_model, get_embed_provider
from utils import get_logger, truncate

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Pre-load embedding model only if using local provider
# ---------------------------------------------------------------------------

if get_embed_provider() == "local":
    @st.cache_resource(show_spinner="🧠 Loading embedding model…")
    def _init_embedding_model():
        return warmup_local_model()
    _init_embedding_model()

# ---------------------------------------------------------------------------
# Custom CSS for premium look
# ---------------------------------------------------------------------------

st.markdown("""
<style>
    /* --- Google Font --- */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    
    /* --- Main header gradient --- */
    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        font-size: 2.2rem;
        font-weight: 700;
        margin-bottom: 0.2rem;
    }
    
    .sub-header {
        color: #8b8fa3;
        font-size: 1rem;
        margin-bottom: 1.5rem;
    }
    
    /* --- Answer card --- */
    .answer-card {
        background: linear-gradient(145deg, #1a1a2e, #16213e);
        border: 1px solid #334155;
        border-radius: 16px;
        padding: 1.5rem 2rem;
        margin: 1rem 0;
        color: #e2e8f0;
        line-height: 1.7;
        box-shadow: 0 4px 24px rgba(0,0,0,0.15);
    }
    
    /* --- Citation chip --- */
    .citation-chip {
        display: inline-flex;
        align-items: center;
        gap: 0.4rem;
        background: rgba(102, 126, 234, 0.15);
        border: 1px solid rgba(102, 126, 234, 0.3);
        border-radius: 8px;
        padding: 0.5rem 0.85rem;
        margin: 0.3rem 0.15rem;
        font-size: 0.85rem;
        color: #94a3b8;
        transition: all 0.2s ease;
    }
    .citation-chip:hover {
        background: rgba(102, 126, 234, 0.25);
        border-color: rgba(102, 126, 234, 0.5);
    }
    
    /* --- Stats pill --- */
    .stat-pill {
        background: rgba(102, 126, 234, 0.12);
        border: 1px solid rgba(102, 126, 234, 0.25);
        border-radius: 20px;
        padding: 0.35rem 0.9rem;
        font-size: 0.8rem;
        color: #94a3b8;
        display: inline-block;
        margin: 0.15rem;
    }
    
    /* --- Sidebar  --- */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f0f1a 0%, #1a1a2e 100%);
    }
    
    /* --- Buttons --- */
    .stButton > button {
        border-radius: 10px;
        font-weight: 600;
        transition: all 0.2s ease;
    }
    .stButton > button:hover {
        transform: translateY(-1px);
        box-shadow: 0 4px 12px rgba(102, 126, 234, 0.3);
    }
    
    /* --- Expander --- */
    .streamlit-expanderHeader {
        font-weight: 500;
        font-size: 0.9rem;
    }
    
    /* --- Chunk card --- */
    .chunk-card {
        background: rgba(30, 30, 50, 0.6);
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 1rem 1.2rem;
        margin: 0.5rem 0;
        font-size: 0.85rem;
        color: #cbd5e1;
    }
    .chunk-header {
        color: #667eea;
        font-weight: 600;
        margin-bottom: 0.4rem;
    }
    .chunk-score {
        float: right;
        background: rgba(99, 102, 241, 0.2);
        padding: 0.15rem 0.5rem;
        border-radius: 6px;
        font-size: 0.75rem;
        color: #a5b4fc;
    }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Defaults (no UI controls — keeps the interface clean)
# ---------------------------------------------------------------------------

chunk_size = 1000
chunk_overlap = 200
top_k = 6
embed_provider = "local"

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

with st.sidebar:
    st.markdown("### 📁 Upload PDFs")
    st.markdown("---")

    uploaded_files = st.file_uploader(
        "Select 1–3 PDF files",
        type=["pdf"],
        accept_multiple_files=True,
        key="pdf_uploader",
    )
    if uploaded_files and len(uploaded_files) > 3:
        st.warning("⚠️ Maximum 3 PDFs allowed. Only the first 3 will be used.")
        uploaded_files = uploaded_files[:3]

    st.markdown("---")

    # Ingest button
    ingest_btn = st.button(
        "🚀 Ingest Documents",
        use_container_width=True,
        type="primary",
        disabled=not uploaded_files,
    )

    # Collection stats
    st.markdown("---")
    st.markdown("#### 📊 Collection Info")
    try:
        stats = collection_stats()
        st.markdown(
            f'<span class="stat-pill">📦 {stats["total_chunks"]} chunks stored</span>',
            unsafe_allow_html=True,
        )
    except Exception:
        st.markdown('<span class="stat-pill">📦 No collection yet</span>', unsafe_allow_html=True)

    # Clear / new session button
    st.markdown("---")
    if st.button("🗑️ Clear All & Start Fresh", use_container_width=True):
        reset_collection()
        for key in ["last_answer", "last_question", "last_chunks"]:
            st.session_state.pop(key, None)
        st.rerun()

# ---------------------------------------------------------------------------
# Ingestion logic (sidebar button)
# ---------------------------------------------------------------------------

if ingest_btn and uploaded_files:
    os.environ["EMBED_PROVIDER"] = embed_provider  # dynamic override
    total_chunks = 0
    for file in uploaded_files:
        progress_placeholder = st.sidebar.empty()

        def _progress(current, total, msg):
            progress_placeholder.markdown(msg)

        raw = file.read()
        file.seek(0)
        n_chunks = ingest_pdf(
            raw,
            file.name,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            embed_provider=embed_provider,
            progress_callback=_progress,
        )
        total_chunks += n_chunks

    st.sidebar.success(f"✅ Ingestion complete — {total_chunks} new chunks indexed.")
    st.rerun()

# ---------------------------------------------------------------------------
# Main panel
# ---------------------------------------------------------------------------

st.markdown('<p class="main-header">📚 RAG PDF Q&A</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="sub-header">Upload PDFs, ingest them, then ask questions — answers are grounded in your documents with citations.</p>',
    unsafe_allow_html=True,
)

# Check collection readiness
try:
    stats = collection_stats()
    has_docs = stats["total_chunks"] > 0
except Exception:
    has_docs = False

if not has_docs:
    st.info("👈 Upload PDFs in the sidebar and click **Ingest Documents** to get started.")

# Question input
col1, col2 = st.columns([5, 1])
with col1:
    question = st.text_input(
        "💬 Ask a question about your documents",
        placeholder="e.g. What is the objective of this case study?",
        key="question_input",
        label_visibility="visible",
    )
with col2:
    st.markdown("<br>", unsafe_allow_html=True)
    ask_btn = st.button("🔎 Ask", type="primary", use_container_width=True, key="ask_btn")

# ---------------------------------------------------------------------------
# Answer display — persisted in session_state across refreshes
# ---------------------------------------------------------------------------

# Initialise session state for answer persistence
if "last_answer" not in st.session_state:
    st.session_state.last_answer = None
    st.session_state.last_question = None
    st.session_state.last_chunks = None

if ask_btn and question:
    if not has_docs:
        st.error("❌ No documents ingested. Upload and ingest PDFs first.")
    else:
        os.environ["EMBED_PROVIDER"] = embed_provider
        with st.spinner("🔍 Retrieving and generating answer…"):
            result = retrieve_and_answer(
                question,
                top_k=top_k,
                embed_provider=embed_provider,
            )
        # Persist to session state
        st.session_state.last_answer = result["answer_text"]
        st.session_state.last_question = question
        st.session_state.last_chunks = result["retrieved_chunks"]

# Render from session state (survives refresh)
if st.session_state.last_answer:
    answer = st.session_state.last_answer
    chunks = st.session_state.last_chunks or []
    asked_q = st.session_state.last_question or ""

    st.markdown(f"**🗨️ Question:** {asked_q}")

    # --- Answer card ---
    st.markdown("### 💡 Answer")
    st.markdown(f'<div class="answer-card">{answer}</div>', unsafe_allow_html=True)

    # --- Citations ---
    if chunks:
        st.markdown("### 📌 Citations")
        for i, chunk in enumerate(chunks, 1):
            meta = chunk["metadata"]
            short_quote = truncate(chunk["text"], 40)
            source = meta.get("source_file", "unknown")
            page = meta.get("page", "?")

            with st.expander(f"📄 {source} — Page {page}  •  \"{short_quote}\""):
                st.markdown(f"**File:** `{source}`")
                st.markdown(f"**Page:** {page}")
                st.markdown(f"**Chunk ID:** {meta.get('chunk_id', '—')}")
                st.markdown("**Full text:**")
                st.text(chunk["text"])

    # --- Developer section ---
    with st.expander("🛠️ Developer — Retrieved Chunks & Scores"):
        if not chunks:
            st.write("No chunks retrieved.")
        else:
            for i, chunk in enumerate(chunks, 1):
                meta = chunk["metadata"]
                distance = chunk.get("distance", None)
                similarity = f"{1 - distance:.4f}" if distance is not None else "n/a"
                dist_str = f"{distance:.4f}" if distance is not None else "n/a"
                chunk_preview = chunk['text'][:300] + ('…' if len(chunk['text']) > 300 else '')
                st.markdown(
                    f"""
<div class="chunk-card">
    <span class="chunk-score">similarity: {similarity} | distance: {dist_str}</span>
    <div class="chunk-header">[{i}] {meta.get('source_file', '?')} — page {meta.get('page', '?')}</div>
    <code>{chunk_preview}</code>
</div>
                    """,
                    unsafe_allow_html=True,
                )

# ---------------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------------

st.markdown("---")
st.markdown(
    '<p style="text-align:center; color:#64748b; font-size:0.8rem;">'
    'Built with Streamlit • Groq • ChromaDB • sentence-transformers'
    '</p>',
    unsafe_allow_html=True,
)
