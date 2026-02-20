"""
Document ingestion pipeline (ephemeral / session-based).

Loads PDFs → extracts page-level text → chunks → embeds → stores in an
in-memory ChromaDB client.  Nothing is persisted to disk — each new
browser session starts fresh.
"""

from __future__ import annotations

import uuid
from typing import Dict, List, Tuple

import chromadb
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from embeddings import get_embeddings
from utils import file_content_hash, get_logger

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# ChromaDB helpers — ephemeral (in-memory)
# ---------------------------------------------------------------------------

_COLLECTION_NAME = "documents"

# Module-level ephemeral client (shared across the Streamlit session)
_chroma_client: chromadb.ClientAPI | None = None
_ingested_hashes: set[str] = set()  # in-memory dedup tracker


def _get_chroma_client() -> chromadb.ClientAPI:
    """Return a shared in-memory ChromaDB client."""
    global _chroma_client
    if _chroma_client is None:
        logger.info("Creating ephemeral (in-memory) ChromaDB client.")
        _chroma_client = chromadb.EphemeralClient()
    return _chroma_client


def reset_collection() -> None:
    """Delete and recreate the collection (used on new session / clear)."""
    global _chroma_client, _ingested_hashes
    client = _get_chroma_client()
    try:
        client.delete_collection(_COLLECTION_NAME)
    except Exception:
        pass
    _chroma_client = chromadb.EphemeralClient()
    _ingested_hashes.clear()
    logger.info("ChromaDB collection reset.")


def get_collection() -> chromadb.Collection:
    """Return (or create) the *documents* collection."""
    client = _get_chroma_client()
    return client.get_or_create_collection(
        name=_COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


# ---------------------------------------------------------------------------
# PDF loading
# ---------------------------------------------------------------------------

def _extract_pages(pdf_bytes: bytes, filename: str) -> List[Dict]:
    """
    Extract text page-by-page from in-memory PDF bytes.

    Returns list of dicts with keys: ``page`` (1-indexed), ``text``.
    """
    import io
    reader = PdfReader(io.BytesIO(pdf_bytes))
    pages = []
    for idx, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        if text.strip():
            pages.append({"page": idx + 1, "text": text})
    logger.info("Extracted %d non-empty pages from %s", len(pages), filename)
    return pages


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------

def _chunk_pages(
    pages: List[Dict],
    filename: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> List[Dict]:
    """
    Split each page's text into overlapping chunks, preserving metadata.

    Each chunk dict contains:
        text, source_file, page, chunk_id, char_start, char_end
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
    )

    chunks: List[Dict] = []
    global_chunk_id = 0
    for page_info in pages:
        page_text = page_info["text"]
        page_num = page_info["page"]
        splits = splitter.split_text(page_text)

        char_cursor = 0
        for split_text in splits:
            char_start = page_text.find(split_text, char_cursor)
            if char_start == -1:
                char_start = char_cursor
            char_end = char_start + len(split_text)

            chunks.append({
                "text": split_text,
                "source_file": filename,
                "page": page_num,
                "chunk_id": global_chunk_id,
                "char_start": char_start,
                "char_end": char_end,
            })
            global_chunk_id += 1
            char_cursor = max(char_cursor, char_start + 1)

    logger.info("Created %d chunks from %s", len(chunks), filename)
    return chunks


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def ingest_pdf(
    pdf_bytes: bytes,
    filename: str,
    *,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
    embed_provider: str | None = None,
    progress_callback=None,
) -> int:
    """
    Full ingestion pipeline for a single PDF.

    Returns
    -------
    int — number of chunks ingested (0 if skipped as duplicate).
    """
    # Dedup check
    content_hash = file_content_hash(pdf_bytes)
    if content_hash in _ingested_hashes:
        logger.info("Skipping already-ingested file: %s (hash=%s…)", filename, content_hash[:12])
        if progress_callback:
            progress_callback(1, 1, f"⏭️ *{filename}* already ingested — skipped.")
        return 0

    # 1. Extract pages
    if progress_callback:
        progress_callback(0, 4, f"📄 Extracting pages from *{filename}*…")
    pages = _extract_pages(pdf_bytes, filename)

    # 2. Chunk
    if progress_callback:
        progress_callback(1, 4, f"✂️ Chunking *{filename}*…")
    chunks = _chunk_pages(pages, filename, chunk_size=chunk_size, chunk_overlap=chunk_overlap)

    if not chunks:
        logger.warning("No chunks produced for %s — empty PDF?", filename)
        if progress_callback:
            progress_callback(4, 4, f"⚠️ No text extracted from *{filename}*.")
        return 0

    # 3. Embed
    if progress_callback:
        progress_callback(2, 4, f"🧠 Embedding {len(chunks)} chunks…")
    texts = [c["text"] for c in chunks]

    # Batch embeddings (64 at a time)
    batch_size = 64
    all_embeddings = []
    import numpy as np
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        emb = get_embeddings(batch, provider=embed_provider)
        all_embeddings.append(emb)

    embeddings = np.vstack(all_embeddings)

    # 4. Upsert into Chroma
    if progress_callback:
        progress_callback(3, 4, f"💾 Storing {len(chunks)} chunks…")

    collection = get_collection()
    ids = [str(uuid.uuid4()) for _ in chunks]
    metadatas = [
        {
            "source_file": c["source_file"],
            "page": c["page"],
            "chunk_id": c["chunk_id"],
            "char_start": c["char_start"],
            "char_end": c["char_end"],
        }
        for c in chunks
    ]

    chroma_batch = 5000
    for i in range(0, len(ids), chroma_batch):
        collection.upsert(
            ids=ids[i : i + chroma_batch],
            documents=texts[i : i + chroma_batch],
            embeddings=embeddings[i : i + chroma_batch].tolist(),
            metadatas=metadatas[i : i + chroma_batch],
        )

    # Mark as ingested
    _ingested_hashes.add(content_hash)

    if progress_callback:
        progress_callback(4, 4, f"✅ Ingested *{filename}* — {len(chunks)} chunks stored.")

    logger.info("Ingested %s: %d chunks stored.", filename, len(chunks))
    return len(chunks)


def collection_stats() -> Dict:
    """Return basic stats about the current collection."""
    collection = get_collection()
    count = collection.count()
    return {"total_chunks": count, "collection": _COLLECTION_NAME}
