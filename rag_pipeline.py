"""
RAG pipeline: retrieve relevant chunks and generate a cited answer.
"""

from __future__ import annotations

from typing import Dict, List, Optional

from embeddings import get_embeddings, get_embed_provider
from ingest import get_collection
from llm import generate_answer
from utils import get_logger, truncate

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Prompt template
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = """\
You are a precise, document-grounded assistant.

RULES
1. Answer the question using ONLY the provided context blocks.
2. If the answer is not present in the context, reply exactly:
   "I don't know — not present in the documents."
3. Keep the answer ≤ 200 words.
4. Cite sources inline using the format: [filename | page X]
5. Do NOT fabricate information.

CONTEXT
{context}

QUESTION
{question}
"""


def _build_context(chunks: List[Dict]) -> str:
    """Format retrieved chunks into numbered context blocks."""
    blocks: List[str] = []
    for i, chunk in enumerate(chunks, 1):
        meta = chunk["metadata"]
        header = f"[{i}] ({meta['source_file']} | page {meta['page']})"
        blocks.append(f"{header}\n{chunk['text']}")
    return "\n\n".join(blocks)


def retrieve_and_answer(
    question: str,
    *,
    top_k: int = 6,
    embed_provider: str | None = None,
) -> Dict:
    """
    End-to-end RAG: embed query → retrieve → prompt → answer.

    Returns
    -------
    dict with keys:
        answer_text : str
        retrieved_chunks : list[dict]   (text, metadata, distance)
    """
    provider = embed_provider or get_embed_provider()
    collection = get_collection()

    if collection.count() == 0:
        return {
            "answer_text": "⚠️ No documents have been ingested yet. Please upload and ingest PDFs first.",
            "retrieved_chunks": [],
        }

    # 1. Embed query
    logger.info("Embedding query: %s", question[:80])
    query_emb = get_embeddings([question], provider=provider)

    # 2. Retrieve from Chroma
    results = collection.query(
        query_embeddings=query_emb.tolist(),
        n_results=min(top_k, collection.count()),
        include=["documents", "metadatas", "distances"],
    )

    # Flatten Chroma results into a list of dicts
    retrieved: List[Dict] = []
    if results and results["ids"] and results["ids"][0]:
        for idx in range(len(results["ids"][0])):
            retrieved.append({
                "id": results["ids"][0][idx],
                "text": results["documents"][0][idx],
                "metadata": results["metadatas"][0][idx],
                "distance": results["distances"][0][idx],
            })

    if not retrieved:
        return {
            "answer_text": "No relevant context found in the ingested documents.",
            "retrieved_chunks": [],
        }

    # 3. Build prompt
    context = _build_context(retrieved)
    prompt = _SYSTEM_PROMPT.format(context=context, question=question)

    # 4. Call LLM
    logger.info("Calling Groq LLM…")
    answer = generate_answer(prompt)

    return {
        "answer_text": answer,
        "retrieved_chunks": retrieved,
    }
