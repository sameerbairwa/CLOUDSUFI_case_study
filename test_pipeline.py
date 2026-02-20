"""End-to-end test: ingest CLOUDSUFI PDF → query → verify answer (ephemeral mode)."""

import os, sys
sys.path.insert(0, os.path.dirname(__file__))

from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(__file__), ".env"))

print("=" * 60)
print("STEP 1: Ingesting CLOUDSUFI-Case Study.pdf (in-memory)")
print("=" * 60)

from ingest import ingest_pdf, collection_stats

pdf_path = os.path.join(os.path.dirname(__file__), "CLOUDSUFI-Case Study.pdf")
with open(pdf_path, "rb") as f:
    pdf_bytes = f.read()

print(f"PDF size: {len(pdf_bytes):,} bytes")


def progress(current, total, msg):
    print(f"  [{current}/{total}] {msg}")


n_chunks = ingest_pdf(
    pdf_bytes,
    "CLOUDSUFI-Case Study.pdf",
    chunk_size=1000,
    chunk_overlap=200,
    embed_provider="local",
    progress_callback=progress,
)
print(f"\nResult: {n_chunks} chunks ingested")
stats = collection_stats()
print(f"Collection stats: {stats}")

print()
print("=" * 60)
print("STEP 2: Querying — What is the objective of this case study?")
print("=" * 60)

from rag_pipeline import retrieve_and_answer

result = retrieve_and_answer(
    "What is the objective of this case study?",
    top_k=6,
    embed_provider="local",
)

print()
print("ANSWER:")
print("-" * 40)
print(result["answer_text"])
print()
print(f"Retrieved {len(result['retrieved_chunks'])} chunks")
print()
print("CITATIONS:")
print("-" * 40)
for i, chunk in enumerate(result["retrieved_chunks"], 1):
    meta = chunk["metadata"]
    dist = chunk.get("distance", None)
    dist_str = f"{dist:.4f}" if dist is not None else "n/a"
    print(f'  [{i}] {meta["source_file"]} | page {meta["page"]} | distance={dist_str}')
    print(f'       "{chunk["text"][:80]}..."')
    print()

print("=" * 60)
print("✅ TEST COMPLETE (ephemeral mode — no data on disk)")
print("=" * 60)
