"""
rag.py — Retrieval helpers. Local embeddings, local vector store.
"""
from __future__ import annotations

from ingestion import VECTOR_DB_DIR, _embedder
from vectorstore import get_collection


def embed_query(query: str) -> list[float]:
    return _embedder.encode([query], show_progress_bar=False)[0].tolist()


def semantic_search(query: str, n_results: int = 5,
                    paper_id: str | None = None,
                    store_dir: str = VECTOR_DB_DIR) -> list[dict]:
    col = get_collection(store_dir)
    if col.count() == 0:
        return []
    where = {"paper_id": paper_id} if paper_id else None
    res = col.query(query_embeddings=[embed_query(query)],
                    n_results=n_results, where=where)
    hits = []
    for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
        hits.append({
            "text": doc,
            "filename": meta.get("filename", "unknown"),
            "page_number": meta.get("page_number", 0),
            "paper_id": meta.get("paper_id", ""),
            "distance": dist,
        })
    return hits


def get_chunks_for_paper(paper_id: str, store_dir: str = VECTOR_DB_DIR,
                         max_chunks: int = 200) -> list[dict]:
    col = get_collection(store_dir)
    res = col.get(where={"paper_id": paper_id}, limit=max_chunks)
    hits = []
    for doc, meta in zip(res["documents"], res["metadatas"]):
        hits.append({
            "text": doc,
            "filename": meta.get("filename", "unknown"),
            "page_number": meta.get("page_number", 0),
            "paper_id": meta.get("paper_id", ""),
            "chunk_index": meta.get("chunk_index", 0),
        })
    hits.sort(key=lambda x: (x["page_number"], x["chunk_index"]))
    return hits


def list_ingested_papers(store_dir: str = VECTOR_DB_DIR) -> list[dict]:
    col = get_collection(store_dir)
    if col.count() == 0:
        return []
    res = col.get()
    seen: dict[str, str] = {}
    for meta in res["metadatas"]:
        pid = meta.get("paper_id", "")
        if pid and pid not in seen:
            seen[pid] = meta.get("filename", "unknown")
    return [{"paper_id": pid, "filename": fname} for pid, fname in seen.items()]


def format_context(chunks: list[dict]) -> str:
    parts = []
    for i, c in enumerate(chunks, 1):
        parts.append(f"[Source {i}: {c['filename']}, page {c['page_number']}]\n{c['text']}")
    return "\n---\n".join(parts)
