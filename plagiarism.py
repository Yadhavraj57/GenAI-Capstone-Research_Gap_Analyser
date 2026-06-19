"""
plagiarism.py — Originality check of a draft against the ingested corpus.
Uses local embeddings + rapidfuzz lexical scoring. No API key needed.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import fitz
import tiktoken
from rapidfuzz import fuzz

from ingestion import CHUNK_TOKENS, OVERLAP_TOKENS, VECTOR_DB_DIR
from rag import embed_query
from vectorstore import get_collection

SEMANTIC_HIGH = 0.80
SEMANTIC_MED  = 0.65
LEXICAL_HIGH  = 70


@dataclass
class ChunkResult:
    draft_text: str
    matched_text: str
    matched_filename: str
    matched_page: int
    semantic_similarity: float
    lexical_score: float
    label: str  # "overlap" | "paraphrase" | "original"


@dataclass
class PlagiarismReport:
    total_chunks: int
    overlap_count: int
    paraphrase_count: int
    original_count: int
    overall_overlap_pct: float
    flagged: list[ChunkResult] = field(default_factory=list)


def _extract_text(pdf_bytes: bytes) -> str:
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    text = "\n".join(p.get_text("text") for p in doc)
    doc.close()
    return text


def _chunk(text: str) -> list[str]:
    enc = tiktoken.get_encoding("cl100k_base")
    tokens = enc.encode(text)
    chunks, start = [], 0
    while start < len(tokens):
        chunks.append(enc.decode(tokens[start: start + CHUNK_TOKENS]))
        start += CHUNK_TOKENS - OVERLAP_TOKENS
    return chunks


def _check_chunk(draft_chunk: str, store_dir: str) -> ChunkResult | None:
    col = get_collection(store_dir)
    if col.count() == 0:
        return None
    res = col.query(query_embeddings=[embed_query(draft_chunk)], n_results=1)
    if not res["documents"][0]:
        return None

    matched_text = res["documents"][0][0]
    meta = res["metadatas"][0][0]
    sem_sim = max(0.0, 1.0 - res["distances"][0][0])
    lexical = float(fuzz.token_set_ratio(draft_chunk, matched_text))

    if sem_sim >= SEMANTIC_HIGH and lexical >= LEXICAL_HIGH:
        label = "overlap"
    elif sem_sim >= SEMANTIC_MED:
        label = "paraphrase"
    else:
        label = "original"

    return ChunkResult(
        draft_text=draft_chunk,
        matched_text=matched_text,
        matched_filename=meta.get("filename", "unknown"),
        matched_page=meta.get("page_number", 0),
        semantic_similarity=sem_sim,
        lexical_score=lexical,
        label=label,
    )


def check_draft(pdf_bytes: bytes, store_dir: str = VECTOR_DB_DIR) -> PlagiarismReport:
    text = _extract_text(pdf_bytes)
    if not text.strip():
        raise ValueError("Could not extract text from the draft PDF.")

    results = [
        r for chunk in _chunk(text)
        if chunk.strip()
        for r in [_check_chunk(chunk, store_dir)]
        if r is not None
    ]

    total = len(results)
    overlap_n   = sum(1 for r in results if r.label == "overlap")
    para_n      = sum(1 for r in results if r.label == "paraphrase")
    orig_n      = sum(1 for r in results if r.label == "original")
    pct         = (overlap_n / total * 100) if total else 0.0

    return PlagiarismReport(
        total_chunks=total,
        overlap_count=overlap_n,
        paraphrase_count=para_n,
        original_count=orig_n,
        overall_overlap_pct=pct,
        flagged=[r for r in results if r.label in ("overlap", "paraphrase")],
    )
