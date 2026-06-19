"""
ingestion.py — PDF extraction, chunking, embedding, and storage.
100% local: PyMuPDF + pytesseract (OCR fallback) + sentence-transformers.
"""
from __future__ import annotations

import hashlib
import logging
import os
import re

import fitz
import tiktoken
from sentence_transformers import SentenceTransformer

from vectorstore import get_collection, VectorCollection

logger = logging.getLogger(__name__)

VECTOR_DB_DIR = os.environ.get("VECTOR_DB_DIR", "./vector_db")
CHUNK_TOKENS = 800
OVERLAP_TOKENS = 100
OCR_MIN_CHARS = 50

_REF_RE = re.compile(
    r"^\s*(references|bibliography|works\s+cited)\s*$",
    re.IGNORECASE | re.MULTILINE,
)

_embedder = SentenceTransformer("all-MiniLM-L6-v2")


def get_vector_collection(store_dir: str = VECTOR_DB_DIR) -> VectorCollection:
    return get_collection(store_dir)


def embed_texts(texts: list[str]) -> list[list[float]]:
    return _embedder.encode(texts, show_progress_bar=False).tolist()


def _paper_id(filename: str) -> str:
    return hashlib.sha256(filename.encode()).hexdigest()[:16]


def _ocr_page(pdf_bytes: bytes, page_index: int) -> str:
    try:
        from pdf2image import convert_from_bytes
        import pytesseract
        images = convert_from_bytes(pdf_bytes, first_page=page_index + 1,
                                    last_page=page_index + 1, dpi=300)
        return pytesseract.image_to_string(images[0]) if images else ""
    except Exception as exc:
        logger.warning("OCR page %d failed: %s", page_index, exc)
        return ""


def extract_pdf(pdf_bytes: bytes, filename: str) -> dict:
    pid = _paper_id(filename)
    out = {"filename": filename, "paper_id": pid, "pages": [], "ocr_pages": [], "error": None}
    try:
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    except Exception as exc:
        out["error"] = str(exc)
        return out
    for i, page in enumerate(doc):
        text = page.get_text("text")
        used_ocr = False
        if len(text.strip()) < OCR_MIN_CHARS:
            ocr = _ocr_page(pdf_bytes, i)
            if ocr.strip():
                text, used_ocr = ocr, True
                out["ocr_pages"].append(i + 1)
        out["pages"].append({"page_number": i + 1, "text": text, "used_ocr": used_ocr})
    doc.close()
    return out


def chunk_pages(extracted: dict) -> list[dict]:
    enc = tiktoken.get_encoding("cl100k_base")
    filename, pid = extracted["filename"], extracted["paper_id"]
    full = "\n".join(p["text"] for p in extracted["pages"])
    stripped = _REF_RE.split(full)[0]
    stripped_len = len(stripped)

    all_chunks, char_so_far = [], 0
    for page in extracted["pages"]:
        if char_so_far >= stripped_len:
            break
        effective = stripped[char_so_far: char_so_far + len(page["text"])]
        char_so_far += len(page["text"])
        if not effective.strip():
            continue
        tokens = enc.encode(effective)
        start, idx = 0, 0
        while start < len(tokens):
            end = min(start + CHUNK_TOKENS, len(tokens))
            all_chunks.append({
                "text": enc.decode(tokens[start:end]),
                "metadata": {
                    "filename": filename,
                    "page_number": page["page_number"],
                    "paper_id": pid,
                    "chunk_index": idx,
                },
            })
            idx += 1
            start += CHUNK_TOKENS - OVERLAP_TOKENS
    return all_chunks


def store_chunks(chunks: list[dict], store_dir: str = VECTOR_DB_DIR) -> int:
    if not chunks:
        return 0
    col = get_collection(store_dir)
    texts = [c["text"] for c in chunks]
    embeddings = embed_texts(texts)
    ids = [
        f"{c['metadata']['paper_id']}_p{c['metadata']['page_number']}_c{c['metadata']['chunk_index']}"
        for c in chunks
    ]
    col.upsert(ids=ids, embeddings=embeddings,
               documents=texts, metadatas=[c["metadata"] for c in chunks])
    return len(chunks)


def ingest_pdf(pdf_bytes: bytes, filename: str, store_dir: str = VECTOR_DB_DIR) -> dict:
    status = {
        "filename": filename, "paper_id": None, "pages_processed": 0,
        "chunks_created": 0, "ocr_pages": [], "used_ocr": False, "error": None,
    }
    try:
        extracted = extract_pdf(pdf_bytes, filename)
        if extracted["error"]:
            status["error"] = extracted["error"]
            return status
        status.update({
            "paper_id": extracted["paper_id"],
            "pages_processed": len(extracted["pages"]),
            "ocr_pages": extracted["ocr_pages"],
            "used_ocr": bool(extracted["ocr_pages"]),
        })
        chunks = chunk_pages(extracted)
        status["chunks_created"] = store_chunks(chunks, store_dir)
    except Exception as exc:
        status["error"] = str(exc)
    return status
