"""
Full end-to-end test suite for the AI Literature Gap Analyzer.
Run inside the container: python test_suite.py
"""
import io
import os
import sys
import json
import time
import struct
import zlib

PASS = []
FAIL = []

def ok(label):
    print(f"  PASS  {label}")
    PASS.append(label)

def fail(label, err):
    print(f"  FAIL  {label}: {err}")
    FAIL.append(label)

# ─────────────────────────────────────────────────────────────
# Minimal synthetic PDF builder (no external deps needed)
# ─────────────────────────────────────────────────────────────
def make_pdf(text: str) -> bytes:
    """Build a valid single-page PDF with the given text."""
    content = f"BT /F1 12 Tf 50 750 Td ({text}) Tj ET"
    content_b = content.encode()
    objects = []

    # obj 1: catalog
    objects.append(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n")
    # obj 2: pages
    objects.append(b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n")
    # obj 3: page
    objects.append(
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R "
        b"/MediaBox [0 0 612 792] /Contents 4 0 R "
        b"/Resources << /Font << /F1 5 0 R >> >> >>\nendobj\n"
    )
    # obj 4: content stream
    objects.append(
        f"4 0 obj\n<< /Length {len(content_b)} >>\nstream\n".encode()
        + content_b + b"\nendstream\nendobj\n"
    )
    # obj 5: font
    objects.append(
        b"5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n"
    )

    body = b"%PDF-1.4\n"
    offsets = []
    for obj in objects:
        offsets.append(len(body))
        body += obj

    xref_offset = len(body)
    xref = f"xref\n0 {len(objects)+1}\n0000000000 65535 f \n"
    for off in offsets:
        xref += f"{off:010d} 00000 n \n"
    trailer = (
        f"trailer\n<< /Size {len(objects)+1} /Root 1 0 R >>\n"
        f"startxref\n{xref_offset}\n%%EOF\n"
    )
    return body + xref.encode() + trailer.encode()


# ─────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("  AI Literature Gap Analyzer — Full Test Suite")
print("="*60)

# ─────────────────────────────────────────────────────────────
print("\n[1] Module imports")
try:
    from vectorstore import get_collection, VectorCollection
    from ingestion import ingest_pdf, embed_texts, VECTOR_DB_DIR
    from rag import semantic_search, list_ingested_papers, get_chunks_for_paper, format_context
    from plagiarism import check_draft, PlagiarismReport
    from agents import (
        ollama_is_ready, list_pulled_models, run_extractor,
        run_chat_agent, run_plagiarism_agent, DEFAULT_MODEL,
        build_gap_analysis_crew,
    )
    ok("all modules import cleanly")
except Exception as e:
    fail("imports", e)
    sys.exit(1)

# ─────────────────────────────────────────────────────────────
print("\n[2] VectorStore — upsert / query / filter / count")
TEST_VS = "/tmp/test_vectorstore"
try:
    col = get_collection(TEST_VS)
    before = col.count()
    ok(f"collection created (existing count={before})")

    col.upsert(
        ids=["doc1_p1_c0", "doc1_p2_c0", "doc2_p1_c0"],
        embeddings=[[0.1]*384, [0.9]*384, [0.5]*384],
        documents=["Neural networks for image recognition.",
                   "Transformer models in NLP tasks.",
                   "Reinforcement learning in robotics."],
        metadatas=[
            {"paper_id": "paper1", "filename": "deep_learning.pdf", "page_number": 1, "chunk_index": 0},
            {"paper_id": "paper1", "filename": "deep_learning.pdf", "page_number": 2, "chunk_index": 0},
            {"paper_id": "paper2", "filename": "rl_robots.pdf",     "page_number": 1, "chunk_index": 0},
        ],
    )
    ok(f"upsert 3 records — new count={col.count()}")

    res = col.query(query_embeddings=[[0.1]*384], n_results=1)
    assert res["documents"][0], "query returned empty"
    ok(f"cosine query OK — top doc: '{res['documents'][0][0][:40]}'")

    filt = col.get(where={"paper_id": "paper1"})
    assert len(filt["documents"]) == 2, f"expected 2, got {len(filt['documents'])}"
    ok(f"metadata filter OK — paper1 has {len(filt['documents'])} chunks")

    all_res = col.get()
    ok(f"get-all OK — {len(all_res['documents'])} total records")
except Exception as e:
    fail("vectorstore", e)

# ─────────────────────────────────────────────────────────────
print("\n[3] Embeddings — sentence-transformers")
try:
    texts = [
        "Deep learning has revolutionized computer vision.",
        "Attention mechanisms are core to transformer architectures.",
        "Policy gradient methods underpin modern RL.",
    ]
    vecs = embed_texts(texts)
    assert len(vecs) == 3, f"expected 3 vectors, got {len(vecs)}"
    assert len(vecs[0]) == 384, f"expected dim 384, got {len(vecs[0])}"
    ok(f"embed_texts: {len(vecs)} vectors × dim {len(vecs[0])}")

    import numpy as np
    v1, v2, v3 = [np.array(v) for v in vecs]
    sim_12 = float(np.dot(v1,v2) / (np.linalg.norm(v1)*np.linalg.norm(v2)))
    sim_13 = float(np.dot(v1,v3) / (np.linalg.norm(v1)*np.linalg.norm(v3)))
    ok(f"cosine sim (vision↔attention)={sim_12:.3f}  (vision↔RL)={sim_13:.3f}")
except Exception as e:
    fail("embeddings", e)

# ─────────────────────────────────────────────────────────────
print("\n[4] PDF ingestion pipeline")
INGEST_STORE = "/tmp/test_ingest"
pdf1 = make_pdf(
    "This paper proposes a novel deep learning approach for medical image "
    "segmentation using convolutional neural networks. We achieve state-of-the-art "
    "results on benchmark datasets. Limitations include small dataset size."
)
pdf2 = make_pdf(
    "We present a transformer-based architecture for natural language processing. "
    "Our model outperforms BERT on multiple benchmarks. Future work includes "
    "scaling to larger corpora. The gap in multilingual support remains open."
)
try:
    s1 = ingest_pdf(pdf1, "medical_imaging.pdf", store_dir=INGEST_STORE)
    assert not s1.get("error"), f"ingest error: {s1.get('error')}"
    assert s1["chunks_created"] > 0, "zero chunks created"
    ok(f"ingest paper1 — {s1['pages_processed']} pages, {s1['chunks_created']} chunks")

    s2 = ingest_pdf(pdf2, "nlp_transformers.pdf", store_dir=INGEST_STORE)
    assert not s2.get("error"), f"ingest error: {s2.get('error')}"
    ok(f"ingest paper2 — {s2['pages_processed']} pages, {s2['chunks_created']} chunks")

    papers = list_ingested_papers(INGEST_STORE)
    assert len(papers) == 2, f"expected 2 papers, got {len(papers)}"
    ok(f"list_ingested_papers — {len(papers)} papers: {[p['filename'] for p in papers]}")

    chunks = get_chunks_for_paper(s1["paper_id"], store_dir=INGEST_STORE)
    assert chunks, "no chunks retrieved for paper1"
    ok(f"get_chunks_for_paper — {len(chunks)} chunks for medical_imaging.pdf")
except Exception as e:
    fail("ingestion", e)

# ─────────────────────────────────────────────────────────────
print("\n[5] Semantic search (RAG)")
try:
    hits = semantic_search("deep learning medical imaging", n_results=2, store_dir=INGEST_STORE)
    assert hits, "no hits returned"
    ok(f"semantic_search — {len(hits)} hits, top: '{hits[0]['text'][:50]}…'")

    hits_filtered = semantic_search("transformers NLP", n_results=3,
                                    paper_id=s2["paper_id"], store_dir=INGEST_STORE)
    ok(f"semantic_search with paper_id filter — {len(hits_filtered)} hits")

    ctx = format_context(hits)
    assert "[Source 1:" in ctx, "missing source tag in context"
    ok(f"format_context — {len(ctx)} chars, sources tagged correctly")
except Exception as e:
    fail("semantic_search", e)

# ─────────────────────────────────────────────────────────────
print("\n[6] Ollama connectivity")
try:
    ready = ollama_is_ready()
    ok(f"ollama_is_ready = {ready}")
    models = list_pulled_models()
    ok(f"list_pulled_models = {models}")
    if not ready:
        print("  NOTE: Ollama not ready — skipping LLM tests")
except Exception as e:
    fail("ollama connectivity", e)
    ready = False

# ─────────────────────────────────────────────────────────────
print("\n[7] Plagiarism / originality check (non-LLM part)")
try:
    draft_pdf = make_pdf(
        "Deep learning approaches for medical image segmentation using convolutional "
        "neural networks have achieved excellent results on benchmark datasets."
    )
    report = check_draft(draft_pdf, store_dir=INGEST_STORE)
    assert isinstance(report, PlagiarismReport), "wrong return type"
    ok(f"check_draft — total={report.total_chunks}, "
       f"overlap={report.overlap_count}, "
       f"paraphrase={report.paraphrase_count}, "
       f"original={report.original_count}, "
       f"pct={report.overall_overlap_pct:.1f}%")
    ok(f"flagged passages: {len(report.flagged)}")
except Exception as e:
    fail("plagiarism check", e)

# ─────────────────────────────────────────────────────────────
if ready:
    model = DEFAULT_MODEL
    print(f"\n[8] LLM — run_extractor (model={model})")
    try:
        chunks = get_chunks_for_paper(s1["paper_id"], store_dir=INGEST_STORE)
        summary = run_extractor(chunks, "medical_imaging.pdf", model=model)
        assert "filename" in summary, "no filename in summary"
        ok(f"run_extractor — keys: {list(summary.keys())}")
        ok(f"  objective: {str(summary.get('objective',''))[:80]}")
    except Exception as e:
        fail("run_extractor", e)

    print(f"\n[9] LLM — run_chat_agent (in-domain question)")
    try:
        answer = run_chat_agent(
            question="What dataset was used in the medical imaging paper?",
            chat_history=[],
            model=model,
            store_dir=INGEST_STORE,
        )
        assert answer and len(answer) > 10, "answer too short"
        ok(f"in-domain answer ({len(answer)} chars): '{answer[:120]}…'")
    except Exception as e:
        fail("run_chat_agent (in-domain)", e)

    print(f"\n[10] LLM — run_chat_agent (off-domain guardrail)")
    try:
        reply = run_chat_agent(
            question="Write me a chocolate cake recipe",
            chat_history=[],
            model=model,
            store_dir=INGEST_STORE,
        )
        ok(f"off-domain reply (should redirect): '{reply[:100]}'")
    except Exception as e:
        fail("run_chat_agent (off-domain)", e)

    print(f"\n[11] LLM — run_plagiarism_agent")
    try:
        report_text = run_plagiarism_agent(
            flagged_results=[{
                "draft_text": "Deep learning for medical image segmentation.",
                "matched_text": "Novel deep learning approach for medical image segmentation.",
                "matched_filename": "medical_imaging.pdf",
                "matched_page": 1,
                "semantic_similarity": 0.85,
                "lexical_score": 72.0,
                "label": "overlap",
            }],
            overall_pct=25.0,
            total_chunks=4,
            model=model,
        )
        assert len(report_text) > 50, "report too short"
        ok(f"run_plagiarism_agent — {len(report_text)} chars")
        ok(f"  excerpt: '{report_text[:120]}…'")
    except Exception as e:
        fail("run_plagiarism_agent", e)

    print(f"\n[12] LLM — build_gap_analysis_crew (smoke test)")
    try:
        summaries = [
            {
                "filename": "medical_imaging.pdf",
                "objective": "Medical image segmentation via deep learning (p.1)",
                "methodology": "CNN on benchmark dataset (p.1)",
                "key_findings": ["State-of-the-art results on benchmarks (p.1)"],
                "limitations": ["Small dataset size (p.1)"],
            },
            {
                "filename": "nlp_transformers.pdf",
                "objective": "Transformer-based NLP architecture (p.1)",
                "methodology": "Fine-tuning on BERT benchmarks (p.1)",
                "key_findings": ["Outperforms BERT on multiple tasks (p.1)"],
                "limitations": ["Lacks multilingual support (p.1)"],
            },
        ]
        crew = build_gap_analysis_crew(paper_summaries=summaries, model=model)
        ok(f"crew built — {len(crew.agents)} agents, {len(crew.tasks)} tasks")
        with open("/dev/null", "w") as devnull:
            import contextlib
            # kickoff can take a while; capture output
        result = crew.kickoff()
        report_str = str(result)
        assert len(report_str) > 100, "gap report too short"
        ok(f"crew.kickoff() — {len(report_str)} chars")
        ok(f"  excerpt: '{report_str[:150]}…'")
    except Exception as e:
        fail("gap_analysis_crew", e)

else:
    print("\n[8-12] SKIPPED — Ollama not ready (model still downloading)")
    print("        Re-run this script once 'llama3.2:3b' finishes pulling.")

# ─────────────────────────────────────────────────────────────
print("\n" + "="*60)
print(f"  RESULTS: {len(PASS)} passed,  {len(FAIL)} failed")
print("="*60)
if FAIL:
    print("FAILED tests:", FAIL)
    sys.exit(1)
else:
    print("ALL TESTS PASSED")
