import sys, os
os.environ.setdefault("VECTOR_DB_DIR", "/tmp/diag_db")

# TC-22: what does check_draft return on empty KB?
print("=== TC-22: check_draft on empty KB ===")
from plagiarism import check_draft

def make_pdf(text):
    content = f"BT /F1 12 Tf 50 750 Td ({text}) Tj ET"
    content_b = content.encode()
    objs = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        (b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792]"
         b" /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>\nendobj\n"),
        (f"4 0 obj\n<< /Length {len(content_b)} >>\nstream\n".encode()
         + content_b + b"\nendstream\nendobj\n"),
        b"5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
    ]
    body = b"%PDF-1.4\n"
    offs = []
    for o in objs:
        offs.append(len(body))
        body += o
    xref_off = len(body)
    xref = f"xref\n0 {len(objs)+1}\n0000000000 65535 f \n"
    for off in offs:
        xref += f"{off:010d} 00000 n \n"
    trailer = (f"trailer\n<< /Size {len(objs)+1} /Root 1 0 R >>\n"
               f"startxref\n{xref_off}\n%%EOF\n")
    return body + xref.encode() + trailer.encode()

draft = make_pdf("Any text here.")
try:
    r = check_draft(draft, store_dir='/tmp/empty_plg_kb')
    print("Returned (no exception):", type(r).__name__, vars(r) if hasattr(r,'__dict__') else r)
except ValueError as e:
    print("ValueError:", e)
except Exception as e:
    print(type(e).__name__ + ":", e)

# TC-32: multi-turn chat
print("\n=== TC-32: multi-turn chat ===")
from agents import run_chat_agent, DEFAULT_MODEL
from ingestion import ingest_pdf

PDF_MEDICAL = make_pdf(
    "This paper proposes a novel deep learning approach for medical image "
    "segmentation using convolutional neural networks CNNs. We achieve "
    "state-of-the-art results on benchmark datasets including ISIC and BraTS. "
    "Limitations include small dataset size and class imbalance.")

store = "/tmp/diag_e2e"
s = ingest_pdf(PDF_MEDICAL, "e2e_medical.pdf", store_dir=store)
print("Ingest:", s.get('error') or f"{s['chunks_created']} chunks")

history = [
    {"role": "user",      "content": "What is medical image segmentation?"},
    {"role": "assistant", "content": "It is the task of partitioning medical images into regions."},
]
try:
    r = run_chat_agent("What method did the paper use for it?", history, DEFAULT_MODEL, store)
    print("Answer:", r[:200])
except Exception as e:
    print("Exception:", type(e).__name__, e)

# TC-39 uses same store - test search + chat
print("\n=== TC-39 search+chat ===")
from rag import semantic_search
hits = semantic_search("CNN segmentation benchmark", n_results=2, store_dir=store)
print("Hits:", len(hits))
try:
    a = run_chat_agent("What did the paper achieve?", [], DEFAULT_MODEL, store)
    print("Chat answer:", a[:200])
except Exception as e:
    print("Exception:", type(e).__name__, e)
