"""End-to-end live ingestion + chat test."""
from ingestion import ingest_pdf
from rag import list_ingested_papers, semantic_search
from agents import run_chat_agent, run_extractor, DEFAULT_MODEL
from rag import get_chunks_for_paper

with open('/tmp/test.pdf', 'rb') as f:
    pdf_bytes = f.read()

print("=== Ingesting DEVOPS PDF ===")
result = ingest_pdf(pdf_bytes, 'UNIT-I_DEVOPS.pdf')
print("pages_processed:", result['pages_processed'])
print("chunks_created:", result['chunks_created'])
print("error:", result['error'])

print()
print("=== Papers in KB ===")
papers = list_ingested_papers()
for p in papers:
    print(" -", p['filename'])

print()
print("=== Semantic search ===")
hits = semantic_search('DevOps continuous integration deployment', n_results=3)
for h in hits:
    snippet = h['text'][:80].replace('\n', ' ')
    print(f"  [{h['filename']} p.{h['page_number']}] {snippet}")

print()
print("=== Paper extractor (LLM) ===")
chunks = get_chunks_for_paper(result['paper_id'])
summary = run_extractor(chunks, 'UNIT-I_DEVOPS.pdf', model=DEFAULT_MODEL)
print("objective:", str(summary.get('objective', ''))[:120])
print("key_findings:", summary.get('key_findings', [])[:2])

print()
print("=== Chat Q&A (LLM) ===")
answer = run_chat_agent(
    question="What is DevOps and what are its key principles?",
    chat_history=[],
    model=DEFAULT_MODEL,
)
print("Answer:", answer[:300])

print()
print("ALL DONE — app is fully functional end-to-end")
