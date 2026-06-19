import os, json
from rag import list_ingested_papers, get_chunks_for_paper
from agents import run_extractor, DEFAULT_MODEL

STORE_DIR = os.environ.get('VECTOR_DB_DIR', '/app/data/vector_db')
SUMMARIES_FILE = os.environ.get('SUMMARIES_FILE', '/app/data/paper_summaries.json')

papers = list_ingested_papers(STORE_DIR)
print(f'Found {len(papers)} papers')

summaries = []
for p in papers:
    fname = p['filename']
    print(f'Extracting: {fname}...')
    chunks = get_chunks_for_paper(p['paper_id'], store_dir=STORE_DIR, max_chunks=8)
    print(f'  {len(chunks)} chunks')
    summary = run_extractor(chunks, fname, model=DEFAULT_MODEL)
    obj = str(summary.get('objective', ''))[:80]
    nf = len(summary.get('key_findings', []))
    print(f'  objective: {obj}')
    print(f'  key_findings: {nf} items')
    summaries.append(summary)

with open(SUMMARIES_FILE, 'w') as f:
    json.dump(summaries, f, indent=2, ensure_ascii=False)
print(f'Saved {len(summaries)} summaries to {SUMMARIES_FILE}')
