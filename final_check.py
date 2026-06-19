import os, json
from rag import list_ingested_papers
from agents import run_chat_agent, DEFAULT_MODEL

store_dir = os.environ.get('VECTOR_DB_DIR', '/app/data/vector_db')
papers = list_ingested_papers(store_dir)
print(f'Papers: {len(papers)}')

answer = run_chat_agent('What is RAG and how does retrieval work?', [], DEFAULT_MODEL, store_dir)
print('Chat answer:', answer[:250])

summaries_file = os.environ.get('SUMMARIES_FILE', '/app/data/paper_summaries.json')
sums = json.load(open(summaries_file))
for s in sums:
    fn = s.get('filename', '?')
    obj = str(s.get('objective', ''))[:80]
    nf = len(s.get('key_findings', []))
    print(fn + ': obj=' + obj + ' findings=' + str(nf))
