import os
from rag import semantic_search
store_dir = os.environ.get('VECTOR_DB_DIR', '/app/data/vector_db')
hits = semantic_search('What is RAG?', n_results=3, store_dir=store_dir)
for h in hits:
    d = h['distance']
    fn = h['filename']
    txt = h['text'][:60]
    print(f'distance={d:.3f} file={fn} text={txt}')
print('Best distance:', hits[0]['distance'])
