import os, json
from rag import get_chunks_for_paper
from agents import _chat, DEFAULT_MODEL, OLLAMA_BASE_URL
from rag import format_context

store_dir = os.environ.get('VECTOR_DB_DIR', '/app/data/vector_db')
chunks = get_chunks_for_paper('e11cbfc531a99905', store_dir=store_dir, max_chunks=5)
context = format_context(chunks)
print("CONTEXT (first 600 chars):")
print(context[:600])
print("...")

from agents import _GROUNDING
system = (
    "You are a research paper analyst. " + _GROUNDING + "\n\n"
    "Return ONLY valid JSON with these keys:\n"
    "  objective (string with page citation),\n"
    "  methodology (string with page citation),\n"
    "  key_findings (list of strings each cited),\n"
    "  limitations (list of strings each cited or 'inferred'),\n"
    "  filename (string).\n"
    "Use null for fields not determinable from the text."
)
raw = _chat(system, f"Paper: 1.pdf\n\nContext:\n{context}", model=DEFAULT_MODEL, json_mode=True)
print("\nRAW LLM RESPONSE:")
print(raw[:1000])
print("\nPARSED:")
d = json.loads(raw)
print(d)
