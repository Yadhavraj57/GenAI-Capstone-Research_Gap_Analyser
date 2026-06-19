# AI Literature Gap Analyzer

A Streamlit web app that lets researchers upload research papers, chat with them,
generate a synthesized gap-analysis report, and check a draft for originality
against the uploaded corpus.

## Features

| Tab | What it does |
|-----|-------------|
| 💬 Chat Q&A | Ask questions about your papers; every answer is grounded with filename + page citations |
| 🔍 Gap Report | 5-agent CrewAI pipeline that synthesizes themes, finds contradictions, and ranks research gaps |
| 📝 Originality Check | Checks a draft PDF against the uploaded corpus for semantic and lexical overlap |

## Setup

### 1. Prerequisites

- Python 3.11+
- [Tesseract OCR](https://github.com/UB-Mannheim/tesseract/wiki) installed and on PATH (for scanned PDFs)
- [Poppler](https://github.com/oschwartz10612/poppler-windows/releases/) on PATH (for pdf2image on Windows)
- An OpenAI API key

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the app

```bash
streamlit run app.py
```

The app opens at `http://localhost:8501`.

## How to use

1. **Paste your OpenAI API key** in the sidebar (password field — never stored on disk).
2. **Upload one or more research paper PDFs** using the sidebar uploader.
3. Click **Build knowledge base** — the app extracts text (with OCR fallback for
   scanned pages), chunks it, embeds it, and stores it in a local ChromaDB database.
4. Use the three tabs:
   - **Chat** — ask anything about the papers.
   - **Gap Report** — click "Run gap analysis" for the full 5-agent report.
   - **Originality Check** — upload a draft PDF to compare against the corpus.

## Configuring the LLM model

The sidebar has a model selector. Default is `gpt-4o-mini` (fast, cheap).
Switch to `gpt-4o` for deeper analysis at higher cost.

## Originality checker — scope limitation

> **Important:** The originality checker compares your draft only against the
> PDFs you uploaded to this session. It does **not** check against the full
> published literature, arXiv, or any external database. A "no overlap" result
> means only that the draft is original relative to your uploaded corpus.

## Data storage

| What | Where |
|------|-------|
| ChromaDB vector store | `./chroma_db/` |
| Per-paper structured summaries | `./paper_summaries.json` |

Both are created automatically on first use and persist between sessions.
Delete them to start fresh.

## Grounding policy

Every answer, report, and originality finding produced by this app is traceable
to a specific document and page number from the uploaded corpus. The system
explicitly refuses to answer when retrieved context does not contain the
information, rather than guessing or hallucinating.
