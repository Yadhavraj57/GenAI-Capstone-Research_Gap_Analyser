"""
agents.py — All LLM pipelines using local Ollama. No API key required.

Three pipelines:
  1. run_extractor()          — summarise one paper's chunks into structured JSON
  2. build_gap_analysis_crew()— 4-agent CrewAI sequential crew (gap report)
  3. run_plagiarism_agent()   — write an originality report from flagged passages
  4. run_chat_agent()         — single-pass RAG Q&A with domain guardrail
"""
from __future__ import annotations

import json
import os
import textwrap

import openai
from crewai import Agent, Crew, LLM, Process, Task

from ingestion import VECTOR_DB_DIR
from rag import format_context, semantic_search

OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
DEFAULT_MODEL   = os.environ.get("DEFAULT_MODEL", "llama3.2:3b")

AVAILABLE_MODELS = [
    "llama3.2:3b",
    "llama3.2:1b",
    "phi3:mini",
    "mistral:7b",
    "qwen2.5:3b",
]

_GROUNDING = (
    "RULES — MANDATORY:\n"
    "1. Only use information from the provided context.\n"
    "2. Cite every fact as (filename, p. N).\n"
    "3. Never invent citations, statistics, or quotes.\n"
    "4. If context lacks the answer, say: 'This is not addressed in the uploaded papers.'\n"
    "5. Do not use pretrained knowledge of any specific paper's content."
)

_DOMAIN_REPLY = (
    "I can only help with questions about the papers you've uploaded. "
    "Try asking about their findings, methods, or limitations."
)

_OFF_DOMAIN_KEYWORDS = [
    "recipe", "poem", "song", "write a story", "weather", "sports",
    "politics", "stock", "investment", "movie", "music", "joke",
    "how do i cook", "write code for", "debug my",
]


# ── Ollama client ─────────────────────────────────────────────────────────────

def _client() -> openai.OpenAI:
    return openai.OpenAI(base_url=f"{OLLAMA_BASE_URL}/v1", api_key="ollama")


def _chat(system: str, user: str, model: str = DEFAULT_MODEL,
          json_mode: bool = False) -> str:
    kwargs = {"response_format": {"type": "json_object"}} if json_mode else {}
    resp = _client().chat.completions.create(
        model=model,
        messages=[{"role": "system", "content": system},
                  {"role": "user",   "content": user}],
        temperature=0,
        **kwargs,
    )
    return resp.choices[0].message.content


def _set_env_for_crewai(_model: str = ""):
    os.environ["OLLAMA_API_BASE"] = OLLAMA_BASE_URL
    os.environ.setdefault("OPENAI_API_KEY", "ollama")


def ollama_is_ready() -> bool:
    try:
        _client().models.list()
        return True
    except Exception:
        return False


def list_pulled_models() -> list[str]:
    try:
        return [m.id for m in _client().models.list().data]
    except Exception:
        return []


# ── Pipeline 1: paper extractor ───────────────────────────────────────────────

def run_extractor(paper_chunks: list[dict], filename: str,
                  model: str = DEFAULT_MODEL) -> dict:
    # Use at most 4 chunks so the 3b model stays within its effective context
    context = format_context(paper_chunks[:4])
    system = (
        "You are a research paper analyst.\n"
        "Return ONLY valid JSON (no markdown fences) with exactly these keys:\n"
        "  objective: one sentence describing what the paper tries to achieve,\n"
        "  methodology: one sentence on how they did it,\n"
        "  key_findings: list of 2-4 strings, each a concrete result,\n"
        "  limitations: list of 1-3 strings,\n"
        "  filename: the paper filename.\n"
        "Extract information ONLY from the provided context passages.\n"
        "Do NOT use null; use an empty string or empty list if truly not mentioned."
    )
    user_msg = f"Filename: {filename}\n\nContext passages:\n{context}"
    for attempt in range(2):
        try:
            raw = _chat(system, user_msg, model=model, json_mode=True)
            raw = raw.strip()
            if raw.startswith("```"):
                raw = raw.split("```")[1]
                if raw.startswith("json"):
                    raw = raw[4:]
            summary = json.loads(raw.strip())
            summary["filename"] = filename
            # Retry if key fields are empty on first attempt
            if attempt == 0 and not summary.get("objective") and not summary.get("key_findings"):
                continue
            return summary
        except Exception:
            continue
    return {"filename": filename, "objective": None, "methodology": None,
            "key_findings": [], "limitations": [], "error": "extraction failed after retries"}


# ── Pipeline 2: gap analysis crew ─────────────────────────────────────────────

def build_gap_analysis_crew(paper_summaries: list[dict],
                             model: str = DEFAULT_MODEL) -> Crew:
    os.environ.setdefault("OPENAI_API_KEY", "ollama")
    llm = LLM(
        model=f"ollama/{model}",
        base_url=f"{OLLAMA_BASE_URL}/v1",
        api_key="ollama",
    )
    summaries_json = json.dumps(paper_summaries, indent=2)

    def _agent(role, goal, backstory):
        return Agent(role=role, goal=goal, backstory=backstory,
                     llm=llm, verbose=False, allow_delegation=False)

    synthesizer = _agent(
        "Research Synthesizer",
        "Identify common themes, methods, and consensus across all papers with citations.",
        "Expert academic synthesizer. " + _GROUNDING,
    )
    t_synth = Task(
        description=(
            "From these paper summaries, identify: (a) recurring themes, "
            "(b) shared methodologies, (c) areas of consensus. "
            "Cite each point (filename, p. N).\n\nSUMMARIES:\n" + summaries_json
        ),
        expected_output="Markdown section '## Synthesis' with inline citations.",
        agent=synthesizer,
    )

    critic = _agent(
        "Research Critic",
        "Find contradictions and weakly-supported claims, citing both sources.",
        "Rigorous peer reviewer. " + _GROUNDING,
    )
    t_critic = Task(
        description=(
            "From these summaries, find: (a) contradictions between papers, "
            "(b) weakly-supported claims. Cite both sides.\n\nSUMMARIES:\n" + summaries_json
        ),
        expected_output="Markdown section '## Contradictions and Weak Claims' with citations.",
        agent=critic,
    )

    gap_finder = _agent(
        "Gap Identifier",
        "Identify and rank research gaps, distinguishing admitted vs inferred.",
        "Expert at spotting unaddressed areas. " + _GROUNDING,
    )
    t_gap = Task(
        description=(
            "Using the summaries, synthesis, and critique, produce a ranked list of research gaps. "
            "For each: state the gap, type (admitted/inferred), rationale with citations.\n\n"
            "SUMMARIES:\n" + summaries_json
        ),
        expected_output="Markdown section '## Identified Research Gaps' numbered list with citations.",
        agent=gap_finder,
        context=[t_synth, t_critic],
    )

    writer = _agent(
        "Report Writer",
        "Compile a complete gap-analysis report with all sections and citations.",
        "Clear, well-cited academic writer. " + _GROUNDING,
    )
    t_write = Task(
        description=(
            "Compile all outputs into one markdown report with these sections:\n"
            "1. ## Executive Summary\n"
            "2. ## Synthesis\n"
            "3. ## Contradictions and Weak Claims\n"
            "4. ## Identified Research Gaps\n"
            "5. ## References (filenames)\n"
            "Every claim must carry an inline citation (filename, p. N)."
        ),
        expected_output="Complete markdown report, five sections, all claims cited.",
        agent=writer,
        context=[t_synth, t_critic, t_gap],
    )

    return Crew(
        agents=[synthesizer, critic, gap_finder, writer],
        tasks=[t_synth, t_critic, t_gap, t_write],
        process=Process.sequential,
        verbose=False,
    )


# ── Pipeline 3: plagiarism report ─────────────────────────────────────────────

def run_plagiarism_agent(flagged_results: list[dict], overall_pct: float,
                          total_chunks: int, model: str = DEFAULT_MODEL) -> str:
    if not flagged_results:
        return (
            "**Originality Report**\n\n"
            "No significant overlap detected against the uploaded corpus.\n\n"
            "> **Note:** This check covers only the uploaded papers, not the full literature."
        )

    flags_text = ""
    for i, f in enumerate(flagged_results, 1):
        flags_text += (
            f"\n[{i}] {f['label'].upper()} | "
            f"Semantic: {f['semantic_similarity']:.2f}  Lexical: {f['lexical_score']:.0f}/100\n"
            f"  Draft:  {f['draft_text'][:250]}\n"
            f"  Source: {f['matched_filename']}, p.{f['matched_page']}: {f['matched_text'][:250]}\n"
        )

    system = (
        "You are an academic integrity assistant. " + _GROUNDING + "\n"
        "Write a professional originality report for each flagged passage with source citations. "
        "Only report what is in the provided data."
    )
    user = (
        f"Chunks analysed: {total_chunks}  |  Estimated overlap: {overall_pct:.1f}%\n\n"
        f"Flagged passages:\n{flags_text}\n\n"
        "Write the report. End with an 'Important Limitation' note that this check covers "
        "only the uploaded corpus, not the full literature."
    )
    return _chat(system, user, model=model)


# ── Pipeline 4: chat Q&A ──────────────────────────────────────────────────────

def _is_off_domain_by_keyword(question: str) -> bool:
    """Fast keyword check for clearly off-topic questions."""
    return any(kw in question.lower() for kw in _OFF_DOMAIN_KEYWORDS)


def run_chat_agent(question: str, chat_history: list[dict],
                   model: str = DEFAULT_MODEL,
                   store_dir: str = VECTOR_DB_DIR,
                   paper_id: str | None = None) -> str:
    # Block only clearly off-domain questions via keywords
    if _is_off_domain_by_keyword(question):
        return _DOMAIN_REPLY

    try:
        chunks = semantic_search(question, n_results=5,
                                 paper_id=paper_id, store_dir=store_dir)
    except Exception as exc:
        return f"Retrieval error: {exc}"

    if not chunks:
        return "The knowledge base is empty. Please upload and process papers first."

    # If the best semantic match is very distant, nothing in the KB is relevant
    if chunks[0]["distance"] > 0.85:
        return _DOMAIN_REPLY

    context = format_context(chunks)
    system = (
        "You are a research assistant. " + _GROUNDING + "\n\n"
        "Answer using ONLY the context passages below. "
        "If the context does not contain the answer, say: "
        "'This isn't addressed in the uploaded papers.'"
    )

    messages = [{"role": "system", "content": system}]
    for turn in chat_history[-6:]:
        messages.append({"role": turn["role"], "content": turn["content"]})
    messages.append({
        "role": "user",
        "content": f"Context:\n{context}\n\nQuestion: {question}",
    })

    resp = _client().chat.completions.create(
        model=model, messages=messages, temperature=0
    )
    return resp.choices[0].message.content
