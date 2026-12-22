"""Part D: prompt builder, deterministic mock LLM, and grounded answers from the policy handbook.

No LLM API, key or network call is used: `mock_llm` is plain Python.
"""
import os
import re

from src.rag import retrieve

SYSTEM_PROMPT_PATH = os.path.join("prompts", "system_prompt.md")
REFUSAL = "No policy found for this question."
NO_CONTEXT = "[NO RELEVANT CONTEXT]"
MAX_ANSWER_WORDS = 80

# Minimum top-1 cosine similarity for the retrieved context to count as sufficient.
# Chosen from the calibration evidence in docs/rag_report.md, section 6.
MIN_SCORE = 0.26

SECTION_ORDER = ["Goal", "Context", "Constraint", "Format", "Example"]
_HEADING_RE = re.compile(r"^P\d{2}\s*[-\u2013\u2014]\s*(.+)$")
_cache = {}


def load_system_prompt(path=SYSTEM_PROMPT_PATH):
    """Read the static prompt sections (Goal, Constraint, Format, Example) from prompts/system_prompt.md."""
    if path not in _cache:
        with open(path, encoding="utf-8") as f:
            text = f.read()
        parts = re.split(r"^## (\w+)\s*$", text, flags=re.M)
        _cache[path] = {parts[i]: parts[i + 1].strip() for i in range(1, len(parts) - 1, 2)}
    return _cache[path]


def _one_line(text):
    """Flatten a chunk to one line; a policy section 'P05 - Title\\nBody' becomes 'Title: Body'."""
    lines = [l.strip() for l in str(text).strip().splitlines() if l.strip()]
    if lines and _HEADING_RE.match(lines[0]):
        title = _HEADING_RE.match(lines[0]).group(1).strip()
        return f"{title}: {' '.join(lines[1:])}".strip()
    return " ".join(lines)


def chunk_source(chunk):
    """Source tag of a chunk: its policy ID, or MEMORY for remembered facts and turns."""
    return chunk.get("source") or chunk.get("policy_id") or chunk.get("chunk_id")


def build_prompt(query, chunks, history=None, memory=None):
    """Return one prompt string with the labelled sections Goal, Context, Constraint, Format and
    Example, followed by Memory, Conversation history and Question.

    chunks:  list of dicts with a source tag (`source` or `policy_id`) and `text`, most relevant
             first; an empty list marks the context as insufficient ([NO RELEVANT CONTEXT]).
    history: list of {"role", "text"} turns (the memory buffer view), oldest first.
    memory:  optional dict with "key_facts" (dict) and "recalled" (list of strings).
    """
    static = load_system_prompt()
    context = [f"[{chunk_source(c)}] {_one_line(c['text'])}" for c in chunks] or [NO_CONTEXT]
    parts = {
        "Goal": static["Goal"],
        "Context": "\n".join(context),
        "Constraint": static["Constraint"],
        "Format": static["Format"],
        "Example": static["Example"],
    }
    out = [f"## {name}\n{parts[name]}" for name in SECTION_ORDER]
    if memory:
        facts = memory.get("key_facts") or {}
        fact_text = ", ".join(f"{k}: {v}" for k, v in facts.items()) or "(none)"
        recalled = memory.get("recalled") or []
        out.append("## Memory\nKey facts: " + fact_text + "\nRecalled turns:\n"
                   + ("\n".join(f"- {r}" for r in recalled) if recalled else "(none)"))
    turns = [f"{h['role']}: {h['text']}" for h in (history or [])]
    out.append("## Conversation history\n" + ("\n".join(turns) if turns else "(none)"))
    out.append(f"## Question\n{str(query).strip()}")
    return "\n\n".join(out)


def _section(prompt, name):
    m = re.search(rf"^## {name}\s*\n(.*?)(?=^## |\Z)", prompt, flags=re.M | re.S)
    return m.group(1).strip() if m else ""


def mock_llm(prompt):
    """Deterministic stand-in for an LLM: answers only from the first chunk of the prompt's
    Context section, ending with that chunk's source tag in square brackets (e.g. [P05] or
    [MEMORY]); returns exactly REFUSAL when the context is marked insufficient. Same prompt,
    same output; no network call."""
    lines = [l.strip() for l in _section(prompt, "Context").splitlines() if l.strip()]
    if not lines or lines[0] == NO_CONTEXT:
        return REFUSAL
    m = re.match(r"^\[([^\]]+)\]\s*(.+)$", lines[0])
    if not m:
        return REFUSAL
    tag, text = m.group(1), m.group(2)
    words = text.split()
    limit = MAX_ANSWER_WORDS - 2  # leave room for the tag
    body = " ".join(words[:limit]) if len(words) > limit else text
    return f"{body} [{tag}]"


def answer_details(query, k=3, store=None):
    """Retrieve the top chunks, decide sufficiency with MIN_SCORE, build the prompt and call mock_llm."""
    hits = retrieve(query, k=k, store=store)
    top = hits[0]["score"] if hits else 0.0
    sufficient = top >= MIN_SCORE
    prompt = build_prompt(query, hits if sufficient else [], history=[])
    return {"query": query, "top_policy": hits[0]["policy_id"] if hits else None, "top_score": top,
            "sufficient": sufficient, "chunks": hits, "prompt": prompt, "answer": mock_llm(prompt)}


def answer(query):
    """Grounded answer string for a policy question (or exactly REFUSAL)."""
    return answer_details(query)["answer"]
