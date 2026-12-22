"""Part D: chunk the policy handbook, embed it, store it, and retrieve policies for a question.

Run from the repository root:  python -m src.rag
Writes data/processed/policy_store.jsonl and docs/rag_report.md.
"""
import json
import os
import re

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.metrics.pairwise import cosine_similarity

from src.report import md_table
from src.text import EMBEDDING_DIM, embed

POLICIES_PATH = os.path.join("data", "raw", "policies.md")
STORE_PATH = os.path.join("data", "processed", "policy_store.jsonl")
REPORT = os.path.join("docs", "rag_report.md")
FIXED_SIZE = 200
SECTION_RE = re.compile(r"^## (P\d{2})\b.*$", re.M)
WORD_RE = re.compile(r"[a-z0-9]+")

EVAL_QUESTIONS = [
    ("My food reached after an hour, do I get anything for the wait?", "P01"),
    ("How long until the money is back in my bank account after cancelling?", "P02"),
    ("They forgot to include my raita", "P03"),
    ("The biryani was stone cold and soggy when it arrived", "P04"),
    ("Amount debited from my UPI but the order did not go through", "P05"),
    ("Can I pay by cash for a 3000 rupee order?", "P06"),
    ("I changed my mind right after placing the order, any charge?", "P07"),
    ("Can I use two coupons together?", "P08"),
    ("I got a new SIM and need to update my registered number", "P09"),
    ("The app freezes whenever I open the cart", "P10"),
    ("Do Gold members pay delivery fee on small orders?", "P11"),
    ("Nobody solved my issue for three days, who do I talk to?", "P12"),
]
OUT_OF_SCOPE = ["What is the capital of Australia?", "Recommend a good laptop under 60000 rupees",
                "How do I invest in mutual funds?"]

# Separate calibration questions (not the 15 evaluation queries) used only to choose MIN_SCORE.
CALIBRATION_IN_SCOPE = [
    "The rider took ages, is there any compensation for late food?",
    "When will my refund show up in my card account?",
    "An item was missing from my delivery, what can I do?",
    "My food arrived stale, can I complain?",
    "Payment was deducted but there is no order confirmation, will I get it back?",
    "Is cash payment allowed for big orders?",
    "Can I cancel my order without paying a fee?",
    "My promo code is not working at checkout",
    "How do I update the phone number on my account?",
    "The app shows a blank screen",
    "What benefits do gold members get?",
    "My complaint is still open after two days",
]
CALIBRATION_OFF_TOPIC = [
    "What is the weather in Delhi tomorrow?",
    "Who won the cricket match yesterday?",
    "Suggest a good movie to watch tonight",
    "How do I learn Python programming?",
    "Which bike is best for a daily commute?",
    "Tell me a joke",
    "How tall is Mount Everest?",
    "Book a flight from Mumbai to Bengaluru",
    "How do I renew my passport?",
    "What should I cook for dinner with paneer?",
]

_cache = {}


# ----------------------------------------------------------------------------- chunking
def read_policies(path=POLICIES_PATH):
    with open(path, encoding="utf-8") as f:
        return f.read()


def section_chunks(text):
    """One chunk per policy section (P01 to P12), keeping the policy ID and the section's
    character span [start, end) in the handbook text."""
    matches = list(SECTION_RE.finditer(text))
    chunks = []
    for i, m in enumerate(matches):
        start = m.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        chunks.append({"chunk_id": m.group(1), "policy_id": m.group(1),
                       "text": text[start:end].strip().lstrip("#").strip(), "start": start, "end": end})
    return chunks


def fixed_chunks(text, size=FIXED_SIZE):
    """Cut the whole handbook text into consecutive chunks of `size` characters, with their spans."""
    return [{"chunk_id": f"F{i // size:02d}", "text": text[i:i + size], "start": i, "end": min(i + size, len(text))}
            for i in range(0, len(text), size)]


def overlapping_policies(chunk, sections):
    """Policy IDs whose section text overlaps the character span of a chunk."""
    return [s["policy_id"] for s in sections if chunk["start"] < s["end"] and s["start"] < chunk["end"]]


# ----------------------------------------------------------------------------- similarity and store
def cosine_sim(a, b):
    """Cosine similarity of two vectors: dot product divided by the product of their magnitudes."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def save_store(chunks, vectors, path=STORE_PATH):
    """Persist chunks as JSON lines: chunk ID, policy ID, original text, span and vector."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for c, v in zip(chunks, vectors):
            f.write(json.dumps({**c, "vector": [float(x) for x in v]}) + "\n")


def load_store(path=STORE_PATH):
    with open(path, encoding="utf-8") as f:
        entries = [json.loads(line) for line in f if line.strip()]
    for e in entries:
        e["vector"] = np.asarray(e["vector"], dtype=np.float32)
    return entries


def _default_store():
    if "store" not in _cache:
        _cache["store"] = load_store()
    return _cache["store"]


def retrieve(query, k=3, store=None):
    """Embed the query with the same model, score every chunk in the store by cosine similarity
    and return the top k as dicts (chunk_id, policy_id, text, score), highest score first."""
    store = _default_store() if store is None else store
    q = embed([query])[0]
    scored = [{**{k: v for k, v in c.items() if k != "vector"}, "policy_id": c.get("policy_id"),
               "score": cosine_sim(q, c["vector"])} for c in store]
    return sorted(scored, key=lambda r: r["score"], reverse=True)[:k]


# ----------------------------------------------------------------------------- keyword baseline
def content_words(text):
    return [w for w in WORD_RE.findall(text.lower()) if w not in ENGLISH_STOP_WORDS]


def keyword_retrieve(query, chunks, k=3):
    """Score each chunk by how many distinct query words (lowercased, stop words removed) it
    contains; ties keep handbook order."""
    q = set(content_words(query))
    scored = [{**c, "score": len(q & set(content_words(c["text"])))} for c in chunks]
    return sorted(scored, key=lambda r: r["score"], reverse=True)[:k]


# ----------------------------------------------------------------------------- report helpers
def _boundary_word(text, pos):
    """The whole word that straddles character position `pos` of `text`."""
    a = pos
    while a > 0 and text[a - 1].isalnum():
        a -= 1
    b = pos
    while b < len(text) and text[b].isalnum():
        b += 1
    return text[a:b]


def _sentence_around(text, pos):
    """The sentence (or heading line) that contains character position `pos`, split at `pos`."""
    a = max(text.rfind(". ", 0, pos), text.rfind("\n", 0, pos))
    a = a + 2 if a >= 0 and text[a] == "." else a + 1
    ends = [i for i in (text.find(". ", pos), text.find("\n", pos)) if i >= 0]
    b = min(ends) + 1 if ends else len(text)
    return text[a:pos].strip(), text[pos:b].strip()


def mid_word_examples(text, chunks, n=3):
    """The first n fixed-size chunks whose start or end falls inside a word, with what the cut does."""
    rows = []
    for c in chunks:
        s, e = c["start"], c["end"]
        starts_mid = 0 < s < len(text) and text[s - 1].isalnum() and text[s].isalnum()
        ends_mid = 0 < e < len(text) and text[e - 1].isalnum() and text[e].isalnum()
        if not (starts_mid or ends_mid):
            continue
        notes = []
        if starts_mid:
            before, after = _sentence_around(text, s)
            notes.append(f"starts inside the word '{_boundary_word(text, s)}': it opens with \"{after}\" while the "
                         f"beginning of that sentence, \"{before}\", is in the previous chunk, so the subject or "
                         "condition of the rule is missing here")
        if ends_mid:
            before, after = _sentence_around(text, e)
            notes.append(f"ends inside the word '{_boundary_word(text, e)}': it keeps only \"{before}\" and the rest, "
                         f"\"{after}\", is in the next chunk, so the rule is cut off before it is complete")
        rows.append({"chunk": c["chunk_id"], "span": f"{s}-{e}", "text": c["text"].replace("\n", " / "),
                     "what it does to meaning": "; ".join(notes)})
        if len(rows) == n:
            break
    return pd.DataFrame(rows)


def hit_flags(results, correct, sections=None):
    """(hit@1, hit@3) for a ranked result list; fixed-size chunks count if they overlap the correct section."""
    def ok(r):
        if sections is None:
            return r["policy_id"] == correct
        return correct in overlapping_policies(r, sections)
    return ok(results[0]), any(ok(r) for r in results[:3])


def choose_min_score(in_scores, off_scores):
    """Midpoint between the lowest in-scope and highest off-topic calibration top-1 score if they
    separate; otherwise the candidate threshold with the best calibration accuracy."""
    lo, hi = min(in_scores), max(off_scores)
    if lo > hi:
        return round((lo + hi) / 2, 2)
    candidates = sorted(set(np.round(np.concatenate([in_scores, off_scores]), 2)))
    acc = [((np.array(in_scores) >= t).sum() + (np.array(off_scores) < t).sum(), t) for t in candidates]
    return max(acc)[1]


# ----------------------------------------------------------------------------- main
def main():
    from src.llm import MIN_SCORE, REFUSAL, answer_details, build_prompt

    text = read_policies()
    sections = section_chunks(text)
    fixed = fixed_chunks(text)
    assert len(sections) == 12 and [s["policy_id"] for s in sections] == [f"P{i:02d}" for i in range(1, 13)]
    sec_vec = embed([s["text"] for s in sections])
    fix_vec = embed([f["text"] for f in fixed])
    assert sec_vec.shape[1] == EMBEDDING_DIM and fix_vec.shape[1] == EMBEDDING_DIM
    save_store(sections, sec_vec)
    store = load_store()
    fixed_store = [{**f, "vector": v} for f, v in zip(fixed, fix_vec)]
    md = ["# RAG report (Part D)\n", f"Handbook: `{POLICIES_PATH}` ({len(text):,} characters).\n"]

    # ---- task 1: chunking
    md.append(f"""## 1. Chunking

| chunker | chunks |
|---|---|
| (a) section chunker: one chunk per policy section, keeping its policy ID | {len(sections)} |
| (b) fixed-size chunker: consecutive {FIXED_SIZE}-character chunks of the whole handbook | {len(fixed)} |

Three fixed-size chunks that begin or end in the middle of a word (line breaks shown as ` / `):

{md_table(mid_word_examples(text, fixed))}

Cutting by character count ignores sentence and section boundaries: a rule's condition and its consequence (for example a delay limit and the INR amount it earns) can land in different chunks, and a chunk can mix the end of one policy with the start of the next, so neither chunk carries the complete rule and the retrieved text can be misleading on its own.
""")

    # ---- task 2: embeddings and cosine similarity
    pairs = [(i, j) for i in range(len(sections)) for j in range(i + 1, len(sections))]
    lib = cosine_similarity(sec_vec)
    diffs = [abs(cosine_sim(sec_vec[i], sec_vec[j]) - lib[i, j]) for i, j in pairs]
    cross = cosine_similarity(sec_vec, fix_vec)
    diffs += [abs(cosine_sim(sec_vec[i], fix_vec[j]) - cross[i, j]) for i in range(len(sections)) for j in range(len(fixed))]
    assert max(diffs) < 1e-6
    md.append(f"""## 2. Embeddings and similarity

Both chunk sets embedded with `all-MiniLM-L6-v2`; the code asserts 384 columns: section matrix {sec_vec.shape[0]} x {sec_vec.shape[1]}, fixed-size matrix {fix_vec.shape[0]} x {fix_vec.shape[1]}.

`cosine_sim(a, b)` = dot(a, b) / (|a| x |b|), written with NumPy. Checked against `sklearn.metrics.pairwise.cosine_similarity` on **{len(diffs)} vector pairs** (all {len(pairs)} section-section pairs and all {len(sections) * len(fixed)} section-fixed pairs): **largest absolute difference = {max(diffs):.3e}** (required: below 1e-6).
""")

    # ---- task 3: store and retrieve
    example = retrieve("How long does a card refund take?", k=3, store=store)
    assert all(example[i]["score"] >= example[i + 1]["score"] for i in range(len(example) - 1))
    md.append(f"""## 3. Store and retrieve

The section-chunk store is saved as plain JSON lines in `{STORE_PATH}`: one line per chunk with `chunk_id`, `policy_id`, the original `text`, its character span and its 384-number `vector`. `retrieve(query, k=3, store=...)` embeds the query with the same model, scores every chunk with `cosine_sim`, and returns the top `k` chunk IDs, texts and scores in descending order. No vector-database library is used.

Example: `retrieve("How long does a card refund take?")` returns {', '.join(f"{r['chunk_id']} ({r['score']:.4f})" for r in example)}.
""")

    # ---- task 4: evaluation
    rows, counts, notes = [], {"semantic (section)": [0, 0], "semantic (fixed-size)": [0, 0], "keyword (section)": [0, 0]}, []
    for n, (q, correct) in enumerate(EVAL_QUESTIONS, start=1):
        sem = retrieve(q, k=3, store=store)
        fx = retrieve(q, k=3, store=fixed_store)
        kw = keyword_retrieve(q, sections)
        results = {"semantic (section)": (sem, hit_flags(sem, correct)),
                   "semantic (fixed-size)": (fx, hit_flags(fx, correct, sections)),
                   "keyword (section)": (kw, hit_flags(kw, correct))}
        row = {"#": n, "question": q, "correct": correct}
        for name, (res, (h1, h3)) in results.items():
            counts[name][0] += h1
            counts[name][1] += h3
            top = res[0]
            label = top["policy_id"] if name != "semantic (fixed-size)" else f"{top['chunk_id']} ({'/'.join(overlapping_policies(top, sections)) or '-'})"
            row[f"{name} top-1"] = f"{label} {'✓' if h1 else '✗'}"
        rows.append(row)
        if results["semantic (section)"][1][0] and not results["keyword (section)"][1][0]:
            qw = set(content_words(q))
            in_correct = qw & set(content_words(next(s['text'] for s in sections if s['policy_id'] == correct)))
            wrong = kw[0]["policy_id"]
            notes.append(f"- Q{n} (keyword failed, semantic succeeded): " + (
                f"none of the query words {sorted(qw)} appear in {correct}, which says it in other words"
                if not in_correct else
                f"only {sorted(in_correct)} appear in {correct}, while {wrong} matches {kw[0]['score']} query word(s) "
                f"({sorted(qw & set(content_words(kw[0]['text'])))})"))
        if not results["semantic (section)"][1][0]:
            wrong = sem[0]["policy_id"]
            notes.append(f"- Q{n} (semantic failed: top-1 {wrong}, correct {correct}): the question's wording is closer "
                         f"in meaning to {wrong} than to {correct}; the correct policy is ranked "
                         f"{'in the top 3' if results['semantic (section)'][1][1] else 'below the top 3'}.")
    hit = pd.DataFrame([{"method": k, "hit@1": f"{v[0]}/12", "hit@1 (%)": 100 * v[0] / 12,
                         "hit@3": f"{v[1]}/12", "hit@3 (%)": 100 * v[1] / 12} for k, v in counts.items()])
    md.append(f"""## 4. Retrieval evaluation (12 labelled in-scope questions)

hit@1 = the correct policy is the top result; hit@3 = it is among the top three. A fixed-size chunk counts as correct if its character span overlaps the correct policy's section. The keyword baseline scores each section chunk by the number of distinct query words it contains (lowercased, scikit-learn stop words removed); ties keep handbook order.

{md_table(hit, floatfmt='.1f')}

Top-1 result of each method for every question (✓ correct, ✗ wrong; fixed-size chunks show the policies they overlap):

{md_table(pd.DataFrame(rows))}

Failure notes:

{chr(10).join(notes) if notes else '- No question fails with semantic retrieval, and the keyword baseline fails on none where semantic succeeds.'}
""")

    # ---- task 5: prompt and mock LLM (sample prompt)
    sample = answer_details(EVAL_QUESTIONS[5][0], store=store)
    md.append(f"""## 5. Prompt builder and mock LLM

`build_prompt(query, chunks, history)` (in `src/llm.py`) returns one string with the labelled sections **Goal, Context, Constraint, Format, Example** (the static parts are read from `prompts/system_prompt.md`), followed by Memory, Conversation history and Question. Each Context chunk is prefixed with its source tag: the policy ID, or `[MEMORY]` for remembered facts in Part E. When the context is insufficient the Context section holds `{'[NO RELEVANT CONTEXT]'}`.

`mock_llm(prompt)` is deterministic plain Python (same prompt, same output; no network call): it parses the Context section, builds the answer only from the first chunk (at most 78 words of it), and ends with that chunk's tag in square brackets, for example `[P05]` or `[MEMORY]`; if the context is marked insufficient it returns exactly `{REFUSAL}`. `answer(query)` retrieves the top 3 chunks, treats the context as sufficient only if the top-1 cosine score is at least `MIN_SCORE`, builds the prompt and calls `mock_llm`.

Prompt built for Q6 ("{EVAL_QUESTIONS[5][0]}"):

```
{sample['prompt']}
```

Answer: `{sample['answer']}`
""")

    # ---- task 6: hallucination check
    cal_in = [retrieve(q, k=1, store=store)[0]["score"] for q in CALIBRATION_IN_SCOPE]
    cal_off = [retrieve(q, k=1, store=store)[0]["score"] for q in CALIBRATION_OFF_TOPIC]
    suggested = choose_min_score(cal_in, cal_off)
    cal = pd.DataFrame([{"calibration question": q, "type": "in-scope", "top-1 score": s} for q, s in zip(CALIBRATION_IN_SCOPE, cal_in)]
                       + [{"calibration question": q, "type": "off-topic", "top-1 score": s} for q, s in zip(CALIBRATION_OFF_TOPIC, cal_off)])
    results = []
    for q, correct in EVAL_QUESTIONS + [(q, None) for q in OUT_OF_SCOPE]:
        d = answer_details(q, store=store)
        if correct:
            ok = d["sufficient"] and d["answer"].endswith(f"[{correct}]")
        else:
            ok = d["answer"] == REFUSAL
        results.append({"query": q, "scope": "in-scope" if correct else "out-of-scope", "expected": correct or "refuse",
                        "top-1 policy": d["top_policy"], "top-1 score": d["top_score"],
                        "answer cites / refuses": d["answer"][-5:] if d["answer"] != REFUSAL else "refused",
                        "correct": "yes" if ok else "no"})
    res = pd.DataFrame(results)
    ins, oos = res[res["scope"] == "in-scope"], res[res["scope"] == "out-of-scope"]
    wrongly_refused = int((ins["answer cites / refuses"] == "refused").sum())
    match_note = "matches" if abs(suggested - MIN_SCORE) < 1e-9 else f"DOES NOT MATCH the rule's value {suggested} (update src/llm.py)"
    md.append(f"""## 6. Hallucination check

**Choosing `MIN_SCORE`.** Evidence comes from a separate calibration set (not the 15 queries below): {len(CALIBRATION_IN_SCOPE)} in-scope paraphrases of handbook topics and {len(CALIBRATION_OFF_TOPIC)} off-topic questions, each scored by its top-1 cosine similarity to the section store.

{md_table(cal)}

Lowest in-scope calibration score: **{min(cal_in):.4f}**; highest off-topic calibration score: **{max(cal_off):.4f}**. {'They separate, so the threshold is set at their midpoint' if min(cal_in) > max(cal_off) else 'They overlap, so the threshold is the value with the best calibration accuracy'}: **`MIN_SCORE = {MIN_SCORE}`** in `src/llm.py` ({match_note}). The same single threshold is applied to all 15 queries.

{md_table(res)}

- In-scope questions answered with the correct policy ID: **{int((ins['correct'] == 'yes').sum())} of 12**.
- Out-of-scope questions correctly refused with exactly `{REFUSAL}`: **{int((oos['correct'] == 'yes').sum())} of 3**.
- In-scope questions wrongly refused by the threshold: **{wrongly_refused}**.
""")

    # ---- task 7: RAG versus fine-tuning
    md.append("""## 7. RAG versus fine-tuning

The care handbook changes often: the 30-minute and 60-minute delay limits, the INR amounts or the Cash on Delivery cap can be revised at any time.
With retrieval, a policy change is an edit to `policies.md` followed by re-embedding 12 chunks, which takes seconds and needs no labelled data or training run.
A fine-tuned model would bake the old numbers into its weights; every change would need new training examples, a new training run and a new evaluation, and until then it would confidently quote outdated rules.
Retrieval also makes every answer auditable: the answer cites the policy ID it came from, and when no policy matches, the `MIN_SCORE` check refuses instead of guessing.
A trained model is the better tool for **ticket routing (Part C)**: the six categories are fixed, there are hundreds of labelled tickets, and the task is a single class decision in milliseconds for every incoming ticket, which a classifier learns from examples far better than a similarity lookup against policy text.
The same holds for the refund-risk model in Part B, which learns numeric patterns (delays, ratings) that no handbook passage describes.
""")

    with open(REPORT, "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    print("\n".join(md))
    print(f"\nSUGGESTED MIN_SCORE from calibration: {suggested} (current {MIN_SCORE})")


if __name__ == "__main__":
    main()
