"""Part E: the care agent (Perceive, Reason, Act, Observe) with tools and memory.

Run from the repository root:  python -m src.agent
Runs the 12-turn scripted session, the validation cases and the 8 scenarios, and writes
docs/agent_report.md.
"""
import os
import re

import pandas as pd

from src.llm import MIN_SCORE, REFUSAL, build_prompt, mock_llm
from src.memory import MAX_CONTEXT_TOKENS, Memory
from src.report import md_table
from src.text import classify_ticket
from src.tools import (ORDER_ID_RE, check_delay_compensation, get_order_details, predict_refund_risk,
                       search_policy)

REPORT = os.path.join("docs", "agent_report.md")
TOOLS = {"get_order_details", "check_delay_compensation", "predict_refund_risk", "search_policy"}

# Anything that looks like an order ID ("ORD" followed by at least one digit); validated separately.
ORDER_CANDIDATE_RE = re.compile(r"\bORD[0-9A-Za-z]*\d[0-9A-Za-z]*\b")
KEY_FACTS_Q_RE = re.compile(r"\b(remind me|what is my name|what's my name|who am i|which order)\b", re.I)
RECALL_Q_RE = re.compile(r"\b(what did i (ask|say|mention)|did i ask|earlier|previously)\b", re.I)
LATENESS_RE = re.compile(r"\b(late|delay\w*|compensat\w*|wait\w*|eta)\b", re.I)
REFUND_RE = re.compile(r"\brefund\w*\b", re.I)
INTRO_RE = re.compile(r"\b(?i:i am|i'm|my name is)\s+[A-Z]")

RULES = [
    ("R1", "Message is empty or whitespace only", "none", "polite refusal, no tool"),
    ("R2", "Message contains an order ID that is not ORD + exactly six digits (e.g. ORD00026)", "none",
     "polite refusal, no tool"),
    ("R3", "Message contains a well-formed order ID (any ticket category)",
     "`get_order_details`; if found, `check_delay_compensation`",
     "if the order is not found: stop after the one `get_order_details` call and refuse politely; otherwise the P01 compensation result is the first Context chunk"),
    ("R4", "No order ID, the message is about lateness or compensation, and an order ID is remembered in key facts",
     "same as R3 with the remembered ID", "answers follow-ups such as 'Will I get any compensation for it?'"),
    ("R5", "Question about the customer's own details ('remind me', 'my name', 'which order')", "none (key facts)",
     "key facts become the first Context chunk, tagged [MEMORY]"),
    ("R6", "Question about an earlier turn ('what did I ask', 'earlier')", "none (vector memory recall, k = 2)",
     "the recalled turns become the first Context chunks, tagged [MEMORY]"),
    ("R7", "The customer only introduces themselves ('I am ...', no question, no order ID)", "none (key facts)",
     "greeting built from key facts, tagged [MEMORY]"),
    ("R8", "R3/R4 found the order and the message mentions a refund", "also `predict_refund_risk`",
     "risk result added to the Context after the compensation chunk"),
    ("R9", "Anything else, i.e. a policy question (the ticket category picks this path)", "`search_policy`",
     f"retrieved policies are the Context if the top-1 score is at least MIN_SCORE = {MIN_SCORE}; otherwise exactly '{REFUSAL}'"),
]


def _step(trace, thought, action, action_input, observation):
    trace.append({"thought": thought, "action": action, "action_input": action_input, "observation": observation})
    return observation


def _compensation_text(details, comp):
    d = comp["delay_min"]
    when = (f"a delay of {d} minutes" if d > 0 else f"{-d} minutes early" if d < 0 else "exactly on time")
    if comp["compensation_inr"] > 0:
        verdict = f"Under policy P01 this delay earns INR {comp['compensation_inr']} compensation."
    else:
        verdict = "Under policy P01 no compensation applies (INR 0) because the delay is under 30 minutes."
    return (f"Order {details['order_id']} was promised in {details['promised_eta_min']} minutes and delivered in "
            f"{details['actual_delivery_min']} minutes, {when}. {verdict}")


def run_agent(message, session=None):
    """Answer one customer message.

    Perceive (raw text, any order ID found by regular expression, ticket category from
    classify_ticket), Reason (validate, then pick tools from the rule table R1-R9), Act (call the
    tools), Observe (put the tool results in the Context of build_prompt and call mock_llm).
    Returns {"answer", "trace", "tools_called", "rule", "memory"}; every trace entry has the keys
    thought, action, action_input and observation.
    """
    session = session if session is not None else Memory()
    trace = []
    text = message if isinstance(message, str) else ""

    # ---- Perceive
    candidates = ORDER_CANDIDATE_RE.findall(text)
    perceived = {"text": text, "order_id": candidates[0] if candidates else None,
                 "category": classify_ticket(text)[0] if text.strip() else None}
    _step(trace, "Perceive: read the message, look for an order ID with a regular expression and classify the ticket.",
          "perceive", text, perceived)

    def finish(answer, rule, memory_used=None, recalled=None):
        if text.strip():
            session.add_user_turn(text)
            session.add_ai_turn(answer)
        return {"answer": answer, "trace": trace, "rule": rule,
                "tools_called": [t["action"] for t in trace if t["action"] in TOOLS],
                "memory": {"component": memory_used, "recalled": recalled or [],
                           "buffer_view_tokens": prompt_tokens, "dropped_turns": dropped}}

    prompt_tokens, dropped = session.buffer_view_tokens(), session.dropped_turns()

    # ---- Reason: validation first
    if not text.strip():
        answer = ("Sorry, I didn't receive a message. Could you please type your question, or share your order ID "
                  "(for example ORD000123)?")
        _step(trace, "R1: the message is empty, so I refuse politely without calling any tool.", "refuse", text, answer)
        return finish(answer, "R1")
    oid = perceived["order_id"]
    if oid and not ORDER_ID_RE.match(oid):
        answer = (f"Sorry, {oid} does not look like a valid order ID. Order IDs are ORD followed by exactly six "
                  "digits, for example ORD000123. Could you please check it and send it again?")
        _step(trace, f"R2: {oid} is malformed, so I refuse politely without calling any tool.", "refuse", oid, answer)
        return finish(answer, "R2")

    session.update_key_facts(text)
    history = session.history_for_prompt()
    recalled = session.recall(text, k=2)
    facts = {"name": session.get_fact("name", "unknown"), "city": session.get_fact("city", "unknown"),
             "last_order_id": session.get_fact("last_order_id", "none")}
    memory_block = {"key_facts": facts,
                    "recalled": [f"turn {r['turn']} (similarity {r['score']:.4f}): {r['text']}" for r in recalled]}
    remembered = session.get_fact("last_order_id")
    use_id, rule = None, None
    if oid:
        use_id, rule = oid, "R3"
    elif LATENESS_RE.search(text) and remembered and not KEY_FACTS_Q_RE.search(text):
        use_id, rule = remembered, "R4"

    # ---- Act + Observe
    if use_id:
        why = ("R3: the message contains a well-formed order ID, so I look the order up and apply P01."
               if rule == "R3" else
               f"R4: no order ID here, but the message is about lateness/compensation and I remember {use_id}, so I use it.")
        details = _step(trace, why, "get_order_details", {"order_id": use_id}, get_order_details(use_id))
        if "error" in details:
            answer = (f"Sorry, I couldn't find order {use_id} in our records. Please check the order ID and send it "
                      "again, and I'll be happy to help.")
            _step(trace, "The order was not found, so I stop here and refuse politely without calling any other tool.",
                  "refuse", use_id, answer)
            return finish(answer, rule)
        comp = _step(trace, "The order exists; apply policy P01 to its delay.", "check_delay_compensation",
                     {"order_id": use_id}, check_delay_compensation(use_id))
        chunks = [{"source": "P01", "text": _compensation_text(details, comp)},
                  {"source": "get_order_details", "text": ", ".join(f"{k}: {v}" for k, v in details.items())}]
        if REFUND_RE.search(text):
            rule += "+R8"
            risk = _step(trace, "R8: the customer mentions a refund, so I also check the order's refund risk.",
                         "predict_refund_risk", {"order_id": use_id}, predict_refund_risk(use_id))
            if "error" not in risk:
                chunks.append({"source": "predict_refund_risk",
                               "text": f"refund-risk probability {risk['refund_risk_probability']:.4f} "
                                       f"(threshold {risk['risk_threshold']}, flagged: {risk['at_or_above_threshold']})"})
        component = "key facts (remembered order ID)" if rule.startswith("R4") else None
    elif KEY_FACTS_Q_RE.search(text):
        rule = "R5"
        fact_text = (f"Your name is {facts['name']}" + (f" and you are from {facts['city']}" if facts["city"] != "unknown" else "")
                     + f". The order you complained about is {facts['last_order_id']}.")
        _step(trace, "R5: the customer asks about their own details, so I answer from the key facts.",
              "read_key_facts", {}, facts)
        chunks = [{"source": "MEMORY", "text": fact_text}]
        component = "key facts"
    elif RECALL_Q_RE.search(text) and recalled:
        rule = "R6"
        _step(trace, "R6: the customer asks about an earlier turn, so I recall the most similar past turns.",
              "recall_memory", {"query": text, "k": 2}, recalled)
        chunks = [{"source": "MEMORY", "text": f"In turn {r['turn']} you asked: \"{r['text']}\" "
                                               f"(recalled from vector memory, similarity {r['score']:.4f})."}
                  for r in recalled]
        component = "vector memory"
    elif INTRO_RE.search(text) and "?" not in text:
        rule = "R7"
        _step(trace, "R7: the customer is introducing themselves, so I greet them using the key facts.",
              "read_key_facts", {}, facts)
        city = f" from {facts['city']}" if facts["city"] != "unknown" else ""
        chunks = [{"source": "MEMORY", "text": f"Hello {facts['name']}{city}, thank you for reaching out. "
                                               "How can I help you with your order today?"}]
        component = "key facts"
    else:
        rule = "R9"
        found = _step(trace, f"R9: this is a policy question (ticket category: {perceived['category']}), "
                             "so I search the policy handbook.", "search_policy", {"query": text}, search_policy(text))
        hits = found.get("results", [])
        sufficient = bool(hits) and hits[0]["score"] >= MIN_SCORE
        chunks = [{"source": h["policy_id"], "text": h["text"]} for h in hits] if sufficient else []
        component = None

    prompt = build_prompt(text, chunks, history=history, memory=memory_block)
    answer = _step(trace, "Observe: put the results in the Context of the prompt and let the mock LLM answer "
                          "from the first chunk.", "mock_llm", f"prompt with {len(chunks)} context chunk(s)",
                   mock_llm(prompt))
    return finish(answer, rule, component, recalled if rule == "R6" else None)


# ----------------------------------------------------------------------------- report
SCRIPT = [
    "Hi, I am Aarav from Pune.",
    "My order ORD000266 was very late.",
    "Will I get any compensation for it?",
    "Also what is the refund timeline for UPI?",
    "Can I use two promo codes next time?",
    "How do I change my registered mobile number?",
    "Do Gold members get free delivery?",
    "The app freezes on the cart page.",
    "What is the cancellation fee after the restaurant accepts?",
    "Is Cash on Delivery allowed for a 2500 rupee order?",
    "Remind me which order I complained about and what is my name?",
    "What did I ask earlier about changing my number?",
]
SCENARIOS = [
    ("ORD000266 was delivered so late, what do I get?", {"delay": 104, "inr": 100, "policy": "P01"}),
    ("Order ORD000047 arrived late", {"delay": 58, "inr": 50, "policy": "P01"}),
    ("ORD000009 reached after a long wait", {"delay": 30, "inr": 50, "policy": "P01"}),
    ("ORD000001 was a bit late", {"delay": 29, "inr": 0}),
    ("ORD000002 was fine, just checking the status", {"delay": 8, "inr": 0}),
    ("ORD999999 never reached me", {"tools": ["get_order_details"]}),
    ("Where is ORD00026?", {"tools": []}),
    ("How long does a card refund take?", {"tools_include": "search_policy", "policy": "P02"}),
]


def _comp(result):
    for t in result["trace"]:
        if t["action"] == "check_delay_compensation" and "error" not in t["observation"]:
            return t["observation"]
    return None


def expected_text(expected):
    parts = []
    if "delay" in expected:
        parts.append(f"delay {expected['delay']}, INR {expected['inr']}")
    if "tools" in expected:
        parts.append("only get_order_details called, polite refusal" if expected["tools"] else "malformed ID rejected, no tool called")
    if "tools_include" in expected:
        parts.append("no order ID, search_policy used")
    if "policy" in expected:
        parts.append(f"policy {expected['policy']}" + (" cited" if "tools_include" in expected else ""))
    return ", ".join(parts)


def scenario_check(result, expected):
    comp = _comp(result)
    ok = True
    if "delay" in expected:
        ok &= comp is not None and comp["delay_min"] == expected["delay"] and comp["compensation_inr"] == expected["inr"]
    if "policy" in expected:
        ok &= result["answer"].endswith(f"[{expected['policy']}]")
    if "tools" in expected:
        ok &= result["tools_called"] == expected["tools"]
    if "tools_include" in expected:
        ok &= expected["tools_include"] in result["tools_called"]
    return bool(ok)


def main():
    md = ["# Agent report (Part E)\n"]

    rules = pd.DataFrame(RULES, columns=["rule", "when", "tools", "result"])
    md.append(f"""## 1. Tools and agent loop

`src/tools.py` has four plain functions with docstrings, each returning a dictionary: `get_order_details(order_id)`, `check_delay_compensation(order_id)` (P01: delay of 30 minutes or more -> INR 50, 60 minutes or more -> INR 100, otherwise INR 0), `predict_refund_risk(order_id)` (Part A features + `models/model_v2.pkl` + `RISK_THRESHOLD`) and `search_policy(query)` (Part D retrieval, top 3). A malformed or unknown order ID returns `{{"error": ...}}` instead of raising.

`run_agent(message, session)` in `src/agent.py` runs four stages and returns the answer and a `trace` (every entry has `thought`, `action`, `action_input`, `observation`):

1. **Perceive**: the raw text, the first order ID found by the regular expression `ORD` + digits, and the ticket category from `classify_ticket`.
2. **Reason**: validate first (empty message, malformed ID), then choose tools with the rule table below. The ticket category only picks the policy-question path: any well-formed order ID (or a remembered one when the message is about lateness or compensation) triggers `get_order_details` and `check_delay_compensation` regardless of the category.
3. **Act**: call the chosen tools.
4. **Observe**: put the tool results (or the key facts / recalled turn for memory questions, tagged `[MEMORY]`) as the Context of `build_prompt`, together with the key facts, the buffer view and the recalled turns, and let `mock_llm` produce the answer.

Rule table (checked in this order; it is the code's logic, not an example list):

{md_table(rules)}
""")

    # ---- validation
    val_rows = []
    for msg in ["Where is ORD00026?", "   ", "ORD999999 never reached me"]:
        r = run_agent(msg, Memory())
        val_rows.append({"message": repr(msg), "rule": r["rule"], "tools called": ", ".join(r["tools_called"]) or "none",
                         "answer": r["answer"]})
    md.append(f"""## 2. Validation behaviour

{md_table(pd.DataFrame(val_rows))}

A malformed ID and an empty message are refused with no tool call; a well-formed but unknown ID calls `get_order_details` exactly once (it returns the not-found error) and no other tool before the polite refusal.
""")

    # ---- scripted session
    session = Memory()
    rows, checks = [], {}
    for n, msg in enumerate(SCRIPT, start=1):
        r = run_agent(msg, session)
        m = r["memory"]
        rows.append({"turn": n, "user": msg, "answer": r["answer"], "rule": r["rule"],
                     "tools called": ", ".join(r["tools_called"]) or "none",
                     "memory used": m["component"] or "-",
                     "buffer view (tokens)": m["buffer_view_tokens"],
                     "older turns dropped from buffer view": f"yes ({m['dropped_turns']} turns)" if m["dropped_turns"] else "no",
                     "recalled turns": "; ".join(f"turn {x['turn']} ({x['score']:.4f})" for x in m["recalled"]) or "-"})
        checks[n] = r
    t3, t11, t12 = checks[3]["answer"], checks[11]["answer"], checks[12]["answer"]
    top12 = checks[12]["memory"]["recalled"][0] if checks[12]["memory"]["recalled"] else {"turn": None, "score": 0}
    max_tokens = max(row["buffer view (tokens)"] for row in rows)
    first_drop = next((row["turn"] for row in rows if row["older turns dropped from buffer view"] != "no"), None)
    check_rows = pd.DataFrame([
        {"check": "turn 3 states a delay of 104 minutes and INR 100 for ORD000266", "result": "104" in t3 and "INR 100" in t3 and "ORD000266" in t3,
         "memory component": "key facts (last order ID ORD000266, remembered from turn 2)"},
        {"check": "turn 11 names ORD000266 and Aarav", "result": "ORD000266" in t11 and "Aarav" in t11,
         "memory component": "key facts (name from turn 1, last order ID from turn 2), after older turns left the buffer view"},
        {"check": "turn 12 refers to the registered mobile number question and names turn 6",
         "result": "turn 6" in t12 and "mobile number" in t12,
         "memory component": f"vector memory recall: turn {top12['turn']}, similarity {top12['score']:.4f}"},
        {"check": f"buffer view never exceeds {MAX_CONTEXT_TOKENS} tokens", "result": max_tokens <= MAX_CONTEXT_TOKENS,
         "memory component": f"context-window guard (largest view: {max_tokens} tokens)"},
        {"check": "older turns dropped from the buffer view by turn 11", "result": first_drop is not None and first_drop <= 11,
         "memory component": f"first dropped at turn {first_drop}"},
    ])
    md.append(f"""## 3. Memory

`Memory` in `src/memory.py` has three parts: a **conversation buffer** (every turn as `{{"role": "user" | "AI", "text": ...}}`), **key facts** (name from "I am ..."/"My name is ...", city from "from ...", and the last order ID mentioned; always read with `.get()` and a default) and **vector memory** (each user turn embedded with `all-MiniLM-L6-v2` and stored with its turn number; `recall(query, k=2)` returns the most similar past turns by cosine similarity). The context-window guard `MAX_CONTEXT_TOKENS = {MAX_CONTEXT_TOKENS}` (tokens = whitespace-separated words) makes `history_for_prompt()` return only the most recent turns that fit; older turns leave the buffer view but stay in the vector memory and key facts.

## 4. Scripted 12-turn session (one session)

"Buffer view" is the history placed in the prompt for that turn (previous turns only).

{md_table(pd.DataFrame(rows))}

Checks:

{md_table(check_rows)}
""")

    # ---- scenarios
    sc_rows = []
    for n, (msg, expected) in enumerate(SCENARIOS, start=1):
        r = run_agent(msg, Memory())
        comp = _comp(r)
        cited = re.search(r"\[(P\d{2})\]$", r["answer"])
        exp_text = expected_text(expected)
        sc_rows.append({"#": n, "message": msg, "tools called": ", ".join(r["tools_called"]) or "none",
                        "delay (min)": comp["delay_min"] if comp else "-",
                        "compensation (INR)": comp["compensation_inr"] if comp else "-",
                        "policy cited": cited.group(1) if cited else "-", "expected": exp_text,
                        "matches": "yes" if scenario_check(r, expected) else "NO", "answer": r["answer"]})
    sc = pd.DataFrame(sc_rows)
    md.append(f"""## 5. Scenario evaluation (fresh session each)

{md_table(sc)}

**{int((sc['matches'] == 'yes').sum())} of {len(sc)} scenarios match the expected result**, including the boundary cases of exactly 30 minutes (INR 50) and 29 minutes (INR 0).
""")

    md.append("""## 6. Single agent or several

This care copilot is built as a single agent because every request is short, has one goal, and needs at most two or three tool calls chosen by a fixed rule table; one loop with one memory keeps the trace easy to audit and the answer fast.
Splitting it would add hand-offs, more prompts and more places for context to be lost, with no gain at this scale.
I would split it into several agents if the work grew into separate specialised flows, for example refund disputes that need multi-step investigation, payment reconciliation with bank systems, or a high volume of policy questions in several languages.
Then a **router agent** would classify the message (Part C) and pass `{message, category, order ID, key facts}` to one specialist.
An **order agent** would own `get_order_details`, `check_delay_compensation` and `predict_refund_risk` and return a structured result (`{order_id, delay_min, compensation_inr, risk}`).
A **policy agent** would own `search_policy` and the RAG prompt and return the cited answer or the refusal.
A **memory/response agent** would hold the session memory, merge the specialists' results into one reply and update the key facts.
Each hand-off passes a small structured dictionary rather than the whole conversation, so every agent sees only what it needs.
""")
    with open(REPORT, "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
