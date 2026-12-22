"""Part E: conversation memory for the care agent.

Three parts:
- a conversation buffer: every turn as {"role": "user" or "AI", "text": ...};
- key facts: a dictionary with the customer's name, city and last order ID mentioned;
- vector memory: each user turn embedded with the sentence-embedding model, with its turn number.

A context-window guard keeps the buffer view sent to the prompt within MAX_CONTEXT_TOKENS
(tokens approximated as whitespace-separated words). Older turns drop out of the buffer view
but are never deleted from the vector memory or the key facts.
"""
import re

from src.rag import cosine_sim
from src.text import embed

MAX_CONTEXT_TOKENS = 150

NAME_RE = re.compile(r"\b(?i:i am|i'm|my name is)\s+([A-Z][a-zA-Z]+)")
CITY_RE = re.compile(r"\bfrom\s+([A-Z][a-zA-Z]+)")
ORDER_RE = re.compile(r"\bORD\d{6}\b")


def count_tokens(text):
    """Approximate tokens as whitespace-separated words."""
    return len(str(text).split())


class Memory:
    def __init__(self):
        self.buffer = []       # every turn: {"role": "user" | "AI", "text": str}
        self.key_facts = {}    # name, city, last_order_id
        self.vectors = []      # user turns: {"turn": int, "text": str, "vector": np.ndarray}
        self.turns = 0         # number of user turns stored so far

    # ---- key facts
    def update_key_facts(self, text):
        """Update name ("I am ..." / "My name is ..."), city ("from ...") and the last order ID mentioned."""
        if m := NAME_RE.search(text):
            self.key_facts["name"] = m.group(1)
        if m := CITY_RE.search(text):
            self.key_facts["city"] = m.group(1)
        if ids := ORDER_RE.findall(text):
            self.key_facts["last_order_id"] = ids[-1]

    def get_fact(self, key, default=None):
        """Read a key fact with dict.get, so a missing fact never raises."""
        return self.key_facts.get(key, default)

    # ---- turns
    def add_user_turn(self, text):
        """Store a user turn in the buffer and the vector memory; returns its turn number."""
        self.turns += 1
        self.buffer.append({"role": "user", "text": text})
        self.vectors.append({"turn": self.turns, "text": text, "vector": embed([text])[0]})
        return self.turns

    def add_ai_turn(self, text):
        self.buffer.append({"role": "AI", "text": text})

    # ---- vector memory
    def recall(self, query, k=2):
        """The k past user turns most similar to `query` by cosine similarity:
        [{"turn", "text", "score"}], most similar first."""
        if not self.vectors:
            return []
        q = embed([query])[0]
        scored = [{"turn": v["turn"], "text": v["text"], "score": cosine_sim(q, v["vector"])} for v in self.vectors]
        return sorted(scored, key=lambda r: r["score"], reverse=True)[:k]

    # ---- context-window guard
    def history_for_prompt(self):
        """The most recent turns whose total approximate tokens fit within MAX_CONTEXT_TOKENS, oldest first."""
        view, used = [], 0
        for turn in reversed(self.buffer):
            n = count_tokens(turn["text"])
            if used + n > MAX_CONTEXT_TOKENS:
                break
            view.append(turn)
            used += n
        return list(reversed(view))

    def buffer_view_tokens(self):
        return sum(count_tokens(t["text"]) for t in self.history_for_prompt())

    def dropped_turns(self):
        """How many of the oldest turns are currently outside the buffer view."""
        return len(self.buffer) - len(self.history_for_prompt())
