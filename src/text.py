"""Part C: ticket text cleaning, Bag of Words / TF-IDF, and two ticket classifiers.

Run from the repository root:  python -m src.text
Writes models/ticket_tfidf_v1.pkl, models/ticket_mlp_v1.pt and docs/text_report.md.
The sentence-embedding helpers (get_embedder, embed) are reused in Parts D and E.
"""
import math
import os
import re
from collections import Counter

import joblib
import numpy as np
import pandas as pd
import torch
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from torch import nn

from src.report import md_table

RANDOM_STATE = 42
TICKETS_PATH = os.path.join("data", "raw", "tickets.csv")
TFIDF_MODEL_PATH = os.path.join("models", "ticket_tfidf_v1.pkl")
MLP_MODEL_PATH = os.path.join("models", "ticket_mlp_v1.pt")
REPORT = os.path.join("docs", "text_report.md")
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
EMBEDDING_DIM = 384

# Classifier used for routing in Parts E and F ("tfidf" or "mlp"), chosen in section 6 of the report.
ROUTING_CLASSIFIER = "mlp"

# MLP settings
HIDDEN = 128
DROPOUT = 0.3
LEARNING_RATE = 1e-3
EPOCHS = 200

URL_RE = re.compile(r"(https?://\S+|www\.\S+)")
ORDER_REF_RE = re.compile(r"(\border\s*)?#?\bord\d+\b")
MENTION_RE = re.compile(r"@\w+")
HASHTAG_RE = re.compile(r"#\w+")
NON_LETTER_RE = re.compile(r"[^a-z\s]")

_stemmer = PorterStemmer()
_cache = {}


# ----------------------------------------------------------------------------- cleaning
def clean_text(s):
    """Lowercase; remove web addresses, order references (e.g. 'order #ORD000123'), user
    mentions and hashtags with regular expressions; remove punctuation and digits; and
    tokenise into a list of words.

    Order references are removed before hashtags because '#ord000123' also looks like a hashtag.
    """
    s = str(s).lower()
    s = URL_RE.sub(" ", s)
    s = ORDER_REF_RE.sub(" ", s)
    s = MENTION_RE.sub(" ", s)
    s = HASHTAG_RE.sub(" ", s)
    s = NON_LETTER_RE.sub(" ", s)
    return s.split()


def preprocess(s):
    """clean_text, then remove scikit-learn's English stop words and apply Porter stemming."""
    return [_stemmer.stem(w) for w in clean_text(s) if w not in ENGLISH_STOP_WORDS]


def light_clean(s):
    """Lightly cleaned text (clean_text joined back into a string, no stemming) for embeddings."""
    return " ".join(clean_text(s))


# ----------------------------------------------------------------------------- embeddings
def get_embedder():
    """The all-MiniLM-L6-v2 sentence-embedding model on CPU (loaded once, then cached)."""
    if "embedder" not in _cache:
        from sentence_transformers import SentenceTransformer
        try:  # use the locally cached copy if there is one (no network call)
            _cache["embedder"] = SentenceTransformer(EMBEDDING_MODEL, device="cpu", local_files_only=True)
        except Exception:  # first run: download once from the public Hugging Face hub
            _cache["embedder"] = SentenceTransformer(EMBEDDING_MODEL, device="cpu")
    return _cache["embedder"]


def embed(texts):
    """Embed a list of strings into a (n, 384) float32 NumPy array."""
    vectors = get_embedder().encode(list(texts), convert_to_numpy=True, show_progress_bar=False)
    assert vectors.shape[1] == EMBEDDING_DIM, vectors.shape
    return vectors.astype(np.float32)


# ----------------------------------------------------------------------------- TF-IDF by hand
def tfidf_manual(corpus, doc_index, term):
    """TF-IDF of `term` in document `doc_index` of `corpus` (a list of token lists, or of raw
    strings, which are preprocessed first).

    tf  = (count of the term in the document) / (total terms in the document)
    idf = log(total documents / documents containing the term)   (natural log)
    returns tf * idf (0.0 if the document is empty or no document contains the term).
    """
    docs = [preprocess(d) if isinstance(d, str) else list(d) for d in corpus]
    doc = docs[doc_index]
    if not doc:
        return 0.0
    tf = doc.count(term) / len(doc)
    df = sum(1 for d in docs if term in d)
    if df == 0:
        return 0.0
    return tf * math.log(len(docs) / df)


# ----------------------------------------------------------------------------- network
class TicketMLP(nn.Module):
    """Two linear layers with a ReLU and dropout between them; outputs raw logits."""

    def __init__(self, input_dim=EMBEDDING_DIM, hidden=HIDDEN, n_classes=6, dropout=DROPOUT):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(input_dim, hidden), nn.ReLU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, n_classes))

    def forward(self, x):
        return self.net(x)


def train_mlp(X_train, y_train, n_classes):
    """Full-batch training with the five-step loop; returns the model and the loss every 10 epochs."""
    torch.manual_seed(RANDOM_STATE)
    model = TicketMLP(X_train.shape[1], HIDDEN, n_classes, DROPOUT)
    loss_fn = nn.CrossEntropyLoss()  # applied to raw logits and integer class indices
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    X = torch.tensor(X_train, dtype=torch.float32)
    y = torch.tensor(y_train, dtype=torch.long)
    history = []
    for epoch in range(1, EPOCHS + 1):
        model.train()
        optimizer.zero_grad()          # 1. clear gradients
        logits = model(X)              # 2. forward pass
        loss = loss_fn(logits, y)      # 3. loss
        loss.backward()                # 4. backward pass
        optimizer.step()               # 5. parameter update
        if epoch % 10 == 0:
            history.append({"epoch": epoch, "training loss": float(loss.item())})
    return model, history


def mlp_predict_proba(model, X):
    """Class probabilities from the network in evaluation mode with no gradient tracking."""
    model.eval()
    with torch.no_grad():
        return torch.softmax(model(torch.tensor(X, dtype=torch.float32)), dim=1).numpy()


# ----------------------------------------------------------------------------- routing
def _load_router():
    if "router" not in _cache:
        if ROUTING_CLASSIFIER == "tfidf":
            _cache["router"] = joblib.load(TFIDF_MODEL_PATH)
        else:
            saved = torch.load(MLP_MODEL_PATH, weights_only=False)
            model = TicketMLP(saved["input_dim"], saved["hidden"], len(saved["classes"]), saved["dropout"])
            model.load_state_dict(saved["state_dict"])
            _cache["router"] = (model, saved["classes"])
    return _cache["router"]


def classify_ticket(text):
    """Route a ticket: return (category, confidence) from the chosen classifier
    (confidence = the predicted class's probability)."""
    router = _load_router()
    if ROUTING_CLASSIFIER == "tfidf":
        proba = router.predict_proba([text])[0]
        classes = router.classes_
    else:
        model, classes = router
        proba = mlp_predict_proba(model, embed([light_clean(text)]))[0]
    best = int(np.argmax(proba))
    return str(classes[best]), float(proba[best])


# ----------------------------------------------------------------------------- reporting helpers
def per_class_table(y_true, y_pred, classes):
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=classes, zero_division=0)
    table = pd.DataFrame({"category": classes, "precision": p, "recall": r, "F1": f, "support": s})
    return table, f1_score(y_true, y_pred, labels=classes, average="macro")


def confusion_md(y_true, y_pred, classes):
    cm = confusion_matrix(y_true, y_pred, labels=classes)
    df = pd.DataFrame(cm, columns=[f"pred {c}" for c in classes])
    df.insert(0, "true \\ predicted", classes)
    return md_table(df)


def lemma(word, lemmatizer):
    v = lemmatizer.lemmatize(word, "v")
    return v if v != word else lemmatizer.lemmatize(word, "n")


def _example_tickets(texts):
    """Five varied tickets: with a web address, a mention/hashtag, an order reference, upper case, and '!!!'."""
    picks = []
    tests = [lambda t: "http" in t, lambda t: "@" in t, lambda t: "#ORD" in t,
             lambda t: t.isupper(), lambda t: t.endswith("!!!") or "!!!" in t]
    for test in tests:
        for i, t in enumerate(texts):
            if test(t) and i not in picks:
                picks.append(i)
                break
    for i in range(len(texts)):
        if len(picks) >= 5:
            break
        if i not in picks:
            picks.append(i)
    return picks[:5]


def routing_reason(chosen, better, macro_tfidf, macro_mlp, err_tfidf, err_mlp):
    mine, theirs = (macro_tfidf, macro_mlp) if chosen == "tfidf" else (macro_mlp, macro_tfidf)
    e_mine, e_theirs = (err_tfidf, err_mlp) if chosen == "tfidf" else (err_mlp, err_tfidf)
    if chosen == better and chosen == "mlp":
        return (f"It has the higher test macro-F1 ({mine:.4f} versus {theirs:.4f}) and makes {e_mine} errors on the "
                f"test tickets versus {e_theirs}; sentence embeddings capture the meaning of the main complaint "
                "instead of counting shared words. It needs the embedding model at inference, "
                "which the agent already loads for policy retrieval and memory, and it still classifies a ticket "
                "in milliseconds.")
    if chosen == better:
        return (f"It has the higher test macro-F1 ({mine:.4f} versus {theirs:.4f}) and makes {e_mine} errors on the "
                f"test tickets versus {e_theirs}; it is also small and fast and "
                "needs no embedding model at inference, which suits routing every incoming ticket within seconds.")
    return (f"It has the lower test macro-F1 ({mine:.4f} versus {theirs:.4f}) but is kept for routing because it is "
            "smaller and faster at inference.")


def likely_cause(text, pred, top_terms):
    """A short, data-based reason for a misclassification."""
    if ", also " in text.lower():
        return f"second, distracting complaint after ', also' pulls the ticket toward `{pred}`"
    overlap = [w for w in preprocess(text) if w in top_terms.get(pred, [])]
    if overlap:
        return f"vocabulary overlap: stems {', '.join(repr(w) for w in dict.fromkeys(overlap))} are strong signals of `{pred}`"
    return "ambiguity: the text has few category-specific words, so the classes are hard to tell apart"


# ----------------------------------------------------------------------------- main
def main():
    from nltk.stem import WordNetLemmatizer

    tk = pd.read_csv(TICKETS_PATH)
    texts = tk["ticket_text"].tolist()
    md = ["# Text report (Part C)\n", f"Data: `{TICKETS_PATH}` ({len(tk)} tickets).\n"]

    # ---- task 1: cleaning
    cleaned = [clean_text(t) for t in texts]
    joined = [" ".join(c) for c in cleaned]
    checks = {"web address": r"https?://|www\.", "mention": r"@", "hashtag": r"#", "order reference": r"ord\d",
              "punctuation": r"[^\w\s]", "digit": r"\d"}
    check_rows = [{"pattern": k, "tickets still containing it after clean_text": sum(bool(re.search(v, j)) for j in joined)}
                  for k, v in checks.items()]
    assert all(r["tickets still containing it after clean_text"] == 0 for r in check_rows)
    ex = pd.DataFrame([{"original": texts[i], "clean_text": " ".join(cleaned[i]),
                        "preprocess": " ".join(preprocess(texts[i]))} for i in _example_tickets(texts)])
    lem = WordNetLemmatizer()
    freq = Counter(w for c in cleaned for w in c if w not in ENGLISH_STOP_WORDS)
    diffs = [(w, n, _stemmer.stem(w), lemma(w, lem)) for w, n in freq.most_common() if _stemmer.stem(w) != lemma(w, lem)]
    diff_table = pd.DataFrame(diffs[:3], columns=["word", "count in corpus", "Porter stem (chosen)", "WordNet lemma"])
    md.append(f"""## 1. Text cleaning (`clean_text`, `preprocess`)

`clean_text(s)`, in order: lowercase; remove web addresses, order references such as `order #ORD000123`, user mentions and hashtags with regular expressions (order references first, because `#ord000123` also matches the hashtag pattern); remove punctuation and digits; split into words. `preprocess(s)` additionally removes scikit-learn's English stop-word list and applies **Porter stemming** (NLTK).

Check on all {len(tk)} tickets (0 means none left):

{md_table(pd.DataFrame(check_rows))}

Five original tickets next to their cleaned forms:

{md_table(ex)}

Three words from this corpus where stemming and lemmatization give different results:

{md_table(diff_table)}

**Chosen: stemming.** For routing, a token only has to be the same feature every time a word appears; it does not have to be a readable word. Porter stemming is fast, needs no part-of-speech tagging or dictionary, and maps variants such as `refund`/`refunded`/`refunds` and `deliver`/`delivered` to one feature, which is what a classifier needs on short, noisy tickets; the odd-looking stems (such as `{diff_table.iloc[0]['Porter stem (chosen)']}`) do no harm.
""")

    # ---- task 2: Bag of Words and TF-IDF
    bow = CountVectorizer(analyzer=preprocess)
    B = bow.fit_transform(texts)
    tfv = TfidfVectorizer(analyzer=preprocess)
    T = tfv.fit_transform(texts)
    zero = lambda M: 100 * (1 - M.nnz / (M.shape[0] * M.shape[1]))
    corpus = [preprocess(t) for t in texts]
    term = "refund"
    doc_i = next(i for i, d in enumerate(corpus) if term in d)
    doc = corpus[doc_i]
    count, total = doc.count(term), len(doc)
    df_t = sum(1 for d in corpus if term in d)
    tf, idf = count / total, math.log(len(corpus) / df_t)
    value = tfidf_manual(corpus, doc_i, term)
    assert abs(value - tf * idf) < 1e-12
    scores = sorted(((w, tfidf_manual(corpus, doc_i, w)) for w in set(doc)), key=lambda x: (-x[1], x[0]))[:5]
    md.append(f"""## 2. Bag of Words and TF-IDF

Both are built over the preprocessed tickets (all {len(texts)}), using `preprocess` as the analyzer.

| matrix | vocabulary size | shape | zero cells (%) |
|---|---|---|---|
| Bag of Words (`CountVectorizer`) | {len(bow.vocabulary_)} | {B.shape[0]} x {B.shape[1]} | {zero(B):.2f} |
| TF-IDF (`TfidfVectorizer`) | {len(tfv.vocabulary_)} | {T.shape[0]} x {T.shape[1]} | {zero(T):.2f} |

**`tfidf_manual(corpus, doc_index, term)`**: tf = (count of the term in the document) / (total terms in the document); idf = ln(total documents / documents containing the term); result = tf x idf.

Worked example: ticket index {doc_i} (`{tk.loc[doc_i, 'ticket_id']}`), term `{term}`.

- Original text: "{texts[doc_i]}"
- Preprocessed tokens ({total}): `{' '.join(doc)}`
- tf = {count} / {total} = **{tf:.6f}**
- documents containing `{term}` = {df_t} of {len(corpus)}; idf = ln({len(corpus)} / {df_t}) = ln({len(corpus) / df_t:.6f}) = **{idf:.6f}**
- tf x idf = {tf:.6f} x {idf:.6f} = **{tf * idf:.6f}**
- `tfidf_manual(corpus, {doc_i}, "{term}")` returns **{value:.6f}** (matches).

Five highest-scoring terms of this ticket under `tfidf_manual`:

{md_table(pd.DataFrame(scores, columns=['term', 'tfidf_manual']), floatfmt='.6f')}
""")

    # ---- task 3: class balance
    balance = tk["category"].value_counts().sort_index().rename_axis("category").reset_index(name="tickets")
    md.append(f"""## 3. Class balance

{md_table(balance)}
""")

    # ---- task 4: classifier 1
    classes = sorted(tk["category"].unique())
    idx_train, idx_test = train_test_split(np.arange(len(tk)), test_size=0.2, stratify=tk["category"],
                                           random_state=RANDOM_STATE)
    X_tr_text, X_te_text = [texts[i] for i in idx_train], [texts[i] for i in idx_test]
    y_tr, y_te = tk["category"].to_numpy()[idx_train], tk["category"].to_numpy()[idx_test]
    clf1 = Pipeline([("tfidf", TfidfVectorizer(analyzer=preprocess)),
                     ("model", LogisticRegression(max_iter=5000, random_state=RANDOM_STATE))]).fit(X_tr_text, y_tr)
    os.makedirs("models", exist_ok=True)
    joblib.dump(clf1, TFIDF_MODEL_PATH)
    pred1 = clf1.predict(X_te_text)
    t1, macro1 = per_class_table(y_te, pred1, classes)
    cm1 = confusion_matrix(y_te, pred1, labels=classes)
    assert (cm1.sum(axis=1) == pd.Series(y_te).value_counts().reindex(classes).to_numpy()).all()
    md.append(f"""## 4. Classifier 1: TF-IDF + logistic regression

Split 80/20 with `train_test_split(..., test_size=0.2, stratify=category, random_state=42)`: {len(idx_train)} training and {len(idx_test)} test tickets ({pd.Series(y_te).value_counts().min()} per class in the test set). The TF-IDF vectoriser is fitted on the training tickets only (inside the pipeline). Saved to `{TFIDF_MODEL_PATH}`.

{md_table(t1)}

**Macro-F1: {macro1:.4f}**

Confusion matrix (rows = true category, columns = predicted; each row sums to the true count of that class in the test set):

{confusion_md(y_te, pred1, classes)}
""")

    # ---- task 5: classifier 2
    emb = embed([light_clean(t) for t in texts])
    assert emb.shape == (len(texts), EMBEDDING_DIM)
    label_index = {c: i for i, c in enumerate(classes)}
    y_tr_i = np.array([label_index[c] for c in y_tr])
    y_te_i = np.array([label_index[c] for c in y_te])
    mlp, history = train_mlp(emb[idx_train], y_tr_i, len(classes))
    torch.save({"state_dict": mlp.state_dict(), "classes": classes, "input_dim": EMBEDDING_DIM,
                "hidden": HIDDEN, "dropout": DROPOUT}, MLP_MODEL_PATH)
    proba_te = mlp_predict_proba(mlp, emb[idx_test])
    proba_tr = mlp_predict_proba(mlp, emb[idx_train])
    pred2 = np.array([classes[i] for i in proba_te.argmax(axis=1)])
    t2, macro2 = per_class_table(y_te, pred2, classes)
    train_macro2 = f1_score(y_tr, [classes[i] for i in proba_tr.argmax(axis=1)], average="macro")
    loss_fn = nn.CrossEntropyLoss()
    with torch.no_grad():
        mlp.eval()
        train_loss = float(loss_fn(mlp(torch.tensor(emb[idx_train])), torch.tensor(y_tr_i)).item())
        test_loss = float(loss_fn(mlp(torch.tensor(emb[idx_test])), torch.tensor(y_te_i)).item())
    hist = pd.DataFrame(history)
    gap = train_macro2 - macro2
    md.append(f"""## 5. Classifier 2: sentence embeddings + PyTorch network

- **Input**: tickets lightly cleaned with `clean_text` (not stemmed), encoded with `{EMBEDDING_MODEL}`; the code asserts the embedding matrix is {emb.shape[0]} x {emb.shape[1]} (384 columns). Same train/test split as classifier 1.
- **Network**: `Linear(384, {HIDDEN})` -> `ReLU` -> `Dropout({DROPOUT})` -> `Linear({HIDDEN}, {len(classes)})`, producing raw logits.
- **Loss**: `nn.CrossEntropyLoss` on the raw logits and integer class indices.
- **Optimiser**: Adam, learning rate **{LEARNING_RATE}**; **{EPOCHS} epochs**, full batch, `torch.manual_seed(42)`.
- **Loop**, every epoch in this order: clear gradients (`optimizer.zero_grad()`), forward pass, loss, backward pass (`loss.backward()`), parameter update (`optimizer.step()`).
- **Regularization: dropout (p = {DROPOUT})**. With only {len(idx_train)} training tickets and {EMBEDDING_DIM * HIDDEN + HIDDEN + HIDDEN * len(classes) + len(classes):,} parameters, the network could memorise the training set; dropout randomly silences hidden units during training so it cannot rely on any single unit, which reduces overfitting. It is switched off automatically in evaluation mode.
- Test-set evaluation uses `model.eval()` inside `torch.no_grad()`, so no gradients are computed and no weights change. Weights saved to `{MLP_MODEL_PATH}`.

Training loss every 10 epochs:

{md_table(hist)}

{md_table(t2)}

**Macro-F1: {macro2:.4f}** (training macro-F1 {train_macro2:.4f}; final training loss {train_loss:.4f}, test loss {test_loss:.4f}).

{confusion_md(y_te, pred2, classes)}

The training loss falls steadily from {hist['training loss'].iloc[0]:.4f} to {hist['training loss'].iloc[-1]:.4f}, so the network fits the training tickets well. The test loss ({test_loss:.4f}) is {'well above' if test_loss > 1.5 * train_loss else 'close to'} the training loss ({train_loss:.4f}) and training macro-F1 exceeds test macro-F1 by {gap:.4f}, which {'shows some overfitting' if gap > 0.05 else 'shows little overfitting'}: {'the network has partly memorised the training tickets, which dropout only partly prevents' if gap > 0.05 else 'dropout keeps the network close to its training performance on unseen tickets'}.
""")

    # ---- task 6: compare and analyse
    comp = pd.DataFrame({"category": classes, "TF-IDF + LR F1": t1["F1"].to_numpy(), "Embeddings + MLP F1": t2["F1"].to_numpy()})
    comp.loc[len(comp)] = ["**macro-F1**", macro1, macro2]
    better, other = ("tfidf", "mlp") if macro1 >= macro2 else ("mlp", "tfidf")
    names = {"tfidf": "TF-IDF + LR", "mlp": "Embeddings + MLP"}
    preds = {"tfidf": pred1, "mlp": pred2}
    coefs = clf1.named_steps["model"].coef_
    vocab = clf1.named_steps["tfidf"].get_feature_names_out()
    top_terms = {c: [vocab[j] for j in np.argsort(coefs[k])[::-1][:15]] for k, c in enumerate(clf1.classes_)}
    errors = []
    for which in [better, other]:
        wrong = [k for k in range(len(idx_test)) if preds[which][k] != y_te[k]]
        if which == better:
            chosen = wrong[:10]
        else:
            seen = {e["test position"] for e in errors}
            chosen = [k for k in wrong if k not in seen][:max(0, 5 - len(errors))]
        for k in chosen:
            errors.append({"test position": k, "classifier": names[which], "ticket text": X_te_text[k],
                           "true category": y_te[k], "predicted": preds[which][k],
                           "likely cause": likely_cause(X_te_text[k], preds[which][k], top_terms)})
    err = pd.DataFrame(errors).drop(columns="test position")
    check_text = "my order has not arrived and it is late"
    md.append(f"""## 6. Comparison and error analysis

{md_table(comp)}

Wrong test predictions ({names[better]}'s errors first{', then ' + names[other] + "'s to reach five" if (preds[better] != y_te).sum() < 5 else ''}):

{md_table(err)}

**Routing classifier: {names[ROUTING_CLASSIFIER]}** (`ROUTING_CLASSIFIER = "{ROUTING_CLASSIFIER}"` in `src/text.py`). {routing_reason(ROUTING_CLASSIFIER, better, macro1, macro2, int((pred1 != y_te).sum()), int((pred2 != y_te).sum()))} Limitation: this choice is made on the test set (the brief's stated exception), so its test score is a slightly optimistic estimate of how it will route new tickets.

`classify_ticket(text)` returns `(category, confidence)` from the chosen classifier. Check: `classify_ticket("{check_text}")` returns `{classify_ticket(check_text)}`.
""")
    if ROUTING_CLASSIFIER != better:
        print(f"NOTE: the better classifier on the test set is {better}; ROUTING_CLASSIFIER is {ROUTING_CLASSIFIER}.")

    with open(REPORT, "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
