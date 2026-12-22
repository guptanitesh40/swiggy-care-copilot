# Swiggy Care Copilot

## Overview

Swiggy Care Copilot is one Python repository that helps a food-delivery care team act before customers complain. It is built in six connected Parts:

- **Part A** audits and cleans the synthetic order data and builds a feature table.
- **Part B** groups customers into segments and trains a refund-risk model with a cost-based decision threshold.
- **Part C** cleans ticket text and trains two ticket classifiers (TF-IDF + logistic regression, sentence embeddings + a PyTorch network).
- **Part D** answers care-policy questions from the policy handbook by retrieval (RAG) with a deterministic mock LLM.
- **Part E** wraps everything into a tool-using care agent with conversation memory.
- **Part F** serves the model, the classifier and the agent through a local FastAPI app and documents the system.

All data is **synthetic**, produced by `src/generate_data.py` with a fixed seed. It imitates a food-delivery care operation; it is not Swiggy's data and contains no real customer information. Money is stated in INR throughout. Everything runs locally on a laptop CPU with free, open-source libraries; no API key, paid service or cloud account is used.

## Setup

Requires Python 3.12 or newer (the pinned NumPy 2.5.5 needs Python 3.12).

```
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -c "import nltk; nltk.download('wordnet'); nltk.download('omw-1.4')"
```

The sentence-embedding model `all-MiniLM-L6-v2` is downloaded once from the public Hugging Face model hub the first time it is used, then cached and run locally. On macOS, XGBoost may need the OpenMP runtime (`brew install libomp`) if it fails to import.

## How to reproduce

Run these commands from the repository root, in this order. Each step reads the files written by the steps before it.

```
python src/generate_data.py      # 1. data/raw/orders.csv, tickets.csv, policies.md
python -m src.data               # 2. docs/data_audit.md, docs/eda_findings.md, data/processed/orders_clean.csv
python -m src.features           # 3. data/processed/orders_features.csv
python -m src.segments           # 4. data/processed/orders_model.csv, customer_segments.csv, models/segmenter.pkl
python -m src.train              # 5. models/model_v1.pkl, models/model_v2.pkl, models/model_registry.md, docs/modelling_report.md
python -m src.text               # 6. models/ticket_tfidf_v1.pkl, models/ticket_mlp_v1.pt, docs/text_report.md
python -m src.rag                # 7. data/processed/policy_store.jsonl, docs/rag_report.md
python -m src.agent              # 8. docs/agent_report.md
python -m src.predict            # 9. data/processed/predictions_batch.csv, batch versus real-time timing in docs/api_log.md
uvicorn app:app --host 127.0.0.1 --port 8000   # 10. start the API (leave running)
python -m src.api_log            # 11. in a second terminal: records requests into docs/api_log.md
```

## Repository layout

```
<repo>/
├── README.md
├── requirements.txt
├── app.py                        # Part F: FastAPI app
├── data/
│   ├── raw/                      # orders.csv, tickets.csv, policies.md (generator output, never edited)
│   └── processed/                # all derived files
├── notebooks/                    # optional exploration, not graded
├── src/
│   ├── generate_data.py          # the brief's generator, unchanged
│   ├── data.py                   # Part A: read, audit, explore, clean
│   ├── features.py               # Part A: feature engineering
│   ├── segments.py               # Part B: customer segments
│   ├── train.py                  # Part B: refund-risk models
│   ├── predict.py                # Parts B and F: load_model, predict_one, predict_batch
│   ├── text.py                   # Part C: text cleaning and ticket classifiers
│   ├── rag.py                    # Part D: chunking, embeddings, retrieval
│   ├── llm.py                    # Part D: prompt builder and mock LLM
│   ├── tools.py                  # Part E: agent tools
│   ├── memory.py                 # Part E: conversation memory
│   ├── agent.py                  # Part E: the care agent
│   ├── report.py                 # helper that writes report sections
│   └── api_log.py                # Part F: records real API calls into docs/api_log.md
├── models/                       # serialized models and models/model_registry.md
├── prompts/
│   └── system_prompt.md          # Part D
└── docs/
    ├── data_audit.md             # Part A
    ├── eda_findings.md           # Part A
    ├── modelling_report.md       # Part B
    ├── text_report.md            # Part C
    ├── rag_report.md             # Part D
    ├── agent_report.md           # Part E
    └── api_log.md                # Part F
```

## Versions used

| Component | Version |
|---|---|
| Python | 3.12.16 |
| NumPy | 2.5.5 |
| pandas | 3.1.1 |
| scikit-learn | 1.10.0 |
| XGBoost | 3.5.0 |
| PyTorch (CPU) | 2.16.0 |
| sentence-transformers | 6.3.0 |
| FastAPI / uvicorn | 0.168.4 / 0.58.0 |

Generator output counts on these versions are recorded in `docs/data_audit.md`.

## Results summary

All numbers are copied from the reports written by the code (test set = the 20% stratified hold-out of 800 orders, or the held-out tickets for Part C).

| Part | Model or method | Metric | Value | Source |
|---|---|---|---|---|
| B | Champion: XGBoost (RandomizedSearchCV), `models/model_v2.pkl` | 5-fold CV average precision (training part) | 0.4190 | `docs/modelling_report.md` section 5 |
| B | Champion | Test ROC AUC | 0.7800 | `docs/modelling_report.md` section 5 |
| B | Champion | Test precision / recall / F1 at threshold 0.5 | 0.8235 / 0.1667 / 0.2772 | `docs/modelling_report.md` section 5 |
| B | Champion | Test precision / recall / F1 at `RISK_THRESHOLD = 0.2` | 0.3429 / 0.4286 / 0.3810 | `docs/modelling_report.md` section 6 |
| B | Champion | Test cost at `RISK_THRESHOLD` (INR 15 x FP + INR 120 x FN) | INR 6,795 | `docs/modelling_report.md` section 6 |
| C | TF-IDF + logistic regression | Test macro-F1 | 0.9500 | `docs/text_report.md` section 4 |
| C | Sentence embeddings + PyTorch network (used for routing) | Test macro-F1 | 0.9778 | `docs/text_report.md` section 5 |
| D | Semantic retrieval, section chunks | hit@1 / hit@3 (12 questions) | 10/12 (83.3%) / 11/12 (91.7%) | `docs/rag_report.md` section 4 |
| D | Semantic retrieval, 200-character chunks | hit@1 / hit@3 (12 questions) | 8/12 (66.7%) / 11/12 (91.7%) | `docs/rag_report.md` section 4 |
| D | Keyword baseline, section chunks | hit@1 / hit@3 (12 questions) | 6/12 (50.0%) / 10/12 (83.3%) | `docs/rag_report.md` section 4 |

## Model card

Refund-risk model `v2` (`models/model_v2.pkl`, listed in `models/model_registry.md`), served by `POST /predict-risk` and the agent tool `predict_refund_risk`.

**Intended use.** Estimate, for one delivered order, the probability that the customer will ask for a refund, so the care team can (a) build a nightly list of orders at or above `RISK_THRESHOLD` for proactive checks and (b) see the risk of one order during a live chat. It is a prioritisation aid for care agents. It is not meant to approve or decline refunds, set compensation, price orders, judge customers, or be used on real customer data without retraining and re-evaluation.

**Data.** The data is **synthetic**, produced by `src/generate_data.py` with a fixed seed; it is not Swiggy data and describes no real person. 4,080 raw order rows, 4,000 unique orders after removing 80 exact duplicates, 1,048 customers, 422 refunds (10.55%). Split 80/20 stratified on `refund_requested` (3,200 training / 800 test orders, `random_state=42`). The 41 model columns are the Part A features plus the Part B segment; IDs, the raw date and the raw city name are not used.

**Metrics** (test set). ROC AUC 0.7800; 5-fold cross-validated average precision 0.4190. At `RISK_THRESHOLD = 0.2` (the cheapest threshold in the cost table): precision 0.3429, recall 0.4286, F1 0.3810, total cost INR 6,795 (see Results summary).

**Fairness findings (Part B).** Metro versus Tier-2 at `RISK_THRESHOLD`: the share of orders predicted risky is 0.1132 versus 0.2065 (gap 0.0933), recall 0.4426 versus 0.3913 (gap 0.0513) and precision 0.3699 versus 0.2812 (gap 0.0886); all three gaps are within the 0.10 limit used in the report. Tier-2 orders are flagged more often, which is partly expected because their actual refund rate is higher (14.8% versus 9.5% for Metro), and refund orders in Tier-2 are caught slightly less often. The share gap is close to the limit, and the test set has only 23 Tier-2 refund orders, so these results are indicative (`docs/modelling_report.md` section 8).

**Known limitations.**
- Synthetic data: the relationships the model learned are the generator's, so performance on real orders is unknown.
- Many refunds are missed: at `RISK_THRESHOLD` it catches 36 of the 84 refund orders in the test set (recall 0.4286), so an unflagged order is not a safe order; about two in three flagged orders would not have been refunded (precision 0.3429), which is the accepted INR 15 cost of a check.
- The decision threshold was chosen on the test set (the brief's stated exception), so the reported cost is optimistic. The same applies to the Part C routing choice.
- Delivery time and delay are among the inputs, so a score is only available after delivery. It cannot warn before the food arrives.
- Probabilities were not calibrated, so read them as a ranking, not as exact chances.
- It was trained on one snapshot of orders and will drift as delivery patterns, cities and policies change (see Monitoring and retraining).

**Human oversight rule.** The model and the agent only advise. A care agent reviews every flagged order before anything is done. A person, never the model or the agent, makes every decision that moves money or changes an account: approving or declining a refund, paying compensation above the policy P01 amount, and any restriction on a customer. A low score is never a reason to refuse a customer help.

## Monitoring and retraining

| Signal | How it is measured | Trigger that starts retraining |
|---|---|---|
| Refund rate | Weekly share of scored orders with a refund request, compared with the training rate (10.55%) | Moves more than 3 percentage points away from 10.55% for two weeks in a row |
| Delivery-delay distribution | Weekly distribution of `delay_min` compared with the training orders, by population stability index (PSI) over 10 bins | PSI above 0.2, or the share of orders delayed 30 minutes or more (the first P01 compensation band) changes by more than 5 percentage points |
| Ticket category mix | Weekly share of each of the six ticket categories routed by `classify_ticket`, compared with the training mix (150 tickets per category, 16.7% each), plus a weekly sample of 60 tickets labelled by care agents | Any category's share differs by more than 10 percentage points, or macro-F1 on the labelled sample falls below 0.85 |
| Realised model quality | Each month, once refund outcomes are known, recall and precision of `v2` at `RISK_THRESHOLD` on that month's orders, overall and for Metro and Tier-2 separately | Recall falls more than 0.05 below the test recall (0.4286), or the Metro versus Tier-2 recall gap exceeds the 0.10 limit used in Part B (test value 0.0513) |

A retrain re-runs steps 3 to 6 of How to reproduce on the new data snapshot, saves the result as a new version next to `v2`, and re-runs the threshold table and the fairness check. The new version replaces `v2` only if its cross-validated average precision is at least as good and its fairness gaps are no worse, and the change is recorded in `models/model_registry.md`.

## Versioning

- **Git** holds what people write and review line by line: the code (`src/`, `app.py`), `prompts/system_prompt.md`, `requirements.txt` with exact versions, this README, the reports in `docs/`, and `models/model_registry.md`.
- **A data-and-model version control system such as DVC** would hold the large or binary artefacts that change as a whole: `data/raw/`, `data/processed/` (including `policy_store.jsonl`), and the model files in `models/` (`.pkl`, `.pt`). DVC keeps the files in a cache or remote store, and Git tracks only a small pointer file with each file's content hash. Every commit then names the exact data and model versions that belong to its code.
- In this repository the brief requires every artefact to be present as text in the repository, and the files are small (under 4 MB in total), so data and models are committed to Git directly. With real daily order data, the split above would apply.
- **A model cannot be reproduced from code alone** because a trained model is the output of code, data and environment together. The same `src/train.py` run on a different data version gives a different train/test split, different segment centroids, different tuned hyperparameters and a different cheapest threshold, so it gives a different model. Real order data changes every day, and an earlier snapshot cannot be rebuilt from code. To reproduce `v2` you need the exact data version (its hash), the pinned library versions and `random_state=42`. Even here, the generator's output depends on NumPy's random-number implementation, which is why NumPy and pandas are pinned.

## Responsible AI checklist

| # | Item | Status | Evidence or reason |
|---|---|---|---|
| 1 | Data representativeness | **Not met** | All data is synthetic (`src/generate_data.py`): its distributions are chosen by the generator, not observed from real customers. Tier-2 cities are a minority (155 of 800 test orders), so the model's behaviour on real orders and real customer groups is unknown. |
| 2 | Missing data and outliers handled | **Met** | `docs/data_audit.md` sections 1 and 2: 80 duplicates removed, missing `restaurant_rating` and `customer_age` filled with the median, 410 high-value orders flagged by the 1.5 x IQR rule and kept; `docs/eda_findings.md` section (b). |
| 3 | Bias evaluated on all groups | **Not met** | Only city tier (Metro versus Tier-2) is evaluated (`docs/modelling_report.md` section 8); its gaps are within the 0.10 limit there. Membership level, payment mode, customer age and segment are not evaluated. |
| 4 | Stability under cross-validation | **Met** | `docs/modelling_report.md` section 4 (5-fold cross-validated ROC AUC mean and standard deviation for each model, standard deviation 0.0145 to 0.0360) and section 5 (cross-validated average precision of the tuned models). |
| 5 | Explainability | **Met** | `docs/modelling_report.md` section 7 (L1 versus L2 coefficients, impurity and permutation importance). Each agent answer comes with a Thought / Action / Observation trace (full traces in the `/ask` responses of `docs/api_log.md` section 2), the tools chosen follow the documented rule table (`docs/agent_report.md` section 1), and every policy answer cites its policy ID (`docs/rag_report.md` section 6). |
| 6 | Privacy | **Met** | Synthetic data with pseudonymous IDs and no real people; no keys or secrets in the repository; everything runs on localhost with `mock_llm`, so no text leaves the machine. Agent memory is held only in the server's memory per `session_id` and is not written to disk (`app.py`). |
| 7 | Human oversight for high-risk decisions | **Met** | Human oversight rule in the Model card above. No tool can issue a refund, pay compensation or change an account (`src/tools.py`: `check_delay_compensation` only reports the P01 amount), and `/predict-risk` returns a flag for a person to act on. |
| 8 | Continuous monitoring | **Not met** | Signals and triggers are designed (Monitoring and retraining above), but nothing runs them. This local project has no production traffic, no prediction log and no scheduled job. |
