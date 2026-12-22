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
python -m src.predict            # 9. batch versus real-time timing in docs/api_log.md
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
