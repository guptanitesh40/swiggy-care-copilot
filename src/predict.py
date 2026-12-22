"""Parts B and F: load a saved refund-risk model and predict, one order at a time or in batch.

Run from the repository root:  python -m src.predict
(times 100 predict_one calls against one predict_batch call and writes the timing section
of docs/api_log.md).
"""
import os
import time

import joblib
import numpy as np
import pandas as pd

from src.features import build_features
from src.segments import SEGMENT_COLUMNS, SEGMENTER_PATH, SEGMENTS_PATH
from src.train import MODEL_FILES, model_matrix

# Cheapest threshold in the cost table of docs/modelling_report.md, section 6.
RISK_THRESHOLD = 0.2

CLEAN_ORDERS = os.path.join("data", "processed", "orders_clean.csv")
BATCH_OUTPUT = os.path.join("data", "processed", "predictions_batch.csv")

_models = {}
_segments = {}


def load_model(version="v2"):
    """Load a saved model bundle ("v1" or "v2") with joblib; cached after the first call.

    The bundle is a dict with the fitted `model`, its `feature_columns` and registry metadata.
    """
    if version not in MODEL_FILES:
        raise ValueError(f"unknown model version {version!r}; expected one of {sorted(MODEL_FILES)}")
    if version not in _models:
        _models[version] = joblib.load(MODEL_FILES[version])
    return _models[version]


def _segment_assets():
    if not _segments:
        seg = pd.read_csv(SEGMENTS_PATH)
        _segments["lookup"] = dict(zip(seg["customer_id"], seg["segment"]))
        _segments["segmenter"] = joblib.load(SEGMENTER_PATH)
    return _segments


def _model_input(orders, bundle):
    """Cleaned orders -> features (Part A) -> segment lookup -> model matrix aligned to the bundle."""
    feat = build_features(orders)
    assets = _segment_assets()
    segment = feat["customer_id"].map(assets["lookup"])
    unknown = segment.isna()
    if unknown.any():  # a customer not seen in training: apply the saved scaler and K-Means
        X = assets["segmenter"]["scaler"].transform(feat.loc[unknown, SEGMENT_COLUMNS])
        segment[unknown] = assets["segmenter"]["kmeans"].predict(X)
    feat["segment"] = segment.astype(int)
    return model_matrix(feat, columns=bundle["feature_columns"])


def predict_one(order_dict, version="v2"):
    """Return the refund-risk probability of one cleaned order.

    `order_dict` holds the columns of a cleaned order (everything except refund_requested,
    including customer_id). Features are built with the Part A functions and the segment is
    looked up from data/processed/customer_segments.csv.
    """
    bundle = load_model(version)
    X = _model_input(pd.DataFrame([order_dict]), bundle)
    return float(bundle["model"].predict_proba(X)[0, 1])


def predict_batch(input_csv, output_csv, version="v2"):
    """Score every order in a cleaned-orders CSV, write the probabilities and flags to
    `output_csv`, and return them as a DataFrame (order_id, customer_id, probability, flag)."""
    bundle = load_model(version)
    orders = pd.read_csv(input_csv)
    proba = bundle["model"].predict_proba(_model_input(orders, bundle))[:, 1]
    result = pd.DataFrame({"order_id": orders["order_id"], "customer_id": orders["customer_id"],
                           "refund_risk_probability": proba, "flag": proba >= RISK_THRESHOLD})
    os.makedirs(os.path.dirname(output_csv) or ".", exist_ok=True)
    result.to_csv(output_csv, index=False)
    return result


def main():
    """Part F task 3: time 100 predict_one calls against one predict_batch call over all orders,
    check that both modes agree, and write the timing section of docs/api_log.md."""
    from src.report import md_table, write_section

    clean = pd.read_csv(CLEAN_ORDERS)
    records = clean.drop(columns=["refund_requested"]).to_dict("records")
    load_model("v2")
    _segment_assets()
    predict_one(records[0])  # warm-up so both modes are timed with the model already loaded

    start = time.perf_counter()
    for r in records[:100]:
        predict_one(r)
    one_total = time.perf_counter() - start

    start = time.perf_counter()
    batch = predict_batch(CLEAN_ORDERS, BATCH_OUTPUT)
    batch_total = time.perf_counter() - start

    # agreement on 20 orders: in memory (before any CSV is read back) and after re-reading the CSV
    sample = clean.sample(20, random_state=42)
    one = np.array([predict_one(r) for r in sample.drop(columns=["refund_requested"]).to_dict("records")])
    in_memory = batch.set_index("order_id").loc[sample["order_id"], "refund_risk_probability"].to_numpy()
    reread = pd.read_csv(BATCH_OUTPUT).set_index("order_id").loc[sample["order_id"], "refund_risk_probability"].to_numpy()
    diff_mem, diff_csv = float(np.abs(one - in_memory).max()), float(np.abs(one - reread).max())
    assert diff_mem <= 1e-9 and diff_csv <= 1e-6

    table = pd.DataFrame([
        {"mode": "real-time: predict_one", "orders scored": 100, "total time (ms)": one_total * 1000,
         "time per order (ms)": one_total * 1000 / 100},
        {"mode": "batch: predict_batch", "orders scored": len(batch), "total time (ms)": batch_total * 1000,
         "time per order (ms)": batch_total * 1000 / len(batch)},
    ])
    md = f"""## 1. Batch versus real-time prediction

`src/predict.py` (model `v2`, `RISK_THRESHOLD = {RISK_THRESHOLD}`), timed with `time.perf_counter()` after one warm-up call. `predict_one` was called on the first 100 cleaned orders one at a time; `predict_batch("{CLEAN_ORDERS}", "{BATCH_OUTPUT}")` scored all {len(batch):,} orders in one call (including reading the input CSV and writing the output CSV).

{md_table(table, floatfmt='.3f')}

Average time of one `predict_one` call: **{one_total * 1000 / 100:.3f} ms**. Batch scoring is **{(one_total / 100) / (batch_total / len(batch)):.0f}x faster per order**, because features, segment look-ups and the model run once over a whole table instead of once per order.

Agreement check on 20 random orders (`random_state=42`): largest difference between `predict_one` and the in-memory `predict_batch` probabilities = **{diff_mem:.2e}** (required <= 1e-9); after re-reading the written CSV = **{diff_csv:.2e}** (required <= 1e-6).

**Which mode for which care use case:**
- **Batch** for the nightly proactive list: score all of the day's orders at once, flag those at or above `RISK_THRESHOLD`, and hand the list to care agents for proactive checks before customers complain; per-order cost is lowest and nobody is waiting on the answer.
- **Real-time** (`predict_one` behind `POST /predict-risk`, and the agent's `predict_refund_risk` tool) for a live chat or an incoming ticket about one order, where the answer is needed within the conversation and only that one order matters.
- The same features, model and threshold are used in both modes, so a customer gets the same risk score whichever path scores their order.
"""
    write_section(os.path.join("docs", "api_log.md"), "timing", md, title="API log (Part F)")
    print(md)


if __name__ == "__main__":
    main()
