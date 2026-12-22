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
RISK_THRESHOLD = 0.3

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
