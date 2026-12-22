"""Part E: the four tools the care agent can call.

Each tool is a plain function that returns a dictionary. Bad input never raises: a malformed
or unknown order ID returns {"error": "..."} instead.
"""
import os
import re

import pandas as pd

CLEAN_ORDERS = os.path.join("data", "processed", "orders_clean.csv")
ORDER_ID_RE = re.compile(r"^ORD\d{6}$")
COMPENSATION_POLICY = "P01"
_cache = {}


def _orders():
    if "orders" not in _cache:
        _cache["orders"] = pd.read_csv(CLEAN_ORDERS).set_index("order_id", drop=False)
    return _cache["orders"]


def _validate(order_id):
    """Return (clean ID, None) if well-formed, else (None, error dict)."""
    if not isinstance(order_id, str) or not ORDER_ID_RE.match(order_id.strip()):
        return None, {"error": f"malformed order ID {order_id!r}: an order ID is ORD followed by exactly six digits"}
    return order_id.strip(), None


def get_order_details(order_id):
    """Look up an order in data/processed/orders_clean.csv.

    Returns {"order_id", "city", "payment_mode", "promised_eta_min", "actual_delivery_min",
    "delay_min", "order_value_inr", "membership_level"}, or {"error": ...} when the ID is
    malformed (it must be ORD followed by exactly six digits) or the order is not found.
    """
    oid, err = _validate(order_id)
    if err:
        return err
    orders = _orders()
    if oid not in orders.index:
        return {"error": f"order {oid} not found"}
    r = orders.loc[oid]
    return {"order_id": oid, "city": str(r["city"]), "payment_mode": str(r["payment_mode"]),
            "promised_eta_min": int(r["promised_eta_min"]), "actual_delivery_min": int(r["actual_delivery_min"]),
            "delay_min": int(r["actual_delivery_min"] - r["promised_eta_min"]),
            "order_value_inr": int(r["order_value_inr"]), "membership_level": str(r["membership_level"])}


def check_delay_compensation(order_id):
    """Apply policy P01 exactly: a delay of 60 minutes or more earns INR 100, a delay of 30
    minutes or more earns INR 50, otherwise INR 0.

    Returns {"order_id", "delay_min", "compensation_inr", "policy_id"} or {"error": ...}.
    """
    details = get_order_details(order_id)
    if "error" in details:
        return {"error": details["error"]}
    delay = details["delay_min"]
    amount = 100 if delay >= 60 else 50 if delay >= 30 else 0
    return {"order_id": details["order_id"], "delay_min": delay, "compensation_inr": amount,
            "policy_id": COMPENSATION_POLICY}


def predict_refund_risk(order_id):
    """Build the order's features with the Part A functions, score it with models/model_v2.pkl,
    and return {"order_id", "refund_risk_probability", "risk_threshold", "at_or_above_threshold"},
    or {"error": ...}."""
    from src.predict import RISK_THRESHOLD, predict_one

    oid, err = _validate(order_id)
    if err:
        return err
    orders = _orders()
    if oid not in orders.index:
        return {"error": f"order {oid} not found"}
    order = orders.loc[oid].drop(labels=["refund_requested"]).to_dict()
    p = predict_one(order, version="v2")
    return {"order_id": oid, "refund_risk_probability": p, "risk_threshold": RISK_THRESHOLD,
            "at_or_above_threshold": bool(p >= RISK_THRESHOLD)}


def search_policy(query):
    """Call the Part D retrieval and return the top 3 policy chunks:
    {"query", "results": [{"policy_id", "chunk_id", "text", "score"}, ...]} or {"error": ...}."""
    from src.rag import retrieve

    if not isinstance(query, str) or not query.strip():
        return {"error": "empty query"}
    hits = retrieve(query.strip(), k=3)
    return {"query": query.strip(),
            "results": [{"policy_id": h["policy_id"], "chunk_id": h["chunk_id"], "text": h["text"],
                         "score": h["score"]} for h in hits]}
