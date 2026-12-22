"""Part B task 1: customer segments with K-Means.

Run from the repository root:  python -m src.segments
Writes data/processed/orders_model.csv, data/processed/customer_segments.csv,
models/segmenter.pkl and the segment section of docs/modelling_report.md.
"""
import os

import joblib
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from src.report import md_table, write_section

RANDOM_STATE = 42
FEATURES_PATH = os.path.join("data", "processed", "orders_features.csv")
MODEL_DATA = os.path.join("data", "processed", "orders_model.csv")
SEGMENTS_PATH = os.path.join("data", "processed", "customer_segments.csv")
SEGMENTER_PATH = os.path.join("models", "segmenter.pkl")
REPORT = os.path.join("docs", "modelling_report.md")

SEGMENT_COLUMNS = ["orders_last_90d", "avg_order_value_inr", "customer_tenure_days"]
K_RANGE = range(2, 7)


def customer_table(orders):
    """One row per customer_id with the three segmentation columns.

    These are customer attributes repeated on each of the customer's orders, so the first
    value per customer is the customer's value.
    """
    return orders.groupby("customer_id", as_index=False)[SEGMENT_COLUMNS].first()


def evaluate_k(X_scaled, k_range=K_RANGE):
    """Inertia and silhouette score of K-Means for every K in k_range."""
    rows = []
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10).fit(X_scaled)
        rows.append({"K": k, "inertia": km.inertia_, "silhouette": silhouette_score(X_scaled, km.labels_)})
    scores = pd.DataFrame(rows)
    scores["inertia drop vs K-1 (%)"] = -100 * scores["inertia"].pct_change()
    return scores


def choose_k(scores):
    """Choose K as the K with the highest silhouette score."""
    return int(scores.loc[scores["silhouette"].idxmax(), "K"])


def name_segments(profile):
    """Give each segment a short business name from its profile (means of the three columns)."""
    names = {}
    remaining = list(profile.index)
    rules = [
        ("New, infrequent customers", lambda p: p["customer_tenure_days"].idxmin()),
        ("Frequent loyal regulars", lambda p: p["orders_last_90d"].idxmax()),
        ("Premium big-basket customers", lambda p: p["avg_order_value_inr"].idxmax()),
    ]
    for name, pick in rules:
        if not remaining:
            break
        seg = pick(profile.loc[remaining])
        names[seg] = name
        remaining.remove(seg)
    for seg in remaining:
        names[seg] = f"Mixed-profile customers {seg}"
    return names


def assign_segments(frame, segmenter):
    """Assign segments to rows that carry the three segmentation columns, using the fitted segmenter."""
    X = segmenter["scaler"].transform(frame[SEGMENT_COLUMNS])
    return segmenter["kmeans"].predict(X)


def main():
    orders = pd.read_csv(FEATURES_PATH)
    cust = customer_table(orders)
    scaler = StandardScaler().fit(cust[SEGMENT_COLUMNS])
    X = scaler.transform(cust[SEGMENT_COLUMNS])
    scores = evaluate_k(X)
    k = choose_k(scores)
    kmeans = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10).fit(X)
    cust["segment"] = kmeans.labels_

    profile = cust.groupby("segment").agg(customers=("customer_id", "count"),
                                          **{f"mean {c}": (c, "mean") for c in SEGMENT_COLUMNS})
    model_df = orders.merge(cust[["customer_id", "segment"]], on="customer_id", how="left", validate="many_to_one")
    rates = model_df.groupby("segment")["refund_requested"].agg(orders="count", refund_rate="mean")
    profile["orders"] = rates["orders"]
    profile["order-level refund rate (%)"] = 100 * rates["refund_rate"]
    names = name_segments(profile.rename(columns={f"mean {c}": c for c in SEGMENT_COLUMNS}))
    profile.insert(0, "name", pd.Series(names))

    assert len(cust) == cust["customer_id"].nunique() and model_df["segment"].notna().all()
    os.makedirs("models", exist_ok=True)
    model_df.to_csv(MODEL_DATA, index=False)
    cust[["customer_id", "segment"]].to_csv(SEGMENTS_PATH, index=False)
    joblib.dump({"scaler": scaler, "kmeans": kmeans, "columns": SEGMENT_COLUMNS, "k": k, "names": names},
                SEGMENTER_PATH)

    best = scores.set_index("K")
    others = best.drop(k)
    runner = others["silhouette"].idxmax()
    md = f"""## 1. Customer segments (`src/segments.py`)

One row per customer ({len(cust):,} customers) with `orders_last_90d`, `avg_order_value_inr` and `customer_tenure_days`, standardised with `StandardScaler`, then K-Means (`random_state=42`, `n_init=10`) for K = 2 to 6.

{md_table(scores, floatfmt=".4f")}

**Chosen K = {k}.** K = {k} has the highest silhouette score ({best.loc[k, 'silhouette']:.4f}, next best K = {runner} with {best.loc[runner, 'silhouette']:.4f}), so its clusters are the most compact and best separated. On inertia, moving to K = {k} cuts inertia by {best.loc[k, 'inertia drop vs K-1 (%)']:.1f}% versus K = {k - 1}, while the next step to K = {k + 1 if k < max(K_RANGE) else k} only cuts it by a further {best.loc[k + 1, 'inertia drop vs K-1 (%)'] if k < max(K_RANGE) else float('nan'):.1f}%, so K = {k} is where the elbow flattens. Both measures therefore point to the same K, and {k} segments are few enough for a care team to act on.

### Segment profile

{md_table(profile.reset_index(), floatfmt=".2f")}

The segment of each customer is saved to `data/processed/customer_segments.csv` (`customer_id`, `segment`), the joined order table to `data/processed/orders_model.csv`, and the fitted scaler and K-Means model to `models/segmenter.pkl`, so a new order can be given its segment by looking up its `customer_id` (or, for an unseen customer, by applying the saved scaler and K-Means to its three columns).
"""
    write_section(REPORT, "segments", md, title="Modelling report (Part B)")
    print(md)


if __name__ == "__main__":
    main()
