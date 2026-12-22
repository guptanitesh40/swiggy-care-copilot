"""Part A: feature engineering on the cleaned orders.

Run from the repository root:  python -m src.features
Writes data/processed/orders_features.csv and the feature notes in docs/data_audit.md.
"""
import os

import pandas as pd

from src.report import md_table, write_section

CLEAN_ORDERS = os.path.join("data", "processed", "orders_clean.csv")
FEATURES_PATH = os.path.join("data", "processed", "orders_features.csv")
AUDIT_REPORT = os.path.join("docs", "data_audit.md")

# Manually chosen bins for delivery_distance_km. The generator clips distance to 0.4-14 km,
# so these edges (first bin closed on the left) cover every possible value.
DISTANCE_EDGES = [0, 2, 4, 7, 10, 14]
DISTANCE_LABELS = ["0-2 km", "2-4 km", "4-7 km", "7-10 km", "10-14 km"]

# Explicit ordinal mapping that keeps the business order Basic < Silver < Gold.
MEMBERSHIP_ORDER = {"Basic": 0, "Silver": 1, "Gold": 2}

NOMINAL_COLUMNS = ["city_tier", "cuisine_category", "payment_mode", "weather"]


def build_features(df):
    """Return a new DataFrame with the engineered features added to the cleaned orders.

    Adds: order_month, order_dayofweek, is_weekend (from order_date); delay_min,
    delay_ratio, value_per_item; distance_band (manual bins); membership_level_code
    (Basic=0 < Silver=1 < Gold=2); one-hot columns for city_tier, cuisine_category,
    payment_mode and weather. The original columns, including customer_id, order_id and
    refund_requested, are kept. Nothing is scaled here: scaling happens inside the
    modelling pipelines in Part B, fitted on training data only.
    """
    out = df.copy()
    date = pd.to_datetime(out["order_date"])
    out["order_month"] = date.dt.month
    out["order_dayofweek"] = date.dt.day_of_week
    out["is_weekend"] = (out["order_dayofweek"] >= 5).astype(int)
    out["delay_min"] = out["actual_delivery_min"] - out["promised_eta_min"]
    out["delay_ratio"] = out["delay_min"] / out["promised_eta_min"]
    out["value_per_item"] = out["order_value_inr"] / out["items_count"]
    out["distance_band"] = pd.cut(out["delivery_distance_km"], bins=DISTANCE_EDGES,
                                  labels=DISTANCE_LABELS, include_lowest=True).astype(str)
    out["membership_level_code"] = out["membership_level"].map(MEMBERSHIP_ORDER).astype(int)
    dummies = pd.get_dummies(out[NOMINAL_COLUMNS], prefix=NOMINAL_COLUMNS, dtype=int)
    return pd.concat([out, dummies], axis=1)


def write_feature_notes(feat):
    bands = feat["distance_band"].value_counts().reindex(DISTANCE_LABELS).rename_axis("distance_band").reset_index(name="orders")
    onehot = [c for c in feat.columns if c.startswith(tuple(f"{n}_" for n in NOMINAL_COLUMNS))]
    md = f"""## 3. Feature engineering choices (`build_features`)

- **Date-time features** from `order_date`: `order_month`, `order_dayofweek` (Monday = 0) and `is_weekend` (Saturday or Sunday).
- **Derived features**: `delay_min` = `actual_delivery_min - promised_eta_min`, `delay_ratio` = `delay_min / promised_eta_min`, `value_per_item` = `order_value_inr / items_count`.
- **`distance_band` edges**: {DISTANCE_EDGES} km with labels {DISTANCE_LABELS}; the first bin includes 0, every bin includes its right edge. The generator clips `delivery_distance_km` to 0.4-14 km, so every row lands in a band ({int(feat['distance_band'].isin(DISTANCE_LABELS).sum()):,} of {len(feat):,} rows; missing bands: {int((~feat['distance_band'].isin(DISTANCE_LABELS)).sum())}).

{md_table(bands)}

- **`membership_level_code`**: explicit mapping `{MEMBERSHIP_ORDER}`. An alphabetical integer encoding would give Basic = 0, Gold = 1, Silver = 2, which tells a model that Silver is "more" than Gold and puts Gold between the other two. Membership is an ordered scale of loyalty, so the codes must rise with the level for a linear model or a tree split such as "code >= 1" to mean "Silver or better".
- **One-hot columns** for the nominal columns {', '.join(f'`{c}`' for c in NOMINAL_COLUMNS)} ({len(onehot)} columns): {', '.join(f'`{c}`' for c in onehot)}. These categories have no order, so each gets its own 0/1 column.
- `customer_id`, `order_id` and `refund_requested` are kept for later joins and as the target.
- **No scaling in this function.** A scaler learns a mean and standard deviation; if it were fitted here on all 4,000 orders, the test orders would influence the numbers used to transform the training data, leaking information from the test set into training. Part B therefore fits `StandardScaler` inside the modelling pipeline on the training part only (and inside each cross-validation fold). **Known simplification:** the cleaning statistics in Part A (medians, IQR fences) and the customer segmentation in Part B are computed on all rows by design, so those few statistics do see the test orders; this is stated rather than hidden.
"""
    write_section(AUDIT_REPORT, "features", md)


def main():
    clean = pd.read_csv(CLEAN_ORDERS, parse_dates=["order_date"])
    feat = build_features(clean)
    assert feat["distance_band"].isin(DISTANCE_LABELS).all()
    assert feat.groupby("membership_level")["membership_level_code"].first().to_dict() == MEMBERSHIP_ORDER
    feat.to_csv(FEATURES_PATH, index=False)
    write_feature_notes(feat)
    print(f"features {feat.shape} -> {FEATURES_PATH}")


if __name__ == "__main__":
    main()
