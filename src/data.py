"""Part A: read, audit, explore and clean the raw order data.

Run from the repository root:  python -m src.data
Writes docs/data_audit.md, docs/eda_findings.md and data/processed/orders_clean.csv.
"""
import os
import platform

import numpy as np
import pandas as pd

from src.report import md_table, write_section

RAW_ORDERS = os.path.join("data", "raw", "orders.csv")
RAW_TICKETS = os.path.join("data", "raw", "tickets.csv")
CLEAN_ORDERS = os.path.join("data", "processed", "orders_clean.csv")
AUDIT_REPORT = os.path.join("docs", "data_audit.md")
EDA_REPORT = os.path.join("docs", "eda_findings.md")

DATE_FORMAT = "%d-%m-%Y"
EDA_COLUMNS = ["order_value_inr", "delivery_distance_km", "actual_delivery_min", "restaurant_rating"]
GROUP_COLUMNS = ["city_tier", "payment_mode", "weather"]


def read_orders(path=RAW_ORDERS):
    """Read the orders CSV into a DataFrame (no changes to the data)."""
    return pd.read_csv(path)


def read_tickets(path=RAW_TICKETS):
    """Read the tickets CSV into a DataFrame (no changes to the data)."""
    return pd.read_csv(path)


def audit_orders(df):
    """Return the audit of an orders DataFrame.

    Keys: shape, dtypes (Series), missing (Series of missing counts per column),
    n_duplicates (number of fully duplicated rows) and describe (describe() of numeric columns).
    """
    return {
        "shape": df.shape,
        "dtypes": df.dtypes.astype(str),
        "missing": df.isna().sum(),
        "n_duplicates": int(df.duplicated().sum()),
        "describe": df.describe(),
    }


def iqr_fences(s):
    """Return (Q1, Q3, IQR, lower fence, upper fence) of a numeric Series by the 1.5 x IQR rule."""
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    iqr = q3 - q1
    return q1, q3, iqr, q1 - 1.5 * iqr, q3 + 1.5 * iqr


def clean_orders(df):
    """Clean the raw orders and return a new DataFrame.

    Steps, in order: remove exact duplicate rows (keeping the first occurrence); convert
    order_date from DD-MM-YYYY text to datetime with an explicit format; fill missing
    restaurant_rating and customer_age with each column's median; add the boolean column
    is_high_value_order marking order_value_inr outliers by the 1.5 x IQR rule (flagged,
    not deleted). The result has one row per order_id and no missing values.
    """
    out = df.drop_duplicates(keep="first").copy()
    out["order_date"] = pd.to_datetime(out["order_date"], format=DATE_FORMAT)
    for col in ["restaurant_rating", "customer_age"]:
        out[col] = out[col].fillna(out[col].median())
    _, _, _, lower, upper = iqr_fences(out["order_value_inr"])
    out["is_high_value_order"] = (out["order_value_inr"] < lower) | (out["order_value_inr"] > upper)
    return out.reset_index(drop=True)


def five_number_summary(df, columns=EDA_COLUMNS):
    """Minimum, Q1, median, Q3, maximum and skewness of each column (missing cells skipped)."""
    rows = []
    for col in columns:
        s = df[col].dropna()
        rows.append({"column": col, "min": s.min(), "Q1": s.quantile(0.25), "median": s.median(),
                     "Q3": s.quantile(0.75), "max": s.max(), "mean": s.mean(), "skewness": s.skew()})
    return pd.DataFrame(rows)


def iqr_outlier_table(df, columns=EDA_COLUMNS):
    """Fences and outlier counts of each column under the 1.5 x IQR rule."""
    rows = []
    for col in columns:
        s = df[col].dropna()
        q1, q3, iqr, lower, upper = iqr_fences(s)
        n_low, n_high = int((s < lower).sum()), int((s > upper).sum())
        rows.append({"column": col, "Q1": q1, "Q3": q3, "IQR": iqr, "lower fence": lower,
                     "upper fence": upper, "below lower": n_low, "above upper": n_high,
                     "total outliers": n_low + n_high, "percent of rows": 100 * (n_low + n_high) / len(s)})
    return pd.DataFrame(rows)


def refund_correlations(df):
    """Pearson correlation of every numeric column with refund_requested, sorted by absolute value."""
    num = df.select_dtypes("number")
    corr = num.corr()["refund_requested"].drop("refund_requested")
    order = corr.abs().sort_values(ascending=False).index
    return pd.DataFrame({"column": order, "correlation": corr[order].values,
                         "absolute": corr[order].abs().values})


def refund_rate_by(df, column):
    """Refund rate (percent of orders with refund_requested = 1) per group, by group-by aggregation."""
    g = df.groupby(column)["refund_requested"].agg(orders="count", refunds="sum", rate="mean")
    g["refund rate (%)"] = 100 * g.pop("rate")
    return g.reset_index()


def _versions_line():
    return (f"Python {platform.python_version()}, NumPy {np.__version__}, pandas {pd.__version__}")


def write_audit_report(raw, clean):
    audit = audit_orders(raw)
    dedup = raw.drop_duplicates()
    n_rows, n_cols = audit["shape"]
    brief = pd.DataFrame([
        {"check": "rows x columns (raw)", "brief": "4,080 x 21", "this run": f"{n_rows:,} x {n_cols}"},
        {"check": "exact duplicate rows", "brief": "80", "this run": f"{audit['n_duplicates']}"},
        {"check": "unique orders", "brief": "4,000", "this run": f"{raw['order_id'].nunique():,}"},
        {"check": "distinct customers", "brief": "1,048", "this run": f"{raw['customer_id'].nunique():,}"},
        {"check": "missing restaurant_rating (raw / de-duplicated)", "brief": "169 / 165",
         "this run": f"{raw['restaurant_rating'].isna().sum()} / {dedup['restaurant_rating'].isna().sum()}"},
        {"check": "missing customer_age (raw / de-duplicated)", "brief": "195 / 189",
         "this run": f"{raw['customer_age'].isna().sum()} / {dedup['customer_age'].isna().sum()}"},
        {"check": "refund_requested = 1 among unique orders", "brief": "427 (10.675%)",
         "this run": f"{int(dedup['refund_requested'].sum())} ({100 * dedup['refund_requested'].mean():.3f}%)"},
    ])
    dtypes = pd.DataFrame({"column": audit["dtypes"].index, "dtype": audit["dtypes"].values,
                           "missing": audit["missing"].values})
    describe = audit["describe"].T.reset_index().rename(columns={"index": "column"})
    md = f"""## 1. Raw orders audit (`audit_orders` on `data/raw/orders.csv`)

Library versions of this run: {_versions_line()}.

### Counts compared with the brief

{md_table(brief)}

### Shape and duplicates

- Shape: **{n_rows:,} rows x {n_cols} columns**.
- Fully duplicated rows: **{audit['n_duplicates']}**.

### Data type and missing values per column

{md_table(dtypes)}

### `describe()` of the numeric columns

{md_table(describe, floatfmt=".2f")}
"""
    write_section(AUDIT_REPORT, "audit", md, title="Data audit (Part A)")

    # cleaning choices, with the statistics actually used
    rating_med = dedup["restaurant_rating"].median()
    age_med = dedup["customer_age"].median()
    q1, q3, iqr, lower, upper = iqr_fences(clean["order_value_inr"])
    n_flag = int(clean["is_high_value_order"].sum())
    n_low = int((clean["order_value_inr"] < lower).sum())
    injected = int((clean["order_value_inr"] >= 4500).sum())
    md = f"""## 2. Cleaning choices (`clean_orders`)

1. **Exact duplicates removed, first occurrence kept.** {audit['n_duplicates']} rows are byte-for-byte copies of other rows (same `order_id` and every other field), so they are the same order counted twice. Keeping them would double-count those orders in every statistic and could place the same order in both the training and the test set. After removal there are **{len(clean):,} rows**, one per `order_id`.
2. **`order_date` parsed with the explicit format `{DATE_FORMAT}`.** The raw column is text in DD-MM-YYYY form. An explicit format avoids day/month guessing (for example 03-04-2026 is 3 April, not 4 March) and fails loudly on any malformed date instead of silently producing a wrong date.
3. **Missing `restaurant_rating` filled with the median ({rating_med:.2f}).** Ratings are bounded (2.5 to 5.0) and slightly skewed, so the median is a typical value that is not pulled by the few very low ratings; it is also a value a real rating can take. {dedup['restaurant_rating'].isna().sum()} cells were filled after de-duplication.
4. **Missing `customer_age` filled with the median ({age_med:.1f}).** Age is roughly uniform between 18 and 65, so mean and median are close; the median is used for consistency and robustness, and it is a whole-number age. {dedup['customer_age'].isna().sum()} cells were filled. A missing age carries no information about refunds in this synthetic data, so a single central value is enough.
5. **High-value orders flagged, not deleted (`is_high_value_order`).** Using the 1.5 x IQR rule on `order_value_inr` (Q1 = {q1:.2f}, Q3 = {q3:.2f}, IQR = {iqr:.2f}, lower fence = {lower:.2f}, upper fence = {upper:.2f}), **{n_flag} orders ({100 * n_flag / len(clean):.2f}%)** are flagged; {n_low} fall below the lower fence. Only {injected} of them are the injected extreme values (4,500 INR and above). The rest are genuine large orders from high-spending customers. Deleting them would be wrong here: they are real orders that also request refunds, deleting about a tenth of the data would bias the model against big-basket customers, and the downstream tools must still answer questions about any order. A tree model can use the flag directly, and the linear model sees the flag instead of being dragged by the raw extreme values.

After cleaning: **{len(clean):,} rows, {int(clean.isna().sum().sum())} missing values, {clean['order_id'].nunique():,} unique `order_id`** (saved to `data/processed/orders_clean.csv`).
"""
    write_section(AUDIT_REPORT, "cleaning", md)


def write_eda_report(df):
    summary = five_number_summary(df)
    most = summary.loc[summary["skewness"].abs().idxmax()]
    direction = "right" if most["skewness"] > 0 else "left"
    outliers = iqr_outlier_table(df)
    corr = refund_correlations(df)
    groups = "\n\n".join(f"#### By `{c}`\n\n{md_table(refund_rate_by(df, c), floatfmt='.2f')}" for c in GROUP_COLUMNS)
    md = f"""# EDA findings (Part A)

Computed by `src/data.py` on `data/raw/orders.csv` after removing the {int(df.attrs.get('n_dups', 0))} exact duplicate rows ({len(df):,} orders). Missing cells (in `restaurant_rating`) are skipped, not filled, so these numbers describe the data as received.

## (a) Five-number summary

{md_table(summary, floatfmt=".2f")}

**Most skewed: `{most['column']}`** (skewness {most['skewness']:.2f}, {direction}-skewed): its maximum ({most['max']:.2f}) lies far beyond Q3 ({most['Q3']:.2f}) while the bulk of values sit near the median ({most['median']:.2f}), so a long {direction} tail pulls the mean ({most['mean']:.2f}) away from the median.

## (b) Outliers by the 1.5 x IQR rule

Lower fence = Q1 - 1.5 x IQR, upper fence = Q3 + 1.5 x IQR.

{md_table(outliers, floatfmt=".2f")}

## (c) Correlation of each numeric column with `refund_requested`

Pearson correlation, sorted by absolute value.

{md_table(corr, floatfmt=".4f")}

The strongest linear relationship is with **`{corr.iloc[0]['column']}`** (r = {corr.iloc[0]['correlation']:.4f}); columns near zero have almost no linear relationship with refunds.

## (d) Refund rate by group

Refund rate = percent of orders with `refund_requested = 1`, from `groupby(...)['refund_requested'].mean()`. Overall refund rate: **{100 * df['refund_requested'].mean():.3f}%**.

{groups}
"""
    os.makedirs("docs", exist_ok=True)
    with open(EDA_REPORT, "w", encoding="utf-8") as f:
        f.write(md)


def main():
    raw = read_orders()
    dedup = raw.drop_duplicates().reset_index(drop=True)
    dedup.attrs["n_dups"] = int(raw.duplicated().sum())
    clean = clean_orders(raw)
    assert len(clean) == 4000 and clean.isna().sum().sum() == 0 and clean["order_id"].is_unique
    os.makedirs(os.path.dirname(CLEAN_ORDERS), exist_ok=True)
    clean.to_csv(CLEAN_ORDERS, index=False)
    write_audit_report(raw, clean)
    write_eda_report(dedup)
    print(f"raw {raw.shape}, duplicates {int(raw.duplicated().sum())}, clean {clean.shape}, "
          f"missing after cleaning {int(clean.isna().sum().sum())}, high-value flagged {int(clean['is_high_value_order'].sum())}")


if __name__ == "__main__":
    main()
