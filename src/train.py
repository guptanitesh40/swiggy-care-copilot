"""Part B tasks 2-9: split, baselines, ensembles, tuning, decision threshold,
regularization, fairness and versioning of the refund-risk model.

Run from the repository root:  python -m src.train
Writes models/model_v1.pkl, models/model_v2.pkl, models/model_registry.md and
sections 2-9 of docs/modelling_report.md (each section is also printed).
"""
import datetime
import os
from itertools import product

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import (GridSearchCV, RandomizedSearchCV, StratifiedKFold,
                                     cross_val_score, train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.features import NOMINAL_COLUMNS
from src.report import md_table, write_section

RANDOM_STATE = 42
MODEL_DATA = os.path.join("data", "processed", "orders_model.csv")
REPORT = os.path.join("docs", "modelling_report.md")
REGISTRY = os.path.join("models", "model_registry.md")
MODEL_FILES = {"v1": os.path.join("models", "model_v1.pkl"), "v2": os.path.join("models", "model_v2.pkl")}
TARGET = "refund_requested"

NUMERIC_FEATURES = [
    "order_hour", "items_count", "order_value_inr", "delivery_distance_km", "promised_eta_min",
    "actual_delivery_min", "restaurant_rating", "customer_age", "customer_tenure_days",
    "orders_last_90d", "avg_order_value_inr", "is_high_value_order", "order_month",
    "order_dayofweek", "is_weekend", "delay_min", "delay_ratio", "value_per_item",
    "membership_level_code",
]
THRESHOLDS = [0.2, 0.3, 0.4, 0.5]
FP_COST_INR, FN_COST_INR = 15, 120
TUNING_SCORING = "average_precision"
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

RF_GRID = {"max_depth": [4, 8, None], "min_samples_leaf": [1, 5, 20], "max_features": ["sqrt", 0.5, 1.0]}
XGB_SPACE = {
    "n_estimators": [100, 200, 300, 400, 600],
    "max_depth": [2, 3, 4, 5, 6],
    "learning_rate": [0.01, 0.03, 0.05, 0.1, 0.2],
    "subsample": [0.6, 0.8, 1.0],
    "colsample_bytree": [0.6, 0.8, 1.0],
    "min_child_weight": [1, 3, 5, 10],
}
XGB_N_ITER = 30
REG_ALPHA = 10.0  # regularization strength for the L1/L2 comparison (alpha = 1/C, so C = 0.1)


# ----------------------------------------------------------------------------- features
def model_matrix(df, columns=None):
    """Numeric model matrix: numeric features, the Part A one-hot columns, and one-hot
    `distance_band` and `segment`. With `columns`, the result is aligned to those columns
    (missing one-hot columns are filled with 0), which is how a single new order is encoded."""
    onehot = [c for c in df.columns if c.startswith(tuple(f"{n}_" for n in NOMINAL_COLUMNS))]
    X = pd.concat([
        df[NUMERIC_FEATURES].astype(float),
        df[onehot].astype(float),
        pd.get_dummies(df["distance_band"], prefix="distance_band", dtype=float),
        pd.get_dummies(df["segment"].astype(int).astype(str), prefix="segment", dtype=float),
    ], axis=1)
    if columns is not None:
        X = X.reindex(columns=columns, fill_value=0.0)
    return X


# ----------------------------------------------------------------------------- models
def make_logistic():
    """Logistic regression on standardised features; the scaler is fitted only on the data passed to fit."""
    return Pipeline([("scaler", StandardScaler()),
                     ("model", LogisticRegression(max_iter=5000, random_state=RANDOM_STATE))])


def make_random_forest(oob_score=True, **params):
    return RandomForestClassifier(oob_score=oob_score, random_state=RANDOM_STATE, n_jobs=-1, **params)


def make_xgboost(**params):
    return XGBClassifier(random_state=RANDOM_STATE, eval_metric="logloss", n_jobs=4, **params)


def make_regularized_logistic(l1_ratio):
    """L1 (l1_ratio=1) or L2 (l1_ratio=0) logistic regression with the same strength and the saga solver."""
    return Pipeline([("scaler", StandardScaler()),
                     ("model", LogisticRegression(l1_ratio=l1_ratio, alpha=REG_ALPHA, solver="saga",
                                                  max_iter=20000, random_state=RANDOM_STATE))])


# ----------------------------------------------------------------------------- metrics
def evaluate(y, proba, threshold=0.5):
    pred = (proba >= threshold).astype(int)
    return {"precision": precision_score(y, pred, zero_division=0), "recall": recall_score(y, pred),
            "f1": f1_score(y, pred), "roc_auc": roc_auc_score(y, proba)}


def confusion_table(y, pred):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return pd.DataFrame({"": ["actual 0 (no refund)", "actual 1 (refund)"],
                         "predicted 0": [tn, fn], "predicted 1": [fp, tp]})


def overfitting_verdict(gap):
    if gap > 0.10:
        return f"overfits strongly: training ROC AUC is {gap:.4f} above the cross-validated score"
    if gap > 0.03:
        return f"overfits mildly: training ROC AUC is {gap:.4f} above the cross-validated score"
    return f"no meaningful overfitting: the gap is only {gap:.4f}"


def threshold_table(y, proba):
    rows = []
    for t in THRESHOLDS:
        pred = (proba >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
        rows.append({"threshold": t, "TN": tn, "FP": fp, "FN": fn, "TP": tp,
                     "precision": precision_score(y, pred, zero_division=0), "recall": recall_score(y, pred),
                     "f1": f1_score(y, pred), "cost (INR)": FP_COST_INR * fp + FN_COST_INR * fn})
    return pd.DataFrame(rows)


def cheapest_threshold(table):
    """Threshold with the lowest total cost (the lowest such threshold if two tie)."""
    return float(table.loc[table["cost (INR)"].idxmin(), "threshold"])


def fairness_table(y, proba, groups, threshold):
    rows = []
    for g in sorted(pd.unique(groups)):
        mask = groups == g
        pred = (proba[mask] >= threshold).astype(int)
        rows.append({"group": g, "test orders": int(mask.sum()), "actual refunds": int(y[mask].sum()),
                     "predicted risky": int(pred.sum()), "share predicted risky": pred.mean(),
                     "recall": recall_score(y[mask], pred, zero_division=0),
                     "precision": precision_score(y[mask], pred, zero_division=0)})
    return pd.DataFrame(rows)


def over_limit_text(gaps, limit=0.10):
    over = [m for m, g in gaps.items() if g > limit]
    if not over:
        return "All gaps are within the limit; if one were not,"
    return f"The {' and '.join(over)} {'gaps exceed' if len(over) > 1 else 'gap exceeds'} the limit, so"


def key_params(model):
    est = model.named_steps["model"] if isinstance(model, Pipeline) else model
    names = {"LogisticRegression": ["alpha", "l1_ratio", "solver", "max_iter"],
             "RandomForestClassifier": ["n_estimators", "max_depth", "min_samples_leaf", "max_features"],
             "XGBClassifier": ["n_estimators", "max_depth", "learning_rate", "subsample",
                               "colsample_bytree", "min_child_weight"]}[type(est).__name__]
    params = est.get_params()
    return {n: params[n] for n in names}


def model_type(model):
    est = model.named_steps["model"] if isinstance(model, Pipeline) else model
    return ("StandardScaler + " if isinstance(model, Pipeline) else "") + type(est).__name__


# ----------------------------------------------------------------------------- main
def main():
    df = pd.read_csv(MODEL_DATA)
    train, test = train_test_split(df, test_size=0.2, stratify=df[TARGET], random_state=RANDOM_STATE)
    X_train = model_matrix(train)
    columns = list(X_train.columns)
    X_test = model_matrix(test, columns)
    y_train, y_test = train[TARGET].to_numpy(), test[TARGET].to_numpy()

    def section(key, md):
        write_section(REPORT, key, md, title="Modelling report (Part B)")
        print(md)

    # ---- task 2: split
    counts = pd.DataFrame([{"part": name, "orders": len(y), "no refund (0)": int((y == 0).sum()),
                            "refund (1)": int(y.sum()), "refund rate (%)": 100 * y.mean()}
                           for name, y in [("train", y_train), ("test", y_test), ("all", df[TARGET].to_numpy())]])
    section("split", f"""## 2. Train/test split (`src/train.py`)

`orders_model.csv` split 80/20 with `train_test_split(..., test_size=0.2, stratify=refund_requested, random_state=42)`; the refund rate is preserved in both parts. `segment` is one-hot encoded for modelling, together with `distance_band`; the model matrix has **{len(columns)} columns**: {', '.join(f'`{c}`' for c in columns)}.

{md_table(counts, floatfmt='.3f')}
""")

    # ---- task 3: baselines
    always_no = accuracy_score(y_test, np.zeros_like(y_test))
    lr = make_logistic().fit(X_train, y_train)
    lr_proba = lr.predict_proba(X_test)[:, 1]
    lr_m = evaluate(y_test, lr_proba)
    section("baseline", f"""## 3. Baselines and the right metric

A model that always predicts "no refund" scores **accuracy {always_no:.4f}** on the test set while catching **zero** refunds. Because only about {100 * y_test.mean():.1f}% of orders are refunds, accuracy is dominated by the easy majority class, so it rewards a useless model; precision, recall, F1 and ROC AUC on the refund class measure what the care team actually needs.

**Logistic regression** (StandardScaler fitted on the training part only, inside a pipeline), test set at threshold 0.5:

{md_table(confusion_table(y_test, (lr_proba >= 0.5).astype(int)))}

| metric | value |
|---|---|
| precision | {lr_m['precision']:.4f} |
| recall | {lr_m['recall']:.4f} |
| F1 | {lr_m['f1']:.4f} |
| ROC AUC | {lr_m['roc_auc']:.4f} |
""")

    # ---- task 4: ensembles and cross-validation
    rf = make_random_forest().fit(X_train, y_train)
    xgb = make_xgboost().fit(X_train, y_train)
    untuned = {"Logistic regression": (make_logistic, lr), "Random forest": (make_random_forest, rf),
               "XGBoost": (make_xgboost, xgb)}
    rows, verdicts = [], []
    for name, (factory, fitted) in untuned.items():
        m = evaluate(y_test, fitted.predict_proba(X_test)[:, 1])
        cv = cross_val_score(factory(), X_train, y_train, cv=CV, scoring="roc_auc")
        train_auc = roc_auc_score(y_train, fitted.predict_proba(X_train)[:, 1])
        rows.append({"model": name, "test precision": m["precision"], "test recall": m["recall"],
                     "test F1": m["f1"], "test ROC AUC": m["roc_auc"], "CV ROC AUC mean": cv.mean(),
                     "CV ROC AUC std": cv.std(), "train ROC AUC": train_auc, "train - CV gap": train_auc - cv.mean()})
        verdicts.append(f"- **{name}**: {overfitting_verdict(train_auc - cv.mean())}.")
    base_table = pd.DataFrame(rows)
    section("ensembles", f"""## 4. Ensembles and cross-validation

Untuned models (library defaults; random forest with `oob_score=True`). Test metrics at threshold 0.5; cross-validation is 5-fold stratified (`shuffle=True, random_state=42`) on the training part only, scored by ROC AUC.

{md_table(base_table)}

Overfitting (training ROC AUC versus cross-validated ROC AUC):

{chr(10).join(verdicts)}
""")

    # ---- task 5: tuning
    grid = GridSearchCV(make_random_forest(oob_score=False, n_estimators=300), RF_GRID,
                        scoring=TUNING_SCORING, cv=CV, n_jobs=1).fit(X_train, y_train)
    rand = RandomizedSearchCV(make_xgboost(), XGB_SPACE, n_iter=XGB_N_ITER, scoring=TUNING_SCORING,
                              cv=CV, random_state=RANDOM_STATE, n_jobs=1).fit(X_train, y_train)
    lr_cv_ap = cross_val_score(make_logistic(), X_train, y_train, cv=CV, scoring=TUNING_SCORING)
    n_grid = len(list(product(*RF_GRID.values())))
    n_space = int(np.prod([len(v) for v in XGB_SPACE.values()]))
    candidates = {
        "Logistic regression (untuned)": (lr_cv_ap.mean(), lr, "-"),
        "Random forest (GridSearchCV)": (grid.best_score_, grid.best_estimator_, grid.best_params_),
        "XGBoost (RandomizedSearchCV)": (rand.best_score_, rand.best_estimator_, rand.best_params_),
    }
    tune_rows = []
    for name, (cv_score, model, params) in candidates.items():
        m = evaluate(y_test, model.predict_proba(X_test)[:, 1])
        tune_rows.append({"model": name, "CV average precision": cv_score, "test precision": m["precision"],
                          "test recall": m["recall"], "test F1": m["f1"], "test ROC AUC": m["roc_auc"]})
    champion_name = max(candidates, key=lambda n: candidates[n][0])
    champion = candidates[champion_name][1]
    section("tuning", f"""## 5. Tuning

Both searches use 5-fold stratified cross-validation on the training part and the scoring metric **`average_precision`** (area under the precision-recall curve). It is chosen because refunds are the rare class (~{100 * y_train.mean():.1f}%): average precision summarises how well the model ranks the few refund orders above the rest, and unlike accuracy or ROC AUC it is not flattered by the large number of easy "no refund" orders.

| search | model | combinations evaluated | fits (x 5 folds) |
|---|---|---|---|
| GridSearchCV over {', '.join(f'`{k}` {v}' for k, v in RF_GRID.items())} (`n_estimators=300`) | random forest | {n_grid} (every combination) | {5 * n_grid} |
| RandomizedSearchCV, `n_iter={XGB_N_ITER}`, `random_state=42`, over a space of {n_space:,} combinations | XGBoost | {XGB_N_ITER} | {5 * XGB_N_ITER} |

- Random forest `best_params_`: `{grid.best_params_}`; cross-validated average precision **{grid.best_score_:.4f}**.
- XGBoost `best_params_`: `{rand.best_params_}`; cross-validated average precision **{rand.best_score_:.4f}**.
- For comparison, untuned logistic regression scores **{lr_cv_ap.mean():.4f}** on the same cross-validation.

Test-set metrics of each tuned `best_estimator_` (threshold 0.5), reported only, not used for any choice:

{md_table(pd.DataFrame(tune_rows))}

**Champion: {champion_name}**, chosen because it has the highest **cross-validated** average precision ({candidates[champion_name][0]:.4f}), not because of its test score.
""")

    # ---- task 6: decision threshold with a cost
    champ_proba = champion.predict_proba(X_test)[:, 1]
    tt = threshold_table(y_test, champ_proba)
    best_t = cheapest_threshold(tt)
    from src.predict import RISK_THRESHOLD  # imported here to avoid a circular import
    match = "matches" if abs(RISK_THRESHOLD - best_t) < 1e-12 else "DOES NOT MATCH (update src/predict.py)"
    section("threshold", f"""## 6. Decision threshold with a cost

Champion ({champion_name}) probabilities on the test set. Cost model: each false positive costs INR {FP_COST_INR} (a proactive check on an order that would not have been refunded) and each false negative costs INR {FN_COST_INR} (a refund that was not prevented). Total cost = {FP_COST_INR} x FP + {FN_COST_INR} x FN.

{md_table(tt)}

**Cheapest threshold: {best_t}** (total test-set cost INR {int(tt.loc[tt['threshold'] == best_t, 'cost (INR)'].iloc[0]):,}). It is recorded as `RISK_THRESHOLD = {RISK_THRESHOLD}` in `src/predict.py` ({match}). Limitation: this threshold is chosen on the test set, which the brief allows as an explicit exception, so the cost at this threshold is an optimistic estimate of the cost on new orders.
""")

    # ---- task 7: regularization and interpretation
    l2 = make_regularized_logistic(0.0).fit(X_train, y_train)
    l1 = make_regularized_logistic(1.0).fit(X_train, y_train)
    coef = pd.DataFrame({"feature": columns, "L2 coefficient": l2.named_steps["model"].coef_[0],
                         "L1 coefficient": l1.named_steps["model"].coef_[0]})
    removed = coef.loc[coef["L1 coefficient"] == 0, "feature"].tolist()
    n_zero_l2 = int((coef["L2 coefficient"] == 0).sum())
    imp = pd.Series(rf.feature_importances_, index=columns).sort_values(ascending=False).head(10)
    perm = permutation_importance(rf, X_test, y_test, scoring="roc_auc", n_repeats=10,
                                  random_state=RANDOM_STATE, n_jobs=1)
    perm_s = pd.DataFrame({"feature": columns, "mean": perm.importances_mean, "std": perm.importances_std}).set_index("feature")
    imp_table = pd.DataFrame({"rank": range(1, 11), "feature": imp.index, "impurity importance": imp.values,
                              "permutation importance (ROC AUC drop, mean)": perm_s.loc[imp.index, "mean"].values,
                              "permutation std": perm_s.loc[imp.index, "std"].values})
    no_signal = imp_table.loc[imp_table["permutation importance (ROC AUC drop, mean)"]
                              <= imp_table["permutation std"], "feature"].tolist()
    signal = [f for f in imp_table["feature"] if f not in no_signal]
    section("interpretation", f"""## 7. Regularization and interpretation

**L1 versus L2 logistic regression.** Same training data, same standardisation, same strength. Note on the library version: scikit-learn 1.10 removed the `penalty` argument, so the penalty is set with `l1_ratio` (1.0 = L1, 0.0 = L2) and the strength with `alpha = 1/C`; both models use `alpha = {REG_ALPHA}` (C = {1 / REG_ALPHA:g}) and the **`saga`** solver, which supports L1 (the default `lbfgs` raises an error for an L1 penalty).

| model | coefficients exactly zero (of {len(columns)}) |
|---|---|
| L2 (`l1_ratio=0.0`) | {n_zero_l2} |
| L1 (`l1_ratio=1.0`) | {len(removed)} |

Features L1 removes (coefficient exactly zero): {', '.join(f'`{f}`' for f in removed) if removed else 'none'}.

{md_table(coef, floatfmt='.4f')}

**Random forest out-of-bag score** (accuracy on the training orders each tree did not see): **{rf.oob_score_:.4f}**.

**Top 10 features by impurity importance**, with permutation importance on the test set (`scoring="roc_auc"`, 10 repeats, `random_state=42`; reported only, nothing is chosen from it):

{md_table(imp_table)}

The top three features are {', '.join(f'`{f}`' for f in imp.index[:3])}: they describe how late the delivery was, and lateness (together with a low `restaurant_rating`) is exactly what makes a customer ask for a refund, so the ranking makes business sense. Impurity importance also favours continuous columns with many possible split points, which is why columns such as {', '.join(f'`{f}`' for f in no_signal[:3]) if no_signal else 'some continuous columns'} still appear in the top ten.

Permutation importance confirms real signal for {', '.join(f'`{f}`' for f in signal) if signal else 'none of them'}. The features whose mean drop in test ROC AUC is no larger than one standard deviation across the 10 repeats carry **no real signal**: {', '.join(f'`{f}`' for f in no_signal) if no_signal else 'none'}. Because `delay_min`, `delay_ratio` and `actual_delivery_min` carry overlapping information, permuting any one of them understates its importance (the others still hold the same information), so their permutation values are lower bounds.
""")

    # ---- task 8: fairness
    from src.predict import RISK_THRESHOLD as T
    ft = fairness_table(y_test, champ_proba, test["city_tier"].to_numpy(), T)
    gaps = {m: abs(ft[m].iloc[0] - ft[m].iloc[1]) for m in ["share predicted risky", "recall", "precision"]}
    def judge(g):
        return "acceptable" if g <= 0.10 else "not acceptable without review"
    section("fairness", f"""## 8. Fairness check (Metro versus Tier-2)

Champion at `RISK_THRESHOLD = {T}` on the test set, grouped by `city_tier`.

{md_table(ft)}

| measure | absolute gap | judgement |
|---|---|---|
| share predicted risky (demographic parity) | {gaps['share predicted risky']:.4f} | {judge(gaps['share predicted risky'])} |
| recall (equalized odds) | {gaps['recall']:.4f} | {judge(gaps['recall'])} |
| precision | {gaps['precision']:.4f} | {judge(gaps['precision'])} |

A gap is judged acceptable here if it is at most 0.10. A different predicted-risky share between the groups is partly expected, because Tier-2 deliveries are later on average and lateness drives refunds (actual refund rate: Metro {100 * ft.loc[ft['group'] == 'Metro', 'actual refunds'].iloc[0] / ft.loc[ft['group'] == 'Metro', 'test orders'].iloc[0]:.1f}%, Tier-2 {100 * ft.loc[ft['group'] == 'Tier-2', 'actual refunds'].iloc[0] / ft.loc[ft['group'] == 'Tier-2', 'test orders'].iloc[0]:.1f}%); the recall and precision gaps matter more, because they show whether refund-prone orders are caught equally well in both groups. {over_limit_text(gaps)} one concrete mitigation is to choose a separate threshold per `city_tier` on validation data (not the test set) so that recall is equal across the groups, then re-check the total cost. These gaps are **indicative only**: the Tier-2 group has only {int(ft.loc[ft['group'] == 'Tier-2', 'actual refunds'].iloc[0])} positive test orders, so a single misclassified order moves its recall by several points.
""")

    # ---- task 9: versioning
    v1_name = base_table.loc[base_table["CV ROC AUC mean"].idxmax(), "model"]
    v1_model = untuned[v1_name][1]
    today = datetime.date.today().isoformat()
    registry_rows = []
    for version, name, model in [("v1", f"{v1_name} (untuned)", v1_model), ("v2", champion_name, champion)]:
        m = evaluate(y_test, model.predict_proba(X_test)[:, 1])
        bundle = {"version": version, "name": name, "model": model, "feature_columns": columns,
                  "model_type": model_type(model), "hyperparameters": key_params(model),
                  "training_data": MODEL_DATA, "test_roc_auc": m["roc_auc"], "test_f1": m["f1"], "date": today}
        joblib.dump(bundle, MODEL_FILES[version])
        registry_rows.append({"version": version, "file": MODEL_FILES[version], "training data": MODEL_DATA,
                              "model type": bundle["model_type"], "key hyperparameters": str(bundle["hyperparameters"]),
                              "test ROC AUC": m["roc_auc"], "test F1 (threshold 0.5)": m["f1"], "date": today})
    registry = pd.DataFrame(registry_rows)
    with open(REGISTRY, "w", encoding="utf-8") as f:
        f.write(f"""# Model registry

One row per saved refund-risk model version. Both are trained on the 80% training part of `{MODEL_DATA}` (`random_state=42`) and evaluated on the same 20% test part. `v1` is the best untuned baseline (highest cross-validated ROC AUC among the three untuned models); `v2` is the champion chosen by cross-validated average precision. Files are saved with `joblib` and loaded with `src.predict.load_model("v1")` / `load_model("v2")`. The decision threshold for `v2` is `RISK_THRESHOLD = {T}` in `src/predict.py`.

{md_table(registry)}
""")
    section("versioning", f"""## 9. Versioning

- `models/model_v1.pkl`: **{v1_name} (untuned)**, the untuned model with the highest cross-validated ROC AUC in section 4 (chosen by cross-validation, not by test score).
- `models/model_v2.pkl`: **{champion_name}**, the champion from section 5.

{md_table(registry)}

The same rows are written to `models/model_registry.md`. `src/predict.py` provides `load_model(version)`, `predict_one(order_dict)` and `predict_batch(input_csv, output_csv)`.
""")


if __name__ == "__main__":
    main()
