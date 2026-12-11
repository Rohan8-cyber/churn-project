"""Steps 4-5: model comparison, evaluation, calibration, SHAP explainability, scoring.

Run:  python -m src.train

Outputs
  models/model.joblib               final model (fit on the training split only)
  reports/model_comparison.csv      CV + hold-out metrics for every model
  reports/metrics.json              headline numbers (used by README / dashboard)
  reports/figures/*.png             ROC, confusion matrix, SHAP plots
  data/predictions.parquet|csv      out-of-fold churn probability + SHAP drivers for ALL customers
  data/telco.db                     `predictions` table + `customer_risk` view (for SQL / text-to-SQL)
"""
import json
import sqlite3
import warnings

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import (RandomizedSearchCV, StratifiedKFold,
                                     cross_val_predict, train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from .config import (DB_PATH, DATA_DIR, FIG_DIR, HIGH_RISK_THRESHOLD, MEDIUM_RISK_THRESHOLD,
                     MODEL_DIR, RANDOM_STATE, REPORTS_DIR)
from .features import CATEGORICAL_FEATURES, FEATURES, NUMERIC_FEATURES, TARGET, load_features

warnings.filterwarnings("ignore")
plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False})


# ----------------------------------------------------------------------------- helpers
def make_preprocessor() -> ColumnTransformer:
    return ColumnTransformer([
        ("num", StandardScaler(), NUMERIC_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
    ])


def pretty_name(raw: str) -> str:
    """'cat__Contract_Month-to-month' -> 'Contract = Month-to-month'."""
    raw = raw.split("__", 1)[1]
    for col in CATEGORICAL_FEATURES:
        if raw.startswith(col + "_"):
            return f"{col} = {raw[len(col) + 1:]}"
    return raw


def metrics_at(y_true, proba, thr) -> dict:
    pred = (proba >= thr).astype(int)
    return {"threshold": round(float(thr), 3),
            "precision": precision_score(y_true, pred),
            "recall": recall_score(y_true, pred),
            "f1": f1_score(y_true, pred),
            "roc_auc": roc_auc_score(y_true, proba),
            "pr_auc": average_precision_score(y_true, proba)}


def best_f1_threshold(y_true, proba) -> float:
    grid = np.arange(0.10, 0.90, 0.01)
    scores = [f1_score(y_true, (proba >= t).astype(int)) for t in grid]
    return float(grid[int(np.argmax(scores))])


def shap_values_for(pipe: Pipeline, X_train, X_val):
    """SHAP values (log-odds for LR/XGB, probability for RF) on the transformed val features."""
    pre, clf = pipe.named_steps["pre"], pipe.named_steps["clf"]
    Xt_train, Xt_val = pre.transform(X_train), pre.transform(X_val)
    if isinstance(clf, LogisticRegression):
        explainer = shap.LinearExplainer(clf, Xt_train)
        vals = explainer.shap_values(Xt_val)
    else:
        explainer = shap.TreeExplainer(clf)
        vals = explainer.shap_values(Xt_val)
    if isinstance(vals, list):          # older shap: [class0, class1]
        vals = vals[1]
    vals = np.asarray(vals)
    if vals.ndim == 3:                  # newer shap: (n, features, classes)
        vals = vals[:, :, 1]
    return vals, Xt_val


# ----------------------------------------------------------------------------- main
def main():
    MODEL_DIR.mkdir(exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    df = load_features()
    X, y = df[FEATURES], df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
    cv = StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE)
    pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
    print(f"Train {len(X_train):,} / Test {len(X_test):,} | churn rate {y.mean():.1%} | "
          f"scale_pos_weight {pos_weight:.2f}")

    # ---- candidate models (class imbalance handled with class weights; SMOTE variant for comparison)
    candidates = {
        "Logistic Regression": (
            Pipeline([("pre", make_preprocessor()),
                      ("clf", LogisticRegression(class_weight="balanced", max_iter=2000))]),
            {"clf__C": [0.01, 0.03, 0.1, 0.3, 1, 3]}),
        "Logistic Regression + SMOTE": (
            ImbPipeline([("pre", make_preprocessor()), ("smote", SMOTE(random_state=RANDOM_STATE)),
                         ("clf", LogisticRegression(max_iter=2000))]),
            {"clf__C": [0.01, 0.03, 0.1, 0.3, 1, 3]}),
        "Random Forest": (
            Pipeline([("pre", make_preprocessor()),
                      ("clf", RandomForestClassifier(class_weight="balanced_subsample",
                                                     n_jobs=-1, random_state=RANDOM_STATE))]),
            {"clf__n_estimators": [200, 400], "clf__max_depth": [4, 6, 8, 12],
             "clf__min_samples_leaf": [5, 10, 20], "clf__max_features": ["sqrt", 0.3]}),
        "XGBoost": (
            Pipeline([("pre", make_preprocessor()),
                      ("clf", XGBClassifier(scale_pos_weight=pos_weight, eval_metric="logloss",
                                            n_jobs=-1, random_state=RANDOM_STATE))]),
            {"clf__n_estimators": [150, 300, 500], "clf__max_depth": [2, 3, 4],
             "clf__learning_rate": [0.02, 0.05, 0.1], "clf__subsample": [0.7, 0.9],
             "clf__colsample_bytree": [0.6, 0.8], "clf__min_child_weight": [1, 5, 10]}),
    }

    rows, fitted = [], {}
    for name, (pipe, space) in candidates.items():
        n_iter = min(12, int(np.prod([len(v) for v in space.values()])))
        search = RandomizedSearchCV(pipe, space, n_iter=n_iter, scoring="roc_auc", cv=cv,
                                    random_state=RANDOM_STATE, n_jobs=1, refit=True)
        search.fit(X_train, y_train)
        proba = search.predict_proba(X_test)[:, 1]
        row = {"model": name, "cv_roc_auc": search.best_score_,
               **{f"test_{k}": v for k, v in metrics_at(y_test, proba, 0.5).items() if k != "threshold"},
               "best_params": json.dumps({k.replace("clf__", ""): (v.item() if hasattr(v, "item") else v)
                                          for k, v in search.best_params_.items()})}
        rows.append(row)
        fitted[name] = (search.best_estimator_, proba)
        print(f"{name:30s} CV AUC {search.best_score_:.4f} | test AUC {row['test_roc_auc']:.4f} "
              f"P {row['test_precision']:.3f} R {row['test_recall']:.3f} F1 {row['test_f1']:.3f}")

    comp = pd.DataFrame(rows).sort_values("cv_roc_auc", ascending=False).reset_index(drop=True)
    comp.to_csv(REPORTS_DIR / "model_comparison.csv", index=False)

    # ---- pick the winner on CROSS-VALIDATED AUC (never on the test set)
    best_name = comp.loc[0, "model"]
    # The SMOTE variant is a comparison experiment; the deployable model must be explainable by SHAP
    # directly, which an imblearn pipeline also supports, so no special-casing is needed beyond this.
    best_pipe, test_proba = fitted[best_name]
    print(f"\nSelected model (best CV ROC-AUC): {best_name}")

    # ---- threshold chosen on out-of-fold TRAIN predictions (no test leakage)
    oof_train = cross_val_predict(clone(best_pipe), X_train, y_train, cv=cv, method="predict_proba")[:, 1]
    thr = best_f1_threshold(y_train, oof_train)
    final = metrics_at(y_test, test_proba, thr)
    at_default = metrics_at(y_test, test_proba, 0.5)
    print(f"Hold-out @ thr={thr:.2f}: " + ", ".join(f"{k}={v:.3f}" for k, v in final.items() if k != 'threshold'))

    # naive baseline for context
    baseline_acc = 1 - y_test.mean()
    cm = confusion_matrix(y_test, (test_proba >= thr).astype(int))
    joblib.dump(best_pipe, MODEL_DIR / "model.joblib")

    # ---- figures: ROC (all models) + confusion matrix
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    for name, (_, p) in fitted.items():
        fpr, tpr, _ = roc_curve(y_test, p)
        ax.plot(fpr, tpr, lw=2 if name == best_name else 1.2,
                label=f"{name} ({roc_auc_score(y_test, p):.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curves (hold-out set)")
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout(); fig.savefig(FIG_DIR / "roc_curves.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(4, 3.6))
    ax.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, f"{v}", ha="center", va="center", color="white" if v > cm.max() / 2 else "black", fontsize=13)
    ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["Stay", "Churn"], yticklabels=["Stay", "Churn"],
           xlabel="Predicted", ylabel="Actual", title=f"Confusion matrix @ {thr:.2f}")
    fig.tight_layout(); fig.savefig(FIG_DIR / "confusion_matrix.png"); plt.close(fig)

    # ---- out-of-fold scoring + SHAP for ALL customers (every customer is scored by a model that never saw them)
    n = len(X)
    oof_score = np.zeros(n)
    shap_all = None
    Xt_all = None
    feature_names = None
    for tr_idx, va_idx in cv.split(X, y):
        pipe = clone(best_pipe).fit(X.iloc[tr_idx], y.iloc[tr_idx])
        oof_score[va_idx] = pipe.predict_proba(X.iloc[va_idx])[:, 1]
        vals, Xt_val = shap_values_for(pipe, X.iloc[tr_idx], X.iloc[va_idx])
        if shap_all is None:
            shap_all = np.zeros((n, vals.shape[1]))
            Xt_all = np.zeros((n, vals.shape[1]))
            feature_names = [pretty_name(f) if f.startswith("cat__") else f.split("__", 1)[1]
                             for f in pipe.named_steps["pre"].get_feature_names_out()]
        shap_all[va_idx], Xt_all[va_idx] = vals, Xt_val
    print(f"Out-of-fold ROC-AUC on all customers: {roc_auc_score(y, oof_score):.4f}")

    # ---- calibration: class weights distort raw scores, so map scores -> real churn probabilities (Platt)
    platt = LogisticRegression().fit(np.log(oof_score / (1 - oof_score)).reshape(-1, 1), y)
    prob = platt.predict_proba(np.log(oof_score / (1 - oof_score)).reshape(-1, 1))[:, 1]
    joblib.dump(platt, MODEL_DIR / "calibrator.joblib")

    tier = np.where(prob >= HIGH_RISK_THRESHOLD, "High",
                    np.where(prob >= MEDIUM_RISK_THRESHOLD, "Medium", "Low"))

    # ---- global SHAP plots
    plt.figure()
    shap.summary_plot(shap_all, Xt_all, feature_names=feature_names, max_display=15, show=False)
    plt.title("SHAP summary - what pushes customers toward churn", fontsize=10)
    plt.tight_layout(); plt.savefig(FIG_DIR / "shap_summary.png", bbox_inches="tight"); plt.close()

    mean_abs = pd.Series(np.abs(shap_all).mean(0), index=feature_names).sort_values()
    fig, ax = plt.subplots(figsize=(6.5, 5))
    mean_abs.tail(15).plot.barh(ax=ax, color="#2b6cb0")
    ax.set(xlabel="mean |SHAP value|", title="Top 15 churn drivers (global importance)")
    fig.tight_layout(); fig.savefig(FIG_DIR / "shap_importance.png"); plt.close(fig)
    top_global = mean_abs.sort_values(ascending=False).head(10).round(4).to_dict()

    # ---- per-customer top drivers (positive SHAP = pushes toward churn; negative = protective)
    def drivers(i, k=3):
        order = np.argsort(-shap_all[i])
        up = [{"feature": feature_names[j], "impact": round(float(shap_all[i, j]), 3)}
              for j in order[:k] if shap_all[i, j] > 0]
        down = [{"feature": feature_names[j], "impact": round(float(shap_all[i, j]), 3)}
                for j in order[::-1][:2] if shap_all[i, j] < 0]
        return up, down

    up_down = [drivers(i) for i in range(n)]
    pred = pd.DataFrame({
        "customerid": df["customerID"].values,
        "risk_score": oof_score.round(4),
        "churn_probability": prob.round(4),
        "risk_tier": tier,
        "top_churn_drivers": [json.dumps(u) for u, _ in up_down],
        "top_protective_factors": [json.dumps(d) for _, d in up_down],
    })
    pred.to_csv(DATA_DIR / "predictions.csv", index=False)

    # ---- write back to SQLite so SQL / text-to-SQL can use the scores
    with sqlite3.connect(DB_PATH) as conn:
        pred.to_sql("predictions", conn, if_exists="replace", index=False)
        conn.execute("DROP VIEW IF EXISTS customer_risk")
        conn.execute("""
            CREATE VIEW customer_risk AS
            SELECT c.customerid, c.gender, c.seniorcitizen, c.partner, c.dependents, c.tenure,
                   c.contract, c.internetservice, c.techsupport, c.onlinesecurity,
                   c.paymentmethod, c.paperlessbilling, c.monthlycharges, c.totalcharges,
                   c.churn AS actually_churned,
                   p.churn_probability, p.risk_tier,
                   ROUND(c.monthlycharges * 12, 2) AS annual_revenue,
                   ROUND(c.monthlycharges * 12 * p.churn_probability, 2) AS expected_annual_loss
            FROM customers c JOIN predictions p USING (customerid)""")

    # ---- headline metrics
    tier_stats = (pd.DataFrame({"tier": tier, "churned": y.values, "annual": df["MonthlyCharges"].values * 12})
                  .groupby("tier").agg(customers=("churned", "size"), actual_churn_rate=("churned", "mean"),
                                       annual_revenue=("annual", "sum")).reindex(["High", "Medium", "Low"]))
    metrics = {
        "selected_model": best_name,
        "cv_roc_auc": float(comp.loc[0, "cv_roc_auc"]),
        "holdout_at_tuned_threshold": {k: round(float(v), 4) for k, v in final.items()},
        "holdout_at_0.5": {k: round(float(v), 4) for k, v in at_default.items()},
        "majority_class_accuracy_baseline": round(float(baseline_acc), 4),
        "confusion_matrix": cm.tolist(),
        "oof_roc_auc_all_customers": round(float(roc_auc_score(y, oof_score)), 4),
        "top_global_shap_features": top_global,
        "tier_stats": {t: {k: float(v) for k, v in r.items()} for t, r in tier_stats.iterrows()},
        "tier_thresholds": {"high": HIGH_RISK_THRESHOLD, "medium": MEDIUM_RISK_THRESHOLD},
    }
    (REPORTS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print("\nTier validation (actual churn rate inside each predicted tier):")
    print(tier_stats.round(3).to_string())
    print("\nTop global SHAP drivers:", list(top_global)[:6])
    print("\nSaved model, metrics, figures, predictions.")


if __name__ == "__main__":
    main()
