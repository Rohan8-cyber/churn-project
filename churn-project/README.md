# Customer Churn Analysis & Prediction with an AI Insights Layer

An end-to-end analytics project: **SQL → EDA → feature engineering → ML → SHAP explainability → Claude-powered recommendations and text-to-SQL → Streamlit dashboard → executive summary.**

> **Business question:** A telecom company is losing 26.5% of its customers (≈ $1.67M annualised revenue). Why do they leave, who will leave next, and what should we do about it?

## Key results

| | |
|---|---|
| Biggest churn driver | Month-to-month **fiber** customers: **30% of customers, 62% of all churn** |
| Model | XGBoost, hold-out **ROC-AUC 0.846**, recall 0.75, precision 0.55, F1 0.63 |
| Targeting power | The High-risk tier (21% of customers) contains **53% of churners**, 2.5x better than random outreach |
| Calibration | Actual churn rate: **High tier 66%, Medium 36%, Low 8%** |
| Estimated impact | ≈ **$157K/yr net** under stated assumptions (25% offer success, $50/offer); sensitivity table in the [executive summary](reports/executive_summary.md) |

![SHAP summary](reports/figures/shap_summary.png)

## Pipeline

```
raw CSV ──► SQLite ──► features.py ──► train.py ──► predictions + SHAP drivers ──► telco.db
                                                                   │
              ┌────────────────────────────────────────────────────┤
              ▼                                                    ▼
   ai_layer.py (Claude)                                    Streamlit dashboard
   • retention recommendation per customer                 • KPIs, filters, ROI what-if
   • "ask your data": question → guarded SQL               • high-risk table, SHAP explainer
```

## Quick start

```bash
git clone <your-repo> && cd churn-project
python -m venv venv && source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
# put WA_Fn-UseC_-Telco-Customer-Churn.csv in data/  (Kaggle: blastchar/telco-customer-churn)

./run_all.sh                       # load → SQL → train (~2 min) → recommendations → notebooks → tests
streamlit run app/streamlit_app.py
```

**AI features:** copy `.env.example` to `.env` and add your `ANTHROPIC_API_KEY`. Without a key the app still works in demo mode (rule-based recommendations + four canned example questions).

## Repository layout

```
sql/01_churn_analysis.sql      named SQL queries (group-bys, CASE buckets, window function)
src/load_data.py               CSV → SQLite
src/features.py                cleaning + engineered features (tenure_group, num_addons, avg_spend_per_service ...)
src/train.py                   model comparison, tuning, calibration, SHAP, out-of-fold scoring
src/ai_layer.py                Claude recommendations + text-to-SQL with guardrails
app/streamlit_app.py           dashboard
notebooks/                     01 SQL · 02 EDA · 03 modeling & SHAP (executed, outputs saved)
reports/executive_summary.md   one-page business write-up
tests/                         25 tests (SQL guard, mocked-LLM paths, features, app smoke test)
```

## Modeling approach

- **Split:** stratified 80/20. The 20% hold-out is touched only for final reporting.
- **Imbalance (26.5% positive):** class weights / `scale_pos_weight`, with a SMOTE variant for comparison. SMOTE applied *inside* the CV pipeline so synthetic rows never leak into validation folds.
- **Selection:** by 5-fold cross-validated ROC-AUC on the training set, never by test score. Randomised hyper-parameter search for each model.
- **Threshold:** tuned for F1 on out-of-fold *training* predictions (0.57), not on the test set.

| Model | CV ROC-AUC | Test precision | Test recall | Test F1 | Test ROC-AUC |
|---|---|---|---|---|---|
| XGBoost | 0.850 | 0.509 | 0.805 | 0.624 | 0.846 |
| Random Forest | 0.847 | 0.539 | 0.773 | 0.635 | 0.843 |
| Logistic Regression | 0.847 | 0.502 | 0.789 | 0.613 | 0.842 |
| Logistic Regression + SMOTE | 0.845 | 0.498 | 0.781 | 0.608 | 0.840 |

*(precision/recall/F1 at threshold 0.5)*. **The four models are within noise of each other.** A regularised logistic regression is almost as good as XGBoost here, and SMOTE did not beat plain class weights. The business value comes from the features, calibration and the action plan more than the algorithm.

![ROC](reports/figures/roc_curves.png)

### Design decisions worth discussing
- **Every customer is scored out-of-fold**: the dashboard never shows a prediction from a model that trained on that customer, so the numbers are honest.
- **Class weights distort probabilities**, so raw scores are mapped to real churn probabilities with Platt scaling. This is what makes "expected revenue at risk" meaningful (calibrated total $1.667M vs actual churned revenue $1.670M).
- **Gender is excluded** from the model: no signal (26.9% vs 26.2% churn) and not an actionable or fair basis for retention decisions.
- **SHAP values** are computed per customer on held-out folds and stored; they feed the LLM prompt so recommendations are grounded in the model's reasons, not in generic advice.

## The AI layer

1. **Retention recommendations.** For a high-risk customer, Claude receives the profile, calibrated risk, top SHAP drivers, protective factors and a fixed menu of retention levers, and writes a 2-3 sentence plan. The prompt forbids inventing discounts or prices. Falls back to deterministic rules if no key / API error.
2. **Ask your data (text-to-SQL).** Claude gets the live schema plus the exact allowed category values and returns one `SELECT`. Defence in depth before anything runs:
   - regex validation (single statement, `SELECT`/`WITH` only, forbidden keywords, table allow-list, string literals/comments ignored)
   - read-only SQLite connection (`mode=ro`) + `PRAGMA query_only`
   - an SQLite **authorizer** that denies every operation except read/select/function
   - 5 s timeout and 200-row cap; one automatic self-repair retry on SQL errors
   - tests prove malicious model output (e.g. `DROP TABLE`) is blocked and data stays intact

## Limitations (be upfront about these)
- The dataset is a **public IBM sample snapshot**, not real production data; there is no time dimension, so the model cannot be validated out-of-time.
- "Revenue saved" is a **scenario** driven by assumed offer success rate and cost. It must be measured with an A/B test.
- The model predicts *who will churn*, not *who will respond to an offer*; uplift modelling is the natural next step.
- The live Claude calls were verified with a mocked client in tests; run with your own key to see real outputs.

## Next steps
Add SHAP-based what-if simulation (change contract → new risk), out-of-time validation, uplift modelling, and a scheduled re-scoring job.

## Add before publishing
- Dashboard screenshots in `reports/figures/` and linked here
- Live link (Streamlit Community Cloud: deploy `app/streamlit_app.py`, add `ANTHROPIC_API_KEY` as a secret)
- 2-minute demo video
