"""Generates and executes the three analysis notebooks (run once: python build_notebooks.py)."""
import nbformat as nbf
from nbclient import NotebookClient

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
SETUP = """import sys; sys.path.insert(0, "..")
import warnings; warnings.filterwarnings("ignore")
import sqlite3, pandas as pd, numpy as np, matplotlib.pyplot as plt, seaborn as sns
from src.config import DB_PATH
from src.sql_utils import load_named_queries, run_named
pd.set_option("display.width", 140); sns.set_theme(style="whitegrid")"""


def save(name, cells):
    nb = nbf.v4.new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    NotebookClient(nb, timeout=600, resources={"metadata": {"path": "notebooks"}}).execute()
    nbf.write(nb, f"notebooks/{name}.ipynb")
    print("built", name)


# --------------------------------------------------------------------------- 01 SQL
save("01_sql_exploration", [
    md("# 01 - SQL exploration\nThe raw CSV is loaded into SQLite (`python -m src.load_data`). Every query below lives in "
       "`sql/01_churn_analysis.sql`, so the notebook and the repo stay in sync."),
    code(SETUP),
    md("## Overall churn"), code("run_named('overall_churn')"),
    md("## Churn by contract type\nMonth-to-month customers churn at ~15x the rate of two-year customers."),
    code("run_named('churn_by_contract')"),
    md("## Churn by tenure bucket\nChurn is concentrated in the first year."), code("run_named('churn_by_tenure_bucket')"),
    md("## Churn by monthly charge band"), code("run_named('churn_by_monthly_charge_band')"),
    md("## Tech support protects fiber customers\nFiber customers *without* tech support churn at ~49%; with it, ~23%."),
    code("run_named('churn_by_internet_and_support')"),
    code("run_named('churn_by_payment_method')"),
    md("## Which segment drives the churn? (window function)\nOne segment - month-to-month fiber customers - "
       "accounts for the majority of all churn."),
    code("run_named('riskiest_segment_share_of_churn')"),
    md("## Revenue lost to churn"), code("run_named('revenue_lost_to_churn')"),
    md("### The query behind it\n"), code("print(load_named_queries()['riskiest_segment_share_of_churn'])"),
])

# --------------------------------------------------------------------------- 02 EDA
save("02_eda", [
    md("# 02 - Exploratory data analysis (pandas / seaborn)"),
    code(SETUP + "\nfrom src.features import load_raw, engineer, ADDON_COLS\nfrom src.config import FIG_DIR\n"
         "df = engineer(load_raw())\ndf.shape"),
    md("## Data quality checks"),
    code("""print('Missing values per column:', int(df.isna().sum().sum()))
print('Duplicate customer IDs:', int(df.customerID.duplicated().sum()))
print('Blank TotalCharges fixed -> 0 (tenure==0 customers):', int((df.tenure == 0).sum()))
df.describe().T.round(2)"""),
    md("## Class balance\n26.5% of customers churned: imbalanced enough that accuracy is misleading "
       "(always predicting 'stay' scores 73.5%). We will judge models on ROC-AUC, precision, recall and F1."),
    code("df.churn.value_counts(normalize=True).rename('share').to_frame().round(3)"),
    md("## Distributions: tenure and monthly charges by churn"),
    code("""fig, ax = plt.subplots(1, 3, figsize=(15, 3.8))
for a, col in zip(ax, ['tenure', 'MonthlyCharges', 'TotalCharges']):
    sns.histplot(data=df, x=col, hue='Churn', bins=30, element='step', stat='density', common_norm=False, ax=a)
plt.tight_layout(); plt.savefig(FIG_DIR / 'eda_distributions.png', bbox_inches='tight'); plt.show()"""),
    md("## Churn rate by categorical driver"),
    code("""cats = ['Contract', 'InternetService', 'PaymentMethod', 'TechSupport', 'OnlineSecurity', 'PaperlessBilling', 'SeniorCitizen', 'Partner']
fig, axes = plt.subplots(2, 4, figsize=(17, 7))
for a, c in zip(axes.ravel(), cats):
    r = df.groupby(c).churn.mean().sort_values(ascending=False)
    sns.barplot(x=r.values, y=r.index, ax=a, color='#2b6cb0'); a.set_title(c); a.set_xlabel('churn rate'); a.set_ylabel('')
    a.axvline(df.churn.mean(), color='k', ls='--', lw=.8)
plt.tight_layout(); plt.savefig(FIG_DIR / 'eda_churn_by_category.png', bbox_inches='tight'); plt.show()"""),
    md("## Correlation with churn (numeric + one-hot encoded features)"),
    code("""enc = pd.get_dummies(df.drop(columns=['customerID', 'Churn', 'gender']), drop_first=False, dtype=int)
corr = enc.corr()['churn'].drop('churn').sort_values()
top = pd.concat([corr.head(8), corr.tail(8)])
fig, ax = plt.subplots(figsize=(7, 6))
top.plot.barh(ax=ax, color=['#2e8b57' if v < 0 else '#c0392b' for v in top]); ax.set_title('Top correlations with churn')
plt.tight_layout(); plt.savefig(FIG_DIR / 'eda_correlations.png', bbox_inches='tight'); plt.show()"""),
    md("## Engineered features\n`num_addons` (0-6 add-on services), `num_services`, `avg_spend_per_service` and `tenure_group`."),
    code("""# Overall the curve is non-monotonic because the 0-add-on group includes customers with NO internet (7% churn).
# Restrict to internet customers to see the real relationship:
net = df[df.InternetService != 'No']
print(net.pivot_table(index='InternetService', columns='num_addons', values='churn', aggfunc='mean').round(2))
df.groupby('tenure_group').agg(churn=('churn', 'mean'), avg_monthly=('MonthlyCharges', 'mean'),
                               avg_addons=('num_addons', 'mean')).round(2)"""),
    md("**Takeaways**\n- Contract type, tenure, fiber internet and missing security/support add-ons are the dominant churn signals.\n"
       "- Electronic-check payers churn at ~45% vs ~15-19% for other payment methods.\n"
       "- Gender shows no signal, so it is excluded from the model (fairness + parsimony).\n"
       "- Among internet customers, churn falls steadily as the number of add-ons rises (DSL 41% with no add-ons -> 1% with all six; fiber 60% -> 9%): "
       "customers with more services are stickier. (Overall the curve looks non-monotonic only because the 0-add-on group "
       "contains internet-free customers, who rarely churn.)"),
])

# --------------------------------------------------------------------------- 03 modeling
save("03_modeling_and_shap", [
    md("# 03 - Modeling, evaluation and SHAP\nTraining logic lives in `src/train.py` (run `python -m src.train`). "
       "This notebook reads its outputs and explains them."),
    code(SETUP + "\nimport json\nfrom IPython.display import Image, display\nfrom src.config import REPORTS_DIR, FIG_DIR\n"
         "metrics = json.load(open(REPORTS_DIR / 'metrics.json'))"),
    md("## Model comparison\nAll models use 5-fold CV on the 80% training split with randomised hyper-parameter search; "
       "class imbalance is handled with class weights (and SMOTE for one comparison). "
       "Test metrics are on an untouched 20% hold-out at threshold 0.5."),
    code("pd.read_csv(REPORTS_DIR / 'model_comparison.csv').drop(columns='best_params').round(3)"),
    md("**Reading the table honestly:** the four models are within ~0.005 ROC-AUC of each other, which is inside "
       "cross-validation noise. On this dataset a regularised logistic regression is almost as good as XGBoost, so the model "
       "choice matters less than the features and what you do with the scores. SMOTE did not beat simple class weights."),
    md("## Final model on the hold-out set"),
    code("""print('Selected:', metrics['selected_model'], '| CV ROC-AUC', round(metrics['cv_roc_auc'], 4))
pd.DataFrame({'@ tuned threshold': metrics['holdout_at_tuned_threshold'], '@ 0.5': metrics['holdout_at_0.5']}).round(3)"""),
    code("display(Image(FIG_DIR / 'roc_curves.png', width=450)); display(Image(FIG_DIR / 'confusion_matrix.png', width=350))"),
    md("## Do the risk tiers mean what they say?\nProbabilities are calibrated (Platt scaling on out-of-fold scores). "
       "Customers in the High tier really did churn at a much higher rate."),
    code("pd.DataFrame(metrics['tier_stats']).T.round(3)"),
    md("## SHAP: why does the model flag a customer?\nEvery customer is scored by a model that never saw them "
       "(5-fold out-of-fold), and SHAP values are computed on the held-out fold."),
    code("display(Image(FIG_DIR / 'shap_summary.png', width=650))"),
    code("display(Image(FIG_DIR / 'shap_importance.png', width=550))"),
    md("## Per-customer explanation\nThe `predictions` table stores each customer's top churn drivers - these feed the Claude "
       "recommendation prompt."),
    code("""conn = sqlite3.connect(DB_PATH)
top = pd.read_sql("SELECT * FROM predictions ORDER BY risk_score DESC LIMIT 3", conn)
for _, r in top.iterrows():
    print(r.customerid, f"{r.churn_probability:.0%}", '->', [d['feature'] for d in json.loads(r.top_churn_drivers)])"""),
])
