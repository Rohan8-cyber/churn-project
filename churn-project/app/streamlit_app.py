"""Step 7: Churn dashboard.  Run:  streamlit run app/streamlit_app.py"""
import json
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import plotly.express as px
import streamlit as st

from src import ai_layer
from src.config import (DB_PATH, DEFAULT_OFFER_COST, DEFAULT_SAVE_RATE, FIG_DIR, REPORTS_DIR)

st.set_page_config(page_title="Churn Intelligence", layout="wide")
TIER_COLORS = {"High": "#c0392b", "Medium": "#e6a23c", "Low": "#2e8b57"}


# ----------------------------------------------------------------------------- data
@st.cache_data
def load_data() -> pd.DataFrame:
    with sqlite3.connect(DB_PATH) as conn:
        df = pd.read_sql("""SELECT r.*, p.risk_score, p.top_churn_drivers, p.top_protective_factors
                            FROM customer_risk r JOIN predictions p USING (customerid)""", conn)
    df["tenure_group"] = pd.cut(df["tenure"], [-1, 11, 23, 47, 72],
                                labels=["0-11 mo", "12-23 mo", "24-47 mo", "48+ mo"]).astype(str)
    df["churned"] = (df["actually_churned"] == "Yes").astype(int)
    return df


@st.cache_data
def load_metrics() -> dict:
    return json.loads((REPORTS_DIR / "metrics.json").read_text())


@st.cache_resource
def get_client():
    return ai_layer.get_client()


def money(x: float) -> str:
    return f"${x/1e6:,.2f}M" if abs(x) >= 1e6 else f"${x/1e3:,.0f}K" if abs(x) >= 1e4 else f"${x:,.0f}"


df_all, metrics, client = load_data(), load_metrics(), get_client()

# ----------------------------------------------------------------------------- sidebar
st.sidebar.title("Filters")
contract = st.sidebar.multiselect("Contract", sorted(df_all.contract.unique()), default=sorted(df_all.contract.unique()))
internet = st.sidebar.multiselect("Internet service", sorted(df_all.internetservice.unique()),
                                  default=sorted(df_all.internetservice.unique()))
tenure_g = st.sidebar.multiselect("Tenure group", ["0-11 mo", "12-23 mo", "24-47 mo", "48+ mo"],
                                  default=["0-11 mo", "12-23 mo", "24-47 mo", "48+ mo"])
tiers = st.sidebar.multiselect("Risk tier", ["High", "Medium", "Low"], default=["High", "Medium", "Low"])

st.sidebar.title("Retention assumptions")
save_rate = st.sidebar.slider("Offer success rate (share of would-be churners kept)", 0.05, 0.60,
                              DEFAULT_SAVE_RATE, 0.05, format="%.2f")
offer_cost = st.sidebar.number_input("Cost per contacted customer ($)", 0.0, 500.0, DEFAULT_OFFER_COST, 5.0)
st.sidebar.caption("AI layer: " + ("Claude API connected" if client else
                                    "demo mode (set ANTHROPIC_API_KEY for live Claude)"))

df = df_all[df_all.contract.isin(contract) & df_all.internetservice.isin(internet)
            & df_all.tenure_group.isin(tenure_g) & df_all.risk_tier.isin(tiers)]

st.title("Customer Churn Intelligence")
st.caption("Predict who will leave, understand why, and decide who to call first.")
if df.empty:
    st.warning("No customers match the current filters.")
    st.stop()

tab_over, tab_risk, tab_one, tab_ask, tab_model = st.tabs(
    ["Overview", "High-risk customers", "Customer explainer", "Ask your data", "Model"])

# ----------------------------------------------------------------------------- overview
with tab_over:
    high = df[df.risk_tier == "High"]
    prevented = (high.expected_annual_loss.sum()) * save_rate
    cost = len(high) * offer_cost
    k = st.columns(5)
    k[0].metric("Customers", f"{len(df):,}")
    k[1].metric("Historical churn rate", f"{df.churned.mean():.1%}")
    k[2].metric("Monthly revenue", money(df.monthlycharges.sum()))
    k[3].metric("Expected annual revenue at risk", money(df.expected_annual_loss.sum()),
                help="Sum of (churn probability x 12 x monthly charge) across the filtered customers.")
    k[4].metric("High-risk customers", f"{len(high):,}")

    st.subheader("Retention program estimate (high-risk tier)")
    r = st.columns(3)
    r[0].metric("Revenue protected", money(prevented), help="Expected annual loss of the high-risk tier x offer success rate")
    r[1].metric("Program cost", money(cost))
    r[2].metric("Net benefit", money(prevented - cost))

    c1, c2 = st.columns(2)
    by_contract = df.groupby("contract").agg(churn_rate=("churned", "mean"), customers=("churned", "size")).reset_index()
    fig = px.bar(by_contract, x="contract", y="churn_rate", text=by_contract.churn_rate.map("{:.1%}".format),
                 title="Historical churn rate by contract", color_discrete_sequence=["#2b6cb0"])
    fig.update_yaxes(tickformat=".0%", title=None); fig.update_xaxes(title=None)
    c1.plotly_chart(fig, use_container_width=True)

    order = ["0-11 mo", "12-23 mo", "24-47 mo", "48+ mo"]
    by_t = df.groupby("tenure_group").agg(churn_rate=("churned", "mean")).reindex(order).dropna().reset_index()
    fig = px.bar(by_t, x="tenure_group", y="churn_rate", text=by_t.churn_rate.map("{:.1%}".format),
                 title="Historical churn rate by tenure", color_discrete_sequence=["#2b6cb0"])
    fig.update_yaxes(tickformat=".0%", title=None); fig.update_xaxes(title=None)
    c2.plotly_chart(fig, use_container_width=True)

    c3, c4 = st.columns(2)
    tier = df.groupby("risk_tier").agg(customers=("churned", "size"), actual=("churned", "mean"),
                                       loss=("expected_annual_loss", "sum")).reindex(["High", "Medium", "Low"]).dropna().reset_index()
    fig = px.bar(tier, x="risk_tier", y="customers", color="risk_tier", color_discrete_map=TIER_COLORS,
                 text=tier.actual.map("{:.0%} actually churned".format), title="Customers by predicted risk tier")
    fig.update_layout(showlegend=False); fig.update_xaxes(title=None)
    c3.plotly_chart(fig, use_container_width=True)
    seg = df.groupby(["contract", "internetservice"]).expected_annual_loss.sum().reset_index()
    fig = px.bar(seg, x="expected_annual_loss", y="contract", color="internetservice", orientation="h",
                 title="Expected annual revenue at risk by segment", labels={"expected_annual_loss": "$"})
    fig.update_layout(legend_title=None); fig.update_yaxes(title=None)
    c4.plotly_chart(fig, use_container_width=True)

# ----------------------------------------------------------------------------- high-risk table
with tab_risk:
    n_show = st.slider("Rows", 10, 500, 100, 10)
    tbl = df.sort_values("risk_score", ascending=False).head(n_show).copy()

    def top_driver(js):
        d = json.loads(js)
        return "; ".join(x["feature"] for x in d[:3])

    tbl["main_drivers"] = tbl.top_churn_drivers.map(top_driver)
    show = tbl[["customerid", "risk_tier", "churn_probability", "contract", "tenure", "internetservice",
                "monthlycharges", "expected_annual_loss", "main_drivers"]]
    st.dataframe(show, use_container_width=True, hide_index=True, column_config={
        "churn_probability": st.column_config.ProgressColumn("Churn probability", min_value=0, max_value=1, format="%.2f"),
        "monthlycharges": st.column_config.NumberColumn("Monthly $", format="$%.2f"),
        "expected_annual_loss": st.column_config.NumberColumn("Expected annual loss", format="$%.0f")})
    st.download_button("Download as CSV", show.to_csv(index=False), "high_risk_customers.csv", "text/csv")

# ----------------------------------------------------------------------------- customer explainer
with tab_one:
    ids = df.sort_values("risk_score", ascending=False).customerid.tolist()
    cid = st.selectbox("Customer (sorted by risk)", ids[:500], help="Highest-risk customers in the current filter")
    row = df_all[df_all.customerid == cid].iloc[0]
    m = st.columns(4)
    m[0].metric("Churn probability", f"{row.churn_probability:.0%}")
    m[1].metric("Risk tier", row.risk_tier)
    m[2].metric("Monthly charge", f"${row.monthlycharges:,.2f}")
    m[3].metric("Tenure", f"{row.tenure} months")
    st.write(f"**Contract:** {row.contract}  |  **Internet:** {row.internetservice}  |  "
             f"**Tech support:** {row.techsupport}  |  **Payment:** {row.paymentmethod}")

    up, down = json.loads(row.top_churn_drivers), json.loads(row.top_protective_factors)
    exp = pd.DataFrame(up + down)
    if not exp.empty:
        exp["direction"] = exp.impact.map(lambda v: "Pushes toward churn" if v > 0 else "Keeps customer loyal")
        fig = px.bar(exp.sort_values("impact"), x="impact", y="feature", color="direction", orientation="h",
                     color_discrete_map={"Pushes toward churn": "#c0392b", "Keeps customer loyal": "#2e8b57"},
                     title="Why the model scores this customer this way (SHAP)")
        fig.update_layout(legend_title=None); fig.update_yaxes(title=None)
        st.plotly_chart(fig, use_container_width=True)

    if st.button("Generate retention recommendation", type="primary"):
        with st.spinner("Writing recommendation..."):
            rec = ai_layer.recommend(cid, client)
        st.success(rec["text"])
        st.caption("Generated by Claude" if rec["source"] == "claude" else "Rule-based fallback (no API key)")

# ----------------------------------------------------------------------------- ask your data
with tab_ask:
    st.write("Ask a question in plain English. The question is translated to SQL, validated as a "
             "**read-only SELECT**, and run against the customer database.")
    examples = ["Which customers on month-to-month contracts are most at risk?",
                "How much expected revenue is at risk by contract type?",
                "How many fiber optic customers are in each risk tier?",
                "Does tech support reduce churn?"]
    cols = st.columns(len(examples))
    for i, ex in enumerate(examples):
        if cols[i].button(ex, key=f"ex{i}"):
            st.session_state["q"] = ex
    q = st.text_input("Your question", key="q")
    if q:
        with st.spinner("Thinking..."):
            res = ai_layer.ask_data(q, client)
        if res["sql"]:
            st.code(res["sql"], language="sql")
        if res["error"]:
            st.error(res["error"])
        elif res["df"] is not None:
            st.dataframe(res["df"], use_container_width=True, hide_index=True)
            st.caption(f"{len(res['df'])} rows | source: {res['source']}")

# ----------------------------------------------------------------------------- model tab
with tab_model:
    h = metrics["holdout_at_tuned_threshold"]
    a = st.columns(5)
    a[0].metric("Selected model", metrics["selected_model"])
    a[1].metric("ROC-AUC (hold-out)", f"{h['roc_auc']:.3f}")
    a[2].metric("Recall", f"{h['recall']:.2f}")
    a[3].metric("Precision", f"{h['precision']:.2f}")
    a[4].metric("F1", f"{h['f1']:.2f}")
    st.caption(f"Hold-out set of 1,409 customers never used for training or model selection. "
               f"Decision threshold {h['threshold']} tuned on out-of-fold training predictions.")
    comp = pd.read_csv(REPORTS_DIR / "model_comparison.csv").drop(columns=["best_params"])
    st.dataframe(comp.round(3), use_container_width=True, hide_index=True)
    i1, i2 = st.columns(2)
    i1.image(str(FIG_DIR / "roc_curves.png"))
    i2.image(str(FIG_DIR / "shap_importance.png"))
    st.image(str(FIG_DIR / "shap_summary.png"), width=650)
    st.subheader("Do the risk tiers mean what they say?")
    ts = pd.DataFrame(metrics["tier_stats"]).T
    ts["actual_churn_rate"] = ts.actual_churn_rate.map("{:.1%}".format)
    ts["annual_revenue"] = ts.annual_revenue.map(money)
    st.dataframe(ts, use_container_width=True)
