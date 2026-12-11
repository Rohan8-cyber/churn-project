"""Step 6: the AI layer.

1. Retention recommendations  - turn a customer's SHAP drivers into a plain-English action plan.
2. "Ask your data"            - natural-language question -> *validated, read-only* SQL -> results.

Both features call Claude when ANTHROPIC_API_KEY is set. Without a key they degrade gracefully
(rule-based recommendations, a few canned demo queries) so the app always runs.
"""
from __future__ import annotations

import json
import os
import re
import sqlite3
import time

import pandas as pd

from .config import DB_PATH, REPORTS_DIR

try:                                     # optional: load ANTHROPIC_API_KEY from .env
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:                      # pragma: no cover
    pass

MODEL = os.getenv("CLAUDE_MODEL", "claude-sonnet-5-5")

RETENTION_LEVERS = """\
- Offer a discounted 12- or 24-month contract (for month-to-month customers)
- Free 3-month trial of Online Security and/or Tech Support (for internet customers without them)
- Small bill credit for switching to automatic payment (for electronic-check / mailed-check payers)
- Plan or bundle review to lower the monthly bill without losing services (for high bills)
- Proactive network-quality check and service call (for fiber customers)
- Onboarding / welcome call and first-year loyalty perk (for customers in their first year)
- Add a second line or streaming bundle at a promotional rate (for single-service customers)"""


def get_client():
    """Return an Anthropic client, or None when no API key is configured."""
    if not os.getenv("ANTHROPIC_API_KEY"):
        return None
    import anthropic
    return anthropic.Anthropic()


def _llm(client, system: str, user: str, max_tokens: int = 400) -> str:
    resp = client.messages.create(model=MODEL, max_tokens=max_tokens, temperature=0,
                                  system=system, messages=[{"role": "user", "content": user}])
    return "".join(b.text for b in resp.content if b.type == "text").strip()


# =============================================================================
# 1. Retention recommendations
# =============================================================================
def customer_context(customer_id: str, db_path=DB_PATH) -> dict:
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute(
            """SELECT c.*, p.churn_probability, p.risk_tier, p.top_churn_drivers, p.top_protective_factors
               FROM customers c JOIN predictions p USING (customerid) WHERE c.customerid = ?""",
            (customer_id,)).fetchone()
    if row is None:
        raise KeyError(f"Unknown customer {customer_id}")
    d = dict(row)
    d["top_churn_drivers"] = json.loads(d["top_churn_drivers"])
    d["top_protective_factors"] = json.loads(d["top_protective_factors"])
    return d


def rule_based_recommendation(ctx: dict) -> str:
    """Deterministic fallback: map the top SHAP drivers to retention levers."""
    feats = " | ".join(d["feature"] for d in ctx["top_churn_drivers"])
    actions = []
    if "Month-to-month" in feats:
        actions.append("offer a discounted 12-month contract")
    if "OnlineSecurity = No" in feats or "TechSupport = No" in feats:
        actions.append("give a free 3-month trial of Online Security / Tech Support")
    if "Electronic check" in feats:
        actions.append("offer a bill credit for switching to automatic payment")
    if "Fiber optic" in feats:
        actions.append("run a proactive network-quality check")
    if "MonthlyCharges" in feats or "avg_spend_per_service" in feats:
        actions.append("review the plan to lower the monthly bill")
    if "tenure" in feats or "0-11" in feats:
        actions.append("make a welcome / onboarding call with a first-year loyalty perk")
    if not actions:
        actions.append("send a personalised loyalty check-in")
    prob = ctx["churn_probability"]
    return (f"{ctx['customerid']}: churn probability {prob:.0%} "
            f"(${ctx['monthlycharges']:.0f}/month). Priority actions: " + "; ".join(actions[:3]) + ".")


def recommend(customer_id: str, client=None) -> dict:
    """Return {'customerid','text','source'} where source is 'claude' or 'rules'."""
    ctx = customer_context(customer_id)
    if client is None:
        return {"customerid": customer_id, "text": rule_based_recommendation(ctx), "source": "rules"}

    profile = {k: ctx[k] for k in ("tenure", "contract", "internetservice", "onlinesecurity", "techsupport",
                                   "streamingtv", "paymentmethod", "paperlessbilling",
                                   "monthlycharges", "multiplelines", "seniorcitizen")}
    system = ("You are a retention strategist at a telecom company. You write concise, specific, "
              "business-ready recommendations for account managers. Use ONLY the retention levers provided; "
              "never invent discounts, prices or services. Do not mention SHAP, models or probabilities "
              "in technical terms - speak in plain business language.")
    user = f"""Customer profile: {json.dumps(profile)}
Churn probability: {ctx['churn_probability']:.0%}  (risk tier: {ctx['risk_tier']})
Top factors pushing this customer toward leaving (from the model's explanation): {json.dumps(ctx['top_churn_drivers'])}
Factors keeping them loyal: {json.dumps(ctx['top_protective_factors'])}

Available retention levers:
{RETENTION_LEVERS}

Write a recommendation in 2-3 sentences: (1) why this customer is at risk, (2) the one or two best actions
from the levers above and the tone to use when contacting them. No bullet points, no headings."""
    try:
        text = _llm(client, system, user)
        return {"customerid": customer_id, "text": text, "source": "claude"}
    except Exception as e:                                   # network / auth / rate limit
        return {"customerid": customer_id,
                "text": rule_based_recommendation(ctx) + f"  [LLM unavailable: {type(e).__name__}]",
                "source": "rules"}


def batch_recommendations(n: int = 25, client=None) -> pd.DataFrame:
    """Recommendations for the n highest-risk customers; saved to reports/."""
    with sqlite3.connect(DB_PATH) as conn:
        ids = pd.read_sql("SELECT customerid FROM predictions ORDER BY risk_score DESC LIMIT ?",
                          conn, params=(n,))["customerid"].tolist()
    out = pd.DataFrame([recommend(i, client) for i in ids])
    out.to_csv(REPORTS_DIR / "sample_recommendations.csv", index=False)
    return out


# =============================================================================
# 2. Ask your data: text-to-SQL with guardrails
# =============================================================================
FORBIDDEN = re.compile(
    r"\b(insert|update|delete|drop|alter|create|replace|attach|detach|pragma|vacuum|reindex|"
    r"truncate|grant|revoke|load_extension|trigger|begin|commit|rollback|savepoint|analyze)\b", re.I)
ALLOWED_TABLES = {"customers", "predictions", "customer_risk"}
MAX_ROWS = 200


def validate_sql(sql: str) -> str:
    """Return a cleaned, single, read-only SELECT statement or raise ValueError."""
    sql = re.sub(r"^```(?:sql)?|```$", "", sql.strip(), flags=re.I | re.M).strip()
    sql = sql.rstrip(";").strip()
    if not sql:
        raise ValueError("Empty query.")
    no_literals = re.sub(r"'(?:[^']|'')*'", "''", sql)                 # ignore text inside string literals
    no_literals = re.sub(r"--[^\n]*|/\*.*?\*/", " ", no_literals, flags=re.S)  # ignore comments
    if ";" in no_literals:
        raise ValueError("Only a single statement is allowed.")
    if not re.match(r"^\s*(select|with)\b", no_literals, re.I):
        raise ValueError("Only SELECT queries are allowed.")
    bad = FORBIDDEN.search(no_literals)
    if bad:
        raise ValueError(f"Keyword '{bad.group(0)}' is not allowed.")
    used = {t.lower() for t in re.findall(r"\b(?:from|join)\s+([a-zA-Z_][\w]*)", no_literals, re.I)}
    ctes = {c.lower() for c in re.findall(r"\b([a-zA-Z_]\w*)\s+as\s*\(", no_literals, re.I)}
    unknown = used - ALLOWED_TABLES - ctes
    if unknown:
        raise ValueError(f"Unknown table(s): {', '.join(sorted(unknown))}")
    return sql


def _authorizer(action, arg1, arg2, dbname, source):
    import sqlite3 as s
    ok = {s.SQLITE_SELECT, s.SQLITE_READ, s.SQLITE_FUNCTION, s.SQLITE_RECURSIVE}
    return s.SQLITE_OK if action in ok else s.SQLITE_DENY


def run_readonly(sql: str, db_path=DB_PATH, timeout_s: float = 5.0) -> tuple[str, pd.DataFrame]:
    """Validate, then execute on a read-only connection with an SQLite authorizer and a time limit.

    Defence in depth: (1) regex validation, (2) read-only file URI, (3) query_only pragma,
    (4) authorizer that only permits SELECT/READ/FUNCTION, (5) progress-handler timeout, (6) row cap.
    """
    sql = validate_sql(sql)
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        conn.execute("PRAGMA query_only = ON")
        conn.set_authorizer(_authorizer)
        deadline = time.monotonic() + timeout_s
        conn.set_progress_handler(lambda: 1 if time.monotonic() > deadline else 0, 10_000)
        cur = conn.execute(sql)
        cols = [c[0] for c in cur.description]
        rows = cur.fetchmany(MAX_ROWS)
        return sql, pd.DataFrame(rows, columns=cols)
    finally:
        conn.close()


def schema_prompt(db_path=DB_PATH) -> str:
    """Describe tables/columns plus the allowed values of categorical columns (so literals are exact)."""
    parts = []
    with sqlite3.connect(db_path) as conn:
        for table in ("customer_risk", "customers", "predictions"):
            cols = conn.execute(f"PRAGMA table_info({table})").fetchall()
            parts.append(f"{table}({', '.join(f'{c[1]} {c[2]}' for c in cols)})")
        cats = {}
        for col in ("contract", "internetservice", "paymentmethod", "techsupport", "onlinesecurity",
                    "paperlessbilling", "seniorcitizen", "risk_tier", "actually_churned"):
            vals = [r[0] for r in conn.execute(f"SELECT DISTINCT {col} FROM customer_risk")]
            cats[col] = vals
    notes = "\n".join(f"  {k}: {v}" for k, v in cats.items())
    return ("Tables / views (SQLite):\n" + "\n".join(parts) +
            "\n\nAllowed values for categorical columns of customer_risk (use these exact strings):\n" + notes +
            "\n\nNotes: customer_risk is the best table for risk questions (it joins customers with the model's "
            "churn_probability, risk_tier, annual_revenue and expected_annual_loss). actually_churned is the "
            "historical label ('Yes'/'No').")


SQL_SYSTEM = """You translate business questions into a single SQLite SELECT query.
Rules:
- Output ONLY the SQL, no explanation, no markdown fences.
- One statement, SELECT only. Never modify data.
- Use only the tables/columns in the schema. Prefer the customer_risk view for risk questions.
- Use exact category strings from the schema. Add ORDER BY and a sensible LIMIT (max 50) for 'top' questions.
- If the question cannot be answered from this schema, output exactly: CANNOT_ANSWER"""

DEMO_QUERIES = [
    (("month-to-month", "risk"),
     "SELECT customerid, tenure, internetservice, monthlycharges, ROUND(churn_probability,3) AS churn_probability "
     "FROM customer_risk WHERE contract = 'Month-to-month' ORDER BY churn_probability DESC LIMIT 20"),
    (("revenue", "risk"),
     "SELECT contract, COUNT(*) AS customers, ROUND(SUM(expected_annual_loss),0) AS expected_annual_loss "
     "FROM customer_risk GROUP BY contract ORDER BY expected_annual_loss DESC"),
    (("fiber",),
     "SELECT risk_tier, COUNT(*) AS customers, ROUND(AVG(monthlycharges),2) AS avg_monthly "
     "FROM customer_risk WHERE internetservice = 'Fiber optic' GROUP BY risk_tier"),
    (("tech support",),
     "SELECT techsupport, COUNT(*) AS customers, ROUND(100.0*AVG(actually_churned='Yes'),1) AS churn_pct "
     "FROM customer_risk WHERE internetservice <> 'No' GROUP BY techsupport"),
]


def demo_sql(question: str) -> str | None:
    q = question.lower()
    for keys, sql in DEMO_QUERIES:
        if all(k in q for k in keys):
            return sql
    return None


def ask_data(question: str, client=None) -> dict:
    """Natural-language question -> SQL -> DataFrame. Returns dict(sql, df, source, error)."""
    out = {"question": question, "sql": None, "df": None, "source": None, "error": None}
    if client is None:
        sql = demo_sql(question)
        if sql is None:
            out["error"] = ("Demo mode (no ANTHROPIC_API_KEY set): only a few example questions are "
                            "supported. Set the key to ask anything.")
            return out
        out["source"] = "demo"
    else:
        out["source"] = "claude"
        prompt = f"{schema_prompt()}\n\nQuestion: {question}"
        sql, last_err = None, None
        for attempt in range(2):                      # one self-repair attempt on SQL errors
            msg = prompt if last_err is None else (
                f"{prompt}\n\nYour previous query:\n{sql}\nfailed with: {last_err}\nReturn a corrected query.")
            sql = _llm(client, SQL_SYSTEM, msg, max_tokens=500)
            if sql.strip().upper().startswith("CANNOT_ANSWER"):
                out["error"] = "That question can't be answered from the available data."
                return out
            try:
                out["sql"], out["df"] = run_readonly(sql)
                return out
            except Exception as e:
                last_err = str(e)
        out["sql"], out["error"] = sql, f"Could not produce a valid query: {last_err}"
        return out
    try:
        out["sql"], out["df"] = run_readonly(sql)
    except Exception as e:
        out["sql"], out["error"] = sql, str(e)
    return out


if __name__ == "__main__":
    c = get_client()
    print("Claude client:", "enabled" if c else "no API key -> fallback mode")
    df = batch_recommendations(25, c)
    print(df.head(5).to_string(index=False))
