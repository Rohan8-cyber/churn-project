"""Run the named queries stored in sql/*.sql (used by the notebook and README)."""
import re
import sqlite3
from pathlib import Path

import pandas as pd

from .config import DB_PATH, ROOT


def load_named_queries(path: Path = ROOT / "sql" / "01_churn_analysis.sql") -> dict:
    text = path.read_text()
    parts = re.split(r"^-- name:\s*(\w+)\s*$", text, flags=re.M)
    return {name: sql.strip().rstrip(";") for name, sql in zip(parts[1::2], parts[2::2])}


def run_named(name: str) -> pd.DataFrame:
    with sqlite3.connect(DB_PATH) as conn:
        return pd.read_sql(load_named_queries()[name], conn)


if __name__ == "__main__":
    for q in load_named_queries():
        print(f"\n=== {q} ===")
        print(run_named(q).to_string(index=False))
