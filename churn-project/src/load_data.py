"""Step 1: load the raw CSV into SQLite (lower-case columns, numeric totalcharges)."""
import sqlite3

import pandas as pd

from .config import DB_PATH, RAW_CSV


def load_to_sqlite() -> pd.DataFrame:
    df = pd.read_csv(RAW_CSV)
    df.columns = [c.lower() for c in df.columns]
    # Known quirk: 11 customers with tenure 0 have a blank totalcharges string.
    df["totalcharges"] = pd.to_numeric(df["totalcharges"], errors="coerce")
    df["totalcharges"] = df["totalcharges"].fillna(0.0)   # brand-new customers: nothing billed yet
    with sqlite3.connect(DB_PATH) as conn:
        df.to_sql("customers", conn, if_exists="replace", index=False)
    return df


if __name__ == "__main__":
    d = load_to_sqlite()
    print(f"Loaded {len(d):,} rows into {DB_PATH}")
