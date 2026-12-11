#!/usr/bin/env bash
# Rebuild everything from the raw CSV.
set -e
python -m src.load_data       # CSV -> SQLite
python -m src.sql_utils       # prints the SQL analysis
python -m src.train           # models, SHAP, predictions (~2 min)
python -m src.ai_layer        # sample recommendations
python build_notebooks.py     # executes notebooks with outputs
python -m pytest -q tests
echo "Done. Launch the dashboard with:  streamlit run app/streamlit_app.py"
