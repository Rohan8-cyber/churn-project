from streamlit.testing.v1 import AppTest


def test_app_runs_without_exceptions():
    at = AppTest.from_file("../app/streamlit_app.py", default_timeout=60).run()
    assert not at.exception
    assert len(at.tabs) == 5 and len(at.metric) >= 8
    # exercise the "Ask your data" demo path and the recommendation button
    at.session_state["q"] = "Which customers on month-to-month contracts are most at risk?"
    at.run()
    assert not at.exception
    at.button[[b.label for b in at.button].index("Generate retention recommendation")].click().run()
    assert not at.exception and any("Priority actions" in s.value for s in at.success)
