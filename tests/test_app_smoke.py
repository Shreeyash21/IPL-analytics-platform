from streamlit.testing.v1 import AppTest


def test_streamlit_app_renders_primary_tabs():
    app = AppTest.from_file("app.py", default_timeout=60)
    app.run(timeout=90)

    assert len(app.exception) == 0
    assert [tab.label for tab in app.tabs] == [
        "Command Center",
        "Live Predictor",
        "Dream11 Lab",
        "Visual Lab",
        "Commentary + Chat",
        "Strategy Lab",
    ]
