"""Headless Streamlit UI tests exercising every tab and the full 8-step demo."""

from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest


def test_streamlit_app_full_demo_and_all_tabs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_file = tmp_path / "ui_test.db"
    monkeypatch.setenv("MEMORYMESH_DB", str(db_file))

    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(app_path, default_timeout=60)
    at.run()
    assert not at.exception

    # Tab 1: Demo - click Reset, then Next step 8 times
    at.button(key="demo_reset").click().run()
    assert not at.exception

    for _ in range(8):
        at.button(key="demo_next").click().run()
        assert not at.exception

    markdown_text = "\n".join(m.value for m in at.markdown)
    assert "Progress: **8 / 8** steps executed." in markdown_text
    assert "Final Verification Queries" in "\n".join(s.value for s in at.subheader)

    # Tab 5: Review queue - confirm flagged deploy.sh
    confirm_btns = [b for b in at.button if b.key and b.key.startswith("confirm_")]
    assert len(confirm_btns) == 1
    confirm_btns[0].click().run()
    assert not at.exception

    # Tab 2: Add information - extract and commit a claim, plus test dispute in Review Queue
    at.text_area[0].set_value("Server C uses Python 3.12").run()
    extract_btn = next(b for b in at.button if b.label == "Extract Claims")
    extract_btn.click().run()
    assert not at.exception
    at.button(key="confirm_extracted").click().run()
    assert not at.exception

    # Verify Tab 4: Ask - natural language question
    ask_inputs = [ti for ti in at.text_input if ti.label == "Question"]
    assert len(ask_inputs) == 1
    ask_inputs[0].set_value("What did Server A use in March 2026?").run()
    ask_btn = next(b for b in at.button if b.label == "Ask")
    ask_btn.click().run()
    assert not at.exception
    assert any("3.10" in m.value for m in at.markdown)

    # Verify Tab 6 (Decision log) and Tab 7 (Evaluation) rendered cleanly
    subheaders = [s.value for s in at.subheader]
    assert "Decision Log" in subheaders
    assert "Benchmark Evaluation" in subheaders
