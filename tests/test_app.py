"""
End-to-end tests of the Streamlit quiz flow: spoilers, grading, logging and navigation.
"""

import subprocess
import sys
from pathlib import Path

import duckdb
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from core.phh_indexer import index_phh_directory

ROOT = Path(__file__).resolve().parent.parent

# Hero is p1. Steps: 0-5 deals, 6-9 folds, 10 hero raises, 11 p2 calls, 12 flop,
# 13 hero bets 1.5 BB, 14 p2 raises to 4.5, 15 hero raises to 11.5, 16 p2 calls,
# 17 turn, 18 hero checks, 19 p2 checks.
HAND = """variant = 'NT'
hand = 'h1'
players = ['Hero', 'Pluribus', 'c', 'd', 'e', 'f']
actions = [
  'd dh p1 AsKs', 'd dh p2 9c8c', 'd dh p3 2c3d', 'd dh p4 2d3h', 'd dh p5 2h3s', 'd dh p6 2s4c',
  'p3 f', 'p4 f', 'p5 f', 'p6 f', 'p1 cbr 300', 'p2 cc',
  'd db Kd7c2h', 'p1 cbr 150', 'p2 cbr 450', 'p1 cbr 1150', 'p2 cc',
  'd db 5h', 'p1 cc', 'p2 cc',
]
"""


@pytest.fixture
def app(tmp_path, monkeypatch):
    (tmp_path / "phh").mkdir()
    (tmp_path / "phh" / "h1.phh").write_text(HAND, encoding="utf-8")
    index_phh_directory(tmp_path / "phh", db_path=tmp_path / "data" / "corpus_index.duckdb")
    monkeypatch.chdir(tmp_path)
    st.cache_data.clear()
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert not at.exception
    at.selectbox(key="hero_seat").set_value(1).run()  # the first deal picks a random seat
    return at


def _by_label(elements, text):
    return next(e for e in elements if text in e.label)


def _labels(at):
    return [b.label for b in at.button]


def _click(at, text):
    _by_label(at.button, text).click().run()
    assert not at.exception


def _go(at, step):
    at.slider(key="step_slider").set_value(step).run()
    assert not at.exception
    assert at.session_state["step_idx"] == step


def _page(at):
    """Everything readable on the page, including the table markup."""
    parts = [e.value for e in (*at.markdown, *at.caption, *at.success, *at.warning, *at.error)]
    return "\n".join(parts + [e.proto.body for e in at.get("html")])


def _logged():
    if not Path("data/user_progress.duckdb").exists():
        return []
    con = duckdb.connect("data/user_progress.duckdb", read_only=True)
    try:
        return con.execute(
            "SELECT step_index, user_action, divergence_label, snap_back_mode "
            "FROM decision_logs ORDER BY id"
        ).fetchall()
    finally:
        con.close()


def test_opens_on_my_first_decision_with_nothing_given_away(app):
    assert app.session_state["step_idx"] == 10
    page = _page(app)
    assert "Single-raised" not in page
    assert "players saw the flop" not in page
    assert "raised to" not in page
    assert _labels(app)[:3] == ["Fold", "Call 0.5 BB", "All-in 100 BB"]


def test_opponent_cards_are_not_shown_while_dealing(app):
    _go(app, 1)
    assert "9c8c" not in _page(app)
    _go(app, 0)
    assert "AsKs" in _page(app)


def test_one_click_grades_and_continue_jumps_to_my_next_decision(app):
    _click(app, "Raise to 3 BB")
    assert "Same play as the pro" in app.success[0].value
    assert app.session_state["step_idx"] == 10

    _click(app, "Continue")
    assert app.session_state["step_idx"] == 13
    page = _page(app)
    assert "BB calls 2 BB" in page and "Flop K♦ 7♣ 2♥" in page
    assert "Single-raised pot" in page
    assert not app.success and not app.warning


def test_play_a_whole_hand_then_deal_the_next(app):
    for choice in ("Raise to 3 BB", "Bet 2 BB", "Raise to 12 BB", "Check"):
        _click(app, choice)
        assert not app.error
        _click(app, "See how it ended" if choice == "Check" else "Continue")
    assert app.session_state["step_idx"] == 19
    assert _page(app).count("pcard back") == 0  # everyone's cards are up
    assert len(_logged()) == 4
    assert "This session:" in _page(app)

    _click(app, "Next hand")
    assert app.session_state["step_idx"] == {1: 10, 2: 11}[app.session_state["hero_seat"]]
    assert app.session_state["feedback"] is None


def test_custom_size_matches_the_pros_raise_total(app):
    _go(app, 15)
    app.number_input(key="custom_bb").set_value(11.5).run()
    app.button(key="act_CUSTOM").click().run()
    assert _logged() == [(15, "RAISE", "EXACT_MATCH", "none")]


def test_no_decision_buttons_when_it_is_not_my_turn(app):
    for step in (0, 12, 14):
        _go(app, step)
        assert not {"Fold", "Check"} & set(_labels(app))
        assert "Go to my next decision" in _labels(app)


def test_retry_after_seeing_the_answer_is_not_logged(app):
    _click(app, "Fold")
    _go(app, 9)
    _go(app, 10)
    assert not app.warning  # the old grade must not linger as a spoiler
    _click(app, "Raise to 3 BB")
    assert "not counted" in app.success[0].value
    assert len(_logged()) == 1

    # Peeking past a spot and coming back does not count either.
    _go(app, 16)
    _go(app, 15)
    _click(app, "Fold")
    assert len(_logged()) == 1


def test_opening_the_full_hand_means_not_logged(app):
    app.toggle[0].set_value(True).run()
    _click(app, "Raise to 3 BB")
    assert _logged() == []


def test_show_all_cards_is_recorded_and_ends_the_test(app):
    _click(app, "Fold")
    assert "pcard back" in _page(app)
    _click(app, "Show all cards")
    assert "pcard back" not in _page(app)
    assert _logged()[0][3] == "reveal_hand"

    _click(app, "Continue")
    assert "pcard back" in _page(app)
    _click(app, "Check")  # villain's cards are known by now
    assert len(_logged()) == 1


def test_slider_keeps_every_move(app):
    for step in (5, 12, 14, 16):
        _go(app, step)
    _click(app, "Forward")
    assert app.session_state["step_idx"] == 17
    assert app.slider(key="step_slider").value == 17


def test_flop_search_accepts_real_cards_in_any_order(app):
    search = _by_label(app.text_input, "Exact flop")
    for text in ("Kd7c2h", "2h Kd 7c", "Ks7h2d", "ks7h"):
        search.set_value(text).run()
        assert app.selectbox(key="hand_id").options == ["h1"], text
    search.set_value("AsAhAd").run()
    assert "No hands match" in app.info[0].value


def test_play_as_pluribus_puts_me_in_its_seat(app):
    _by_label(app.selectbox, "Play as").set_value("Only Pluribus (the AI)").run()
    assert not app.exception
    assert app.session_state["hero_seat"] == 2
    assert app.session_state["step_idx"] == 11
    assert "**Pluribus**" in _page(app)


def test_leaks_page_uses_plain_words(app):
    _click(app, "Fold")
    assert {m.label: m.value for m in app.metric}["Matched the pro"] == "0%"
    assert "PASSIVE_OVERFOLD" not in _page(app)


def test_index_script_runs_directly(tmp_path):
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "build_corpus_index.py"), "--help"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
