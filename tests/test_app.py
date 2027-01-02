"""
End-to-end tests of the Streamlit quiz flow: spoilers, grading, logging and navigation.
"""

import shutil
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
    assert "Same play as Hero" in app.success[0].value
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
        # Cards turn over right after my last decision, even though BB still has to act.
        assert ("pcard back" in _page(app)) == (choice != "Check")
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


def test_feedback_gives_both_sizes_as_a_share_of_the_pot(app):
    _go(app, 13)
    _click(app, "Bet 2 BB")  # the pro bet 1.5 BB into 6 BB
    assert app.success[0].value == (
        "**Same play as Hero, close in size.** You bet 2 BB (33% of the pot). "
        "In this hand, Hero bet 1.5 BB (25% of the pot)."
    )


def test_ranges_appear_only_after_answering(app):
    assert "What they play this way" not in _page(app)
    _click(app, "Fold")
    page = _page(app)
    assert "What they play this way" in page
    assert "No similar spots" in page  # the only hand on file is the one being played


def test_bet_sizes_are_shown_next_to_mine(app, tmp_path):
    for i in range(2, 42):
        (tmp_path / "phh" / f"h{i}.phh").write_text(HAND.replace("'h1'", f"'h{i}'"), encoding="utf-8")
    index_phh_directory(tmp_path / "phh", db_path=tmp_path / "data" / "corpus_index.duckdb")
    _go(app, 13)
    _click(app, "Bet 6 BB")
    assert "small **100%** · medium **0%** · big **0%**. You bet 100%, Hero bet 25%." in _page(app)
    page = _page(app)
    assert "<td>25%</td>" in page  # the usual size
    assert "</i>100%" in page and " of 40" not in page  # enough hands for a percentage

    _go(app, 10)
    _click(app, "Raise to 2 BB")
    assert "usually to **3 BB**. You raised to 2 BB, Hero raised to 3 BB." in _page(app)

    _go(app, 18)
    _click(app, "Check")
    assert "When they" not in _page(app)  # nobody bet here


@pytest.mark.parametrize("others, expected", [(9, "9 of 9"), (10, "</i>100%")])
def test_small_rows_show_counts_instead_of_percentages(app, tmp_path, others, expected):
    for i in range(2, 2 + others):
        (tmp_path / "phh" / f"h{i}.phh").write_text(HAND.replace("'h1'", f"'h{i}'"), encoding="utf-8")
    index_phh_directory(tmp_path / "phh", db_path=tmp_path / "data" / "corpus_index.duckdb")
    _go(app, 13)
    _click(app, "Bet 6 BB")
    page = _page(app)
    assert expected in page
    assert "The hand you're playing is not counted." in page
    assert ("</i>100%" in page) == (others >= 10)


def test_watch_a_hand_from_the_table_and_come_back(app, tmp_path):
    with_river = HAND.replace("'p1 cc', 'p2 cc',\n]", "'p1 cc', 'p2 cc', 'd db 3h', 'p1 cc', 'p2 cc',\n]")
    assert with_river != HAND
    for i in range(2, 12):
        text = with_river.replace("'h1'", f"'h{i}'")
        (tmp_path / "phh" / f"h{i}.phh").write_text(text, encoding="utf-8")
    index_phh_directory(tmp_path / "phh", db_path=tmp_path / "data" / "corpus_index.duckdb")
    st.cache_data.clear()
    _go(app, 13)
    _click(app, "Bet 6 BB")
    before = (_page(app), _logged())
    assert sum(b.label.startswith("A♠ K♠ on") for b in app.button) == 8
    _click(app, "Show all 10")
    assert sum(b.label.startswith("A♠ K♠ on") for b in app.button) == 10

    app.button(key="watch_h2_13").click().run()
    assert "Watching **Hero**'s hand" in _page(app) and "CO, BTN fold" in _page(app)
    _click(app, "Jump to the move")
    assert "This is the move counted in the table." in app.info[0].value
    while "Next" in _labels(app):
        _click(app, "Next")
    assert "Hero (SB) wins the pot" in app.success[0].value
    _click(app, "Back to my hand")
    assert (_page(app), _logged()) == before
    picker = next(b for b in app.selectbox if b.label == "They held")
    assert picker.value == "Top pair" and picker.proto.set_value  # the browser is told what to show

    # Its cards were shown, so it no longer counts as a test.
    app.selectbox(key="hand_id").set_value("h2").run()
    _click(app, "Fold")
    assert _logged() == before[1]


def test_few_bets_show_their_range_and_my_row_is_never_missing(app, tmp_path):
    for i, size in ((2, 150), (3, 600)):
        text = HAND.replace("'h1'", f"'h{i}'").replace("AsKs", "QsJs")  # queen high, not top pair
        text = text.replace("'p1 cbr 150', 'p2 cbr 450', 'p1 cbr 1150', 'p2 cc'", f"'p1 cbr {size}', 'p2 cc'")
        (tmp_path / "phh" / f"h{i}.phh").write_text(text, encoding="utf-8")
    index_phh_directory(tmp_path / "phh", db_path=tmp_path / "data" / "corpus_index.duckdb")
    st.cache_data.clear()
    _go(app, 13)
    _click(app, "Bet 6 BB")
    page = _page(app)
    assert "<td>25% to 100%</td>" in page
    assert "<td>Top pair (you)</td><td>0</td>" in page and "Nobody else held this" in page


def test_hands_bet_exactly_like_mine_are_highlighted(app, tmp_path):
    for i in range(2, 44):
        text = HAND.replace("'h1'", f"'h{i}'")
        if i < 5:  # same last bettor on the flop, but without the raises
            text = text.replace("'p1 cbr 150', 'p2 cbr 450', 'p1 cbr 1150', 'p2 cc'", "'p1 cbr 150', 'p2 cc'")
            text = text.replace("AsKs", "AhKh")
        (tmp_path / "phh" / f"h{i}.phh").write_text(text, encoding="utf-8")
    index_phh_directory(tmp_path / "phh", db_path=tmp_path / "data" / "corpus_index.duckdb")
    st.cache_data.clear()
    _go(app, 18)
    _click(app, "Check")
    assert "39 of 42 hands were bet exactly like yours" in _page(app)
    assert "<mark>AKs</mark>" in _page(app)
    picker = next(b for b in app.selectbox if b.label == "They held")
    assert picker.value == "Top pair"
    starred = [b.label for b in app.button if b.label.startswith("A") and " on " in b.label and b.icon]
    assert starred and all(label.startswith("A♠") for label in starred)

    _go(app, 13)
    _click(app, "Check")
    assert "All of these were bet exactly like yours" in _page(app)
    assert "<mark>" not in _page(app)


def test_big_bets_can_be_listed_across_hands(app, tmp_path):
    for i in range(2, 44):
        text = HAND.replace("'h1'", f"'h{i}'")
        if i < 5:  # three of them bet 6, 7.5 and 9 BB into 6 BB instead of 1.5
            size = {2: 600, 3: 750, 4: 900}[i]
            text = text.replace("'p1 cbr 150', 'p2 cbr 450', 'p1 cbr 1150', 'p2 cc'", f"'p1 cbr {size}', 'p2 cc'")
        (tmp_path / "phh" / f"h{i}.phh").write_text(text, encoding="utf-8")
    index_phh_directory(tmp_path / "phh", db_path=tmp_path / "data" / "corpus_index.duckdb")
    _go(app, 13)
    _click(app, "Bet 2 BB")
    picker = next(b for b in app.selectbox if b.label == "They held")
    assert picker.options[-1] == "All big bets (3)"
    picker.set_value("big").run()
    assert not app.exception
    sizes = [b.label.rsplit(" · ")[-1] for b in app.button if b.label.startswith("A♠ K♠ on")]
    assert sizes == ["150%", "125%", "100%"]
    app.button(key="watch_h4_13").click().run()
    _click(app, "Back to my hand")
    assert next(b for b in app.selectbox if b.label == "They held").value == "big"


def test_preflop_practice_deals_folds_and_moves_on(app, tmp_path):
    no_flop = HAND.split("'p1 cbr 300'")[0].replace("'h1'", "'h2'") + "'p1 cbr 300', 'p2 f',\n]\n"
    (tmp_path / "phh" / "h2.phh").write_text(no_flop, encoding="utf-8")
    index_phh_directory(tmp_path / "phh", db_path=tmp_path / "data" / "corpus_index.duckdb")
    st.cache_data.clear()
    app.run()
    assert app.selectbox(key="hand_id").options == ["h1"]  # whole hands need a flop
    app.segmented_control(key="practice").set_value("Preflop").run()
    assert not app.exception
    assert app.selectbox(key="hand_id").options == ["h1", "h2"]

    app.selectbox(key="hand_id").set_value("h2").run()
    app.selectbox(key="hero_seat").set_value(3).run()
    _click(app, "Fold")
    assert "Same play as c" in app.success[0].value
    assert next(b for b in app.button if b.label == "Next hand").proto.type == "primary"
    assert _by_label(app.button, "See how it ended").proto.shortcut.lower() == "e"
    _click(app, "See how it ended")
    _click(app, "Next hand")
    app.selectbox(key="hand_id").set_value("h1").run()
    app.selectbox(key="hero_seat").set_value(1).run()
    _click(app, "Raise to 3 BB")
    assert _by_label(app.button, "Play the flop").proto.shortcut.lower() == "p"
    _click(app, "Play the flop")
    assert app.session_state["step_idx"] == 13

    app.segmented_control(key="practice").set_value("Whole hands").run()
    assert not app.exception and app.session_state["hand_id"] == "h1"


def test_editing_the_range_code_while_running_does_not_crash(app, tmp_path):
    """A running app must not reuse cached spots built by an older version of the code."""
    shutil.copy(ROOT / "app.py", tmp_path)
    shutil.copytree(ROOT / "core", tmp_path / "core")
    (tmp_path / "phh" / "h2.phh").write_text(HAND.replace("'h1'", "'h2'"), encoding="utf-8")
    index_phh_directory(tmp_path / "phh", db_path=tmp_path / "data" / "corpus_index.duckdb")
    script = """
import os, sys, time
from pathlib import Path
from streamlit.testing.v1 import AppTest

def answer():
    at = AppTest.from_file(str(Path("app.py").resolve()), default_timeout=60).run()
    at.selectbox(key="hero_seat").set_value(1).run()
    at.slider(key="step_slider").set_value(13).run()
    next(b for b in at.button if b.label == "Check").click().run()
    assert any("Matched on" in c.value for c in at.caption), at.exception
    assert not at.exception, at.exception

answer()
path = Path("core/ranges.py")
code = path.read_text()
new = code.replace("    hole: tuple[str, ...] = ()", "    added: int\\n    hole: tuple[str, ...] = ()")
new = new.replace("hole=tuple(holes[seat]),", "added=1, hole=tuple(holes[seat]),")
new = new.replace("board_state(list(s.board))", "(s.added, board_state(list(s.board)))")
assert new.count("added") == 3
path.write_text(new)
os.utime(path, (time.time() + 5, time.time() + 5))
for name in [m for m in sys.modules if m.startswith("core")]:
    del sys.modules[name]  # what Streamlit does when it notices an edit
answer()
"""
    result = subprocess.run(
        [sys.executable, "-c", script], cwd=tmp_path, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr[-1500:]


def test_look_back_at_earlier_answers_and_return(app):
    assert "Previous answer" not in _labels(app)
    _click(app, "Raise to 3 BB")
    assert "Previous answer" not in _labels(app)  # the only answer is already on screen
    first = app.success[0].value
    _click(app, "Continue")
    assert _by_label(app.button, "Previous answer").proto.shortcut.lower() == "b"

    _click(app, "Previous answer")
    assert app.session_state["step_idx"] == 10
    assert app.success[0].value == first
    assert "What they play this way" in _page(app)
    assert "9♣" not in _page(app)
    assert not {"Continue", "Next hand", "Previous answer"} & set(_labels(app))
    _click(app, "Return to where I was")
    assert app.session_state["step_idx"] == 13
    _click(app, "Check")
    assert [row[0] for row in _logged()] == [10, 13]  # looking back keeps the next spot fair

    _click(app, "Previous answer")  # from one answer to the one before
    assert app.session_state["step_idx"] == 10
    _click(app, "Return to where I was")
    assert app.session_state["step_idx"] == 13
    assert app.warning
    assert len(_logged()) == 2


def test_look_back_after_dealing_the_next_hand(app):
    _click(app, "Raise to 3 BB")
    _click(app, "Next hand")
    app.selectbox(key="hero_seat").set_value(2).run()
    _click(app, "Previous answer")
    assert app.session_state["hero_seat"] == 1
    _click(app, "Show all cards")
    _click(app, "Return to where I was")
    assert app.session_state["hero_seat"] == 2
    assert app.session_state["step_idx"] == 11
    _click(app, "Previous answer")
    app.selectbox(key="hero_seat").set_value(2).run()  # picking a seat ends the look back
    assert "Return to where I was" not in _labels(app)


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
    _click(app, "Fold")
    assert "You folded, Pluribus continued" in app.warning[0].value
    assert "the pro" not in _page(app)  # Pluribus is an AI, not a pro


def test_leaks_page_uses_plain_words(app):
    _click(app, "Fold")
    assert {m.label: m.value for m in app.metric}["Matched the original play"] == "0%"
    assert "PASSIVE_OVERFOLD" not in _page(app)


def test_index_script_runs_directly(tmp_path):
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "build_corpus_index.py"), "--help"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
