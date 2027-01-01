"""
Unit tests for the quiz helpers: bet presets, spot picking and hand narration.
"""

import json
import random

from core.drill import basic_choices, bet_choices, pick_spot, tell_story, watch_stops
from core.replay_engine import build_replay_steps, validate_decision

BLINDS = {"initial_pot": 150.0, "initial_committed": {1: 50.0, 2: 100.0}}
NAMES = {1: "SB", 2: "BB", 3: "UTG", 4: "HJ"}


def _row(hand_id, actions, players=("A", "B", "Pluribus")):
    return {
        "hand_id": hand_id,
        "actions_json": json.dumps(actions),
        "players_json": json.dumps(list(players)),
    }


def test_postflop_sizes_are_pot_fractions_and_playable():
    step = build_replay_steps(["d db 2c7d9s", "p1 cc"], initial_pot=1000.0)[1]
    choices = bet_choices(step)
    assert [c.amount for c in choices] == [330.0, 500.0, 750.0, 1000.0, 1500.0]
    assert choices[1].label == "Bet 5 BB (50%)"
    assert all(validate_decision(step, c.action, c.amount) is None for c in choices)


def test_raise_presets_skip_sizes_below_the_minimum():
    step = build_replay_steps(["d db 2c7d9s", "p1 cbr 1000", "p2 f"], initial_pot=1000.0)[2]
    # Pot after calling is 3000; 33% on top (1990) is under the 2000 minimum.
    assert [c.amount for c in bet_choices(step)] == [2500.0, 3250.0, 4000.0, 5500.0]


def test_facing_a_shove_offers_only_fold_or_call():
    step = build_replay_steps(["p1 cbr 10000", "p2 cc"], **BLINDS)[1]
    assert bet_choices(step) == []
    assert [c.label for c in basic_choices(step)] == ["Fold", "Call 99 BB (all-in)"]


def test_story_reads_naturally():
    steps = build_replay_steps(
        ["d dh p1 AsKs", "p3 f", "p4 f", "p1 cbr 300", "p2 cc", "d db Kd7c2h", "p1 cc"], **BLINDS
    )
    assert tell_story(steps, NAMES) == (
        "UTG, HJ fold · SB raises to 3 BB · BB calls 2 BB · Flop K♦ 7♣ 2♥ · SB checks"
    )


def test_pick_spot_wants_a_postflop_decision_and_fresh_hands():
    rng = random.Random(1)
    live = ["p3 f", "p1 cc", "p2 cc", "d db Kd7c2h", "p1 cc", "p2 cc"]
    all_in = ["p1 cbr 10000", "p2 cc", "d db Kd7c2h", "p1 sm AsKs"]
    rows = [_row("live", live), _row("all_in", all_in)]
    assert {pick_spot(rows, rng=rng) for _ in range(30)} == {("live", 1), ("live", 2)}
    assert pick_spot(rows, player="Pluribus", rng=rng) is None

    rows.append(_row("live2", live))
    assert {pick_spot(rows, avoid={"live"}, rng=rng)[0] for _ in range(20)} == {"live2"}
    assert pick_spot(rows, avoid={"live", "live2"}, rng=rng) is not None


def test_preflop_practice_deals_folds_and_hands_without_a_flop():
    rng = random.Random(1)
    rows = [_row("no_flop", ["p3 f", "p1 cbr 300", "p2 f"]), _row("walk", ["p3 f", "p1 f"])]
    assert pick_spot(rows, rng=rng) is None
    found = {pick_spot(rows, rng=rng, preflop=True) for _ in range(60)}
    assert found == {("no_flop", 1), ("no_flop", 2), ("no_flop", 3), ("walk", 1), ("walk", 3)}


def test_watch_stops_group_folds_but_keep_the_compared_one():
    steps = build_replay_steps(
        ["d dh p1 AsKs", "p3 f", "p4 f", "p1 cbr 300", "p2 cc", "d db 2c7d9s", "p1 cbr 300", "p2 f"],
        **BLINDS,
    )
    assert watch_stops(steps) == [3, 4, 5, 6, 7]  # the last move counts even when it is a fold
    assert watch_stops(steps, compared=2) == [2, 3, 4, 5, 6, 7]
