"""
Unit tests for hand strength, spot description and finding similar spots.
"""

import json
from dataclasses import replace

import pytest

from core.ranges import (
    MIN_SAMPLE_POSTFLOP,
    MIN_SIZES,
    bet_sizes,
    board_state,
    describe_spots,
    grid_hands,
    hand_strength,
    similar_spots,
    size_split,
    split_cards,
    starting_hand,
    winning_seats,
)
from core.replay_engine import build_replay_steps, share_of_pot

POSITIONS = {1: "SB", 2: "BB", 3: "BTN"}


@pytest.mark.parametrize(
    "hole, board, expected",
    [
        ("9hKd", "9c5hAs4c", "Weaker pair"),
        ("AhKd", "9c5hAs", "Top pair"),
        ("QhQd", "9c5h2s", "Overpair"),
        ("9h5d", "9c5sAs", "Two pair"),
        ("5d5c", "9c5sAs", "Set or trips"),
        ("9h2d", "9c9sAs", "Set or trips"),
        ("KhQd", "9c9sAs", "Nothing"),  # the pair belongs to the board
        ("9hAd", "9c9sAs", "Full house or better"),
        ("Ah2d", "3c4s5s", "Straight"),
        ("5d8d", "7c8c6cJc4c", "Weaker pair"),  # the flush on the board beats the straight
        ("7h7d", "7s4cJc4d", "Full house or better"),
        ("6h9h", "KsTh5hJh", "Flush"),
        ("6h9h", "Ks7h5h8h", "Full house or better"),
        ("2h2d", "TcJsQsKdAc", "Weaker pair"),  # the straight belongs to the board
        ("QdJc", "9cTh8h6d7d", "Straight"),  # beats the straight on the board
        ("AhKh", "2h7h9c", "Strong draw"),
        ("JdTc", "9c8s2h", "Strong draw"),
        ("JdTc", "8s7h2h", "Gutshot"),
        ("JdTc", "9c8s2h3d4c", "Nothing"),  # a missed draw is nothing on the river
        ("Ad8c", "Ks7h2h", "Ace high"),
    ],
)
def test_hand_strength(hole, board, expected):
    assert hand_strength(split_cards(hole), split_cards(board)) == expected


def test_starting_hands_and_grid():
    assert starting_hand(["9h", "Kd"]) == "K9o"
    assert starting_hand(["Ks", "9s"]) == "K9s"
    assert starting_hand(["9h", "9d"]) == "99"
    grid = grid_hands()
    assert (grid[0][0], grid[0][1], grid[1][0]) == ("AA", "AKs", "AKo")
    assert len({h for row in grid for h in row}) == 169


def _spots():
    actions = [
        "d dh p1 AsKs", "d dh p2 9c8c", "d dh p3 2c2d",
        "p3 cbr 250", "p1 f", "p2 cc", "d db 9d5hAc", "p2 cc", "p3 cbr 200", "p2 cc",
    ]
    hand = {
        "hand_id": "h1", "players_json": json.dumps(["A", "B", "C"]), "pot_type": "SRP",
        "flop_bucket": "ace_high|rainbow|unpaired|disconnected",
        "hole_cards_json": json.dumps({"1": ["As", "Ks"], "2": ["9c", "8c"], "3": ["2c", "2d"]}),
    }
    steps = build_replay_steps(
        actions, initial_pot=150.0, initial_committed={1: 50.0, 2: 100.0}
    )
    return describe_spots(hand, steps, POSITIONS)


def test_describe_spots():
    open_, fold, call, check, bet, call_flop = _spots()
    assert (open_.position, open_.raises, open_.action) == ("BTN", 0, "RAISE")
    assert (fold.raises, fold.opener, fold.action) == (1, "BTN", "FOLD")
    assert not call.entered  # posting the blind is not a choice
    assert (check.in_position, check.raiser, check.strength) == (False, False, "Weaker pair")
    assert (bet.in_position, bet.raiser, bet.heads_up) == (True, True, True)
    assert (call_flop.raises, call_flop.action) == (1, "CALL")


@pytest.mark.parametrize(
    "a, b, board, winners",
    [
        ("KsKc", "AdAc", "Kh4d5c9cAh", [2]),
        ("7c7d", "KhKc", "4c2s7hJs2h", [1]),
        ("Ah2d", "6c7d", "3c4s5sKdQd", [2]),  # seven-high straight beats the wheel
        ("2c3c", "AdKd", "AsKsQsJsTs", [1, 2]),
        ("AhQd", "AcJd", "As8d5c3h2c", [1]),  # kicker
    ],
)
def test_winning_seats(a, b, board, winners):
    assert winning_seats({1: split_cards(a), 2: split_cards(b)}, split_cards(board)) == winners


def test_bet_sizes():
    open_, fold, call, check, bet, call_flop = _spots()
    assert open_.size == 250  # preflop: the total, in chips
    assert bet.size == pytest.approx(200 / 550)  # postflop: share of the pot
    assert [s.size for s in (fold, call, check, call_flop)] == [None] * 4

    sized = [replace(bet, size=x) for x in (1.0, 0.4, 0.8, 0.81, 0.41)]
    assert bet_sizes([*sized, check]) == [0.4, 0.41, 0.8, 0.81, 1.0]
    assert bet_sizes(sized[: MIN_SIZES - 1]) == []
    assert size_split(bet_sizes(sized)) == (0.2, 0.4, 0.4)


def test_a_raise_is_sized_on_top_of_the_call():
    steps = build_replay_steps(
        ["d dh p1 AsKs", "d dh p2 9c8c", "p1 cc", "p2 cc", "d db 9d5hAc", "p1 cbr 100", "p2 cbr 400"],
        initial_pot=150.0, initial_committed={1: 50.0, 2: 100.0},
    )
    assert share_of_pot(steps[-1], 400) == pytest.approx(300 / 400)  # 300 more into 200 + 100 + 100


def test_similar_spots_widen_only_when_needed_and_skip_the_same_hand():
    bet = _spots()[4]
    same_type = [replace(bet, hand_id=f"a{i}") for i in range(MIN_SAMPLE_POSTFLOP)]
    other_flop = [
        replace(bet, hand_id=f"b{i}", flop_type="low|rainbow|unpaired|connected")
        for i in range(MIN_SAMPLE_POSTFLOP)
    ]
    out_of_position = [replace(bet, hand_id="c", in_position=False)]
    pool = [bet, *same_type, *other_flop, *out_of_position]

    found, how = similar_spots(bet, pool)
    assert len(found) == MIN_SAMPLE_POSTFLOP and "same flop type" in how
    assert bet not in found

    found, how = similar_spots(bet, pool[2:])  # one short of enough on the same flop type
    assert len(found) == 2 * MIN_SAMPLE_POSTFLOP - 1 and how == "same situation, board equally paired and suited"


def test_turn_card_must_match_too():
    """A paired or flush-heavy turn plays differently, even from the same flop."""
    assert board_state(split_cards("KcTs2s7s")) == (False, 3)
    assert board_state(split_cards("7s4cJc4d")) == (True, 2)
    assert board_state(split_cards("KcTs2h")) == board_state(split_cards("KcTs2s"))

    mine = replace(_spots()[4], street="TURN", board=tuple(split_cards("KcTs2s7s")))
    good = [replace(mine, hand_id=f"g{i}") for i in range(MIN_SAMPLE_POSTFLOP)]
    paired = [
        replace(mine, hand_id=f"p{i}", board=tuple(split_cards("KcTs2sTd"))) for i in range(99)
    ]
    found, _ = similar_spots(mine, [*paired, *good])
    assert found == good
