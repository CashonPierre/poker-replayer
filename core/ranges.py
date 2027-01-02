"""
Which hands were played which way in similar spots: preflop by starting hand, postflop by hand strength.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from itertools import combinations
from typing import Any, Iterable

from core.flop_tagger import RANK_ORDER, RANK_TO_VAL
from core.replay_engine import AGGRESSIVE_ACTIONS, DECISION_ACTIONS, ReplayStep, share_of_pot

# Strongest first; this is also the display order.
STRENGTHS = (
    "Full house or better",
    "Flush",
    "Straight",
    "Set or trips",
    "Two pair",
    "Overpair",
    "Top pair",
    "Weaker pair",
    "Strong draw",
    "Gutshot",
    "Ace high",
    "Nothing",
)
MIN_SAMPLE_PREFLOP = 150
MIN_SAMPLE_POSTFLOP = 40
MIN_SIZES = 5  # fewer bets than this say nothing about the usual size
SMALL_BET, BIG_BET = 0.4, 0.8  # share of the pot: small up to 40%, big above 80%


def split_cards(text: str) -> list[str]:
    text = text.replace(" ", "")
    return [text[i : i + 2] for i in range(0, len(text), 2)]


def starting_hand(cards: Iterable[str]) -> str:
    """['Kd', '9h'] -> 'K9o'."""
    a, b = sorted(cards, key=lambda c: RANK_TO_VAL[c[0]], reverse=True)
    if a[0] == b[0]:
        return a[0] + b[0]
    return a[0] + b[0] + ("s" if a[1] == b[1] else "o")


def _best_straight(ranks: set[int]) -> int:
    """Lowest card of the best straight, or 0 if there is none."""
    ranks = ranks | {1} if 14 in ranks else ranks
    return max((low for low in range(1, 11) if all(low + i in ranks for i in range(5))), default=0)


def hand_strength(hole: list[str], board: list[str]) -> str:
    """
    Describe what the hole cards make on this board. Hands made by the board alone do not
    count as the player's: a pair on the board is not "a pair" for everyone.
    """
    hole_ranks = [RANK_TO_VAL[c[0]] for c in hole]
    board_ranks = [RANK_TO_VAL[c[0]] for c in board]
    counts = Counter(hole_ranks + board_ranks)
    board_counts = Counter(board_ranks)
    suits = Counter(c[1] for c in hole + board)
    hole_suits = {c[1] for c in hole}

    flush = any(n >= 5 and s in hole_suits for s, n in suits.items())
    straight = _best_straight(set(counts)) > _best_straight(set(board_ranks))
    own = {r: counts[r] for r in hole_ranks}
    quads = any(n == 4 for n in own.values())
    trips = [r for r, n in counts.items() if n >= 3]
    pairs = [r for r, n in counts.items() if n >= 2]
    full_house = bool(trips) and len(pairs) >= 2 and any(n >= 2 for n in own.values())
    straight_flush = any(
        _best_straight({RANK_TO_VAL[c[0]] for c in hole + board if c[1] == s})
        > _best_straight({RANK_TO_VAL[c[0]] for c in board if c[1] == s})
        for s in hole_suits
    )
    if quads or full_house or straight_flush:
        return "Full house or better"
    if flush:
        return "Flush"
    board_flush = max(Counter(c[1] for c in board).values()) == 5
    if straight and not board_flush:  # a flush on the board beats it
        return "Straight"
    if any(n == 3 for n in own.values()):
        return "Set or trips"

    top = max(board_ranks)
    paired = [r for r in own if board_counts[r]]
    if len(paired) == 2:
        return "Two pair"
    if hole_ranks[0] == hole_ranks[1]:
        return "Overpair" if hole_ranks[0] > top else "Weaker pair"
    if paired:
        return "Top pair" if paired[0] == top else "Weaker pair"

    if len(board) < 5:
        outs = [
            r
            for r in range(2, 15)
            if _best_straight(set(counts) | {r}) > _best_straight(set(board_ranks) | {r})
        ]
        if any(n == 4 and s in hole_suits for s, n in suits.items()) or len(outs) >= 2:
            return "Strong draw"
        if outs:
            return "Gutshot"
    return "Ace high" if 14 in hole_ranks else "Nothing"


def _hand_rank(five: Iterable[str]) -> tuple[int, list[int]]:
    """Rank of a five-card hand; the higher tuple wins."""
    five = list(five)
    counts = Counter(RANK_TO_VAL[c[0]] for c in five)
    ranks = sorted(counts, key=lambda r: (counts[r], r), reverse=True)
    shape = sorted(counts.values(), reverse=True)
    flush = len({c[1] for c in five}) == 1
    top = 0
    if len(ranks) == 5:
        if ranks[0] - ranks[4] == 4:
            top = ranks[0]
        elif ranks[:2] == [RANK_TO_VAL["A"], RANK_TO_VAL["5"]]:
            top = ranks[1]  # A-2-3-4-5
    if top:
        return (8 if flush else 4), [top]
    if flush:
        return 5, ranks
    order = {(4, 1): 7, (3, 2): 6, (3, 1, 1): 3, (2, 2, 1): 2, (2, 1, 1, 1): 1}
    return order.get(tuple(shape), 0), ranks


def winning_seats(holes: dict[int, list[str]], board: list[str]) -> list[int]:
    """Seats with the best hand at showdown; more than one means a split pot."""
    best = {
        seat: max(_hand_rank(five) for five in combinations([*hole, *board], 5))
        for seat, hole in holes.items()
    }
    return [seat for seat, rank in best.items() if rank == max(best.values())]


def board_state(board: list[str]) -> tuple[bool, int]:
    """
    What the whole board, not just the flop, makes possible: whether it is paired, and how
    many cards of one suit it has (2 or fewer count the same, as no flush is possible).
    """
    ranks = {c[0] for c in board}
    suited = max(Counter(c[1] for c in board).values(), default=0)
    return len(ranks) < len(board), max(suited, 2)


@dataclass(frozen=True)
class Spot:
    """One decision, described by everything used to find similar ones."""

    hand_id: str
    step_index: int
    player: str
    cards: str
    strength: str  # empty preflop
    action: str  # RAISE (any bet or raise), CALL (or check), FOLD
    street: str
    position: str
    raises: int  # preflop: raises so far; postflop: bets and raises on this street, 2 = two or more
    opener: str  # preflop: position of the last raiser
    entered: bool  # preflop: already put money in by choice
    limped: bool  # preflop: someone limped in front
    pot_type: str
    raiser: bool  # made the last preflop raise
    in_position: bool
    heads_up: bool
    flop_type: str
    hole: tuple[str, ...] = ()
    board: tuple[str, ...] = ()
    # Every move after the flop up to this decision, one entry per street. Each move is who
    # ("m" this player, "t" someone else) and what (x check, b bet or raise, c call, f fold).
    path: tuple[str, ...] = ()
    size: float | None = None  # bets and raises: preflop total in chips, postflop share of the pot

    @property
    def line(self) -> tuple[str, ...]:
        """Who made the last bet on each earlier street: "m", "t", or "" when it was checked through."""
        return tuple(
            "" if "b" not in street else street[street.rindex("b") - 1] for street in self.path[:-1]
        )

    @property
    def high_card(self) -> str:
        return self.flop_type.split("|")[0]


def describe_spots(
    hand: dict[str, Any], steps: list[ReplayStep], positions: dict[int, str]
) -> list[Spot]:
    """Every decision in a hand as a Spot."""
    players = json.loads(hand["players_json"])
    holes = {int(k): v for k, v in json.loads(hand["hole_cards_json"]).items()}
    live = set(range(1, len(players) + 1))
    board: list[str] = []
    spots: list[Spot] = []
    raises, opener, last_raiser = 0, "", None
    entered: set[int] = set()
    limped = False
    moves: list[list[tuple[int, str]]] = []  # (seat, move), one list per postflop street

    for s in steps:
        if s.action_type == "DEAL_BOARD":
            board += split_cards(s.raw_action.removeprefix("d db "))
            raises = 0
            moves.append([])
            continue
        if s.action_type not in DECISION_ACTIONS:
            continue
        seat = s.actor_seat
        preflop = s.street == "PREFLOP"
        aggressive = s.action_type in AGGRESSIVE_ACTIONS
        if len(holes.get(seat, [])) == 2:
            spots.append(
                Spot(
                    hand_id=hand["hand_id"],
                    step_index=s.index,
                    player=players[seat - 1],
                    cards=starting_hand(holes[seat]),
                    strength="" if preflop else hand_strength(holes[seat], board),
                    action="RAISE" if aggressive else "FOLD" if s.action_type == "FOLD" else "CALL",
                    street=s.street,
                    position=positions.get(seat, ""),
                    raises=raises if preflop else min(raises, 2),
                    opener=opener if preflop else "",
                    entered=seat in entered and preflop,
                    limped=limped and preflop and raises == 0,
                    pot_type="" if preflop else hand["pot_type"],
                    raiser=not preflop and seat == last_raiser,
                    in_position=not preflop and seat == max(live),
                    heads_up=not preflop and len(live) == 2,
                    flop_type="" if preflop else hand["flop_bucket"],
                    hole=tuple(holes[seat]),
                    board=tuple(board),
                    path=tuple(
                        "".join(("m" if who == seat else "t") + what for who, what in street)
                        for street in moves
                    ),
                    size=None if not aggressive else s.amount if preflop else share_of_pot(s, s.amount),
                )
            )
        if not preflop:
            facing_bet = s.facing > s.committed
            what = "b" if aggressive else "f" if s.action_type == "FOLD" else "c" if facing_bet else "x"
            moves[-1].append((seat, what))
        if s.action_type == "FOLD":
            live.discard(seat)
        elif aggressive:
            raises += 1
            if preflop:
                opener, last_raiser = positions.get(seat, ""), seat
                entered.add(seat)
        elif s.action_type == "CALL" and preflop:
            limped = limped or raises == 0
            entered.add(seat)
    return spots


def _levels(spot: Spot) -> list[tuple[str, Any]]:
    """Ways to define "similar", closest first, each with a plain description."""
    if spot.street == "PREFLOP":
        base = lambda s: (s.street, s.position, s.raises, s.entered, s.limped)  # noqa: E731
        levels = [("same position and situation", base)]
        if spot.opener:
            levels.insert(
                0,
                ("same position, against a raise from the same seat", lambda s: (*base(s), s.opener)),
            )
        return levels

    core = lambda s: (s.street, s.raises, s.in_position, s.heads_up)  # noqa: E731
    base = lambda s: (*core(s), s.pot_type, s.raiser)  # noqa: E731
    board = lambda s: board_state(list(s.board))  # noqa: E731
    any_board = [
        ("same situation, board equally paired and suited", lambda s: (*base(s), board(s))),
        (
            "same street and position, board equally paired and suited, any pot",
            lambda s: (*core(s), board(s)),
        ),
        ("same street and position only, any board", core),
    ]
    if spot.street == "FLOP":
        return [
            ("same situation, same flop type", lambda s: (*base(s), s.flop_type, board(s))),
            (
                "same situation, similar high card, board equally paired and suited",
                lambda s: (*base(s), s.high_card, board(s)),
            ),
            *any_board,
        ]
    # How the hand was bet so far says more about what everyone holds than the exact board does,
    # so the board is loosened first and the betting is given up last.
    bet = "same situation, same betting on earlier streets"
    return [
        (
            f"{bet}, same flop type and a similar board since",
            lambda s: (*base(s), s.line, s.flop_type, board(s)),
        ),
        (
            f"{bet}, similar high card, board equally paired and suited",
            lambda s: (*base(s), s.line, s.high_card, board(s)),
        ),
        (f"{bet}, board equally paired and suited", lambda s: (*base(s), s.line, board(s))),
        (f"{bet}, any board", lambda s: (*base(s), s.line)),
        (
            "same street and position, same betting on earlier streets, any pot, any board",
            lambda s: (*core(s), s.line),
        ),
        *((f"{text} (earlier betting may differ)", key) for text, key in any_board),
    ]


def same_betting(a: Spot, b: Spot) -> bool:
    """Same pot type and roles, and the same moves after the flop. Bet sizes may differ."""
    key = lambda s: (s.path, s.pot_type, s.raiser, s.in_position, s.heads_up)  # noqa: E731
    return key(a) == key(b)


def similar_spots(spot: Spot, pool: Iterable[Spot]) -> tuple[list[Spot], str]:
    """
    The closest definition of "similar" that still has enough examples, and its description.
    The hand being played is left out so it cannot confirm itself.
    """
    pool = [s for s in pool if s.street == spot.street and s.hand_id != spot.hand_id]
    needed = MIN_SAMPLE_PREFLOP if spot.street == "PREFLOP" else MIN_SAMPLE_POSTFLOP
    found: list[Spot] = []
    description = ""
    for description, key in _levels(spot):
        wanted = key(spot)
        found = [s for s in pool if key(s) == wanted]
        if len(found) >= needed:
            break
    return found, description


def bet_sizes(spots: Iterable[Spot]) -> list[float]:
    """Sizes of the bets and raises among `spots`, or nothing when too few to say what is usual."""
    sizes = sorted(s.size for s in spots if s.size is not None)
    return sizes if len(sizes) >= MIN_SIZES else []


def size_split(sizes: list[float]) -> tuple[float, float, float]:
    """Shares of postflop bets that are small, medium and big."""
    small = sum(x <= SMALL_BET for x in sizes)
    big = sum(x > BIG_BET for x in sizes)
    n = len(sizes)
    return small / n, (n - small - big) / n, big / n


def grid_hands() -> list[list[str]]:
    """The usual 13x13 chart: pairs on the diagonal, suited above it, offsuit below."""
    ranks = RANK_ORDER[::-1]
    return [
        [
            a + b if i == j else (a + b + "s" if i < j else b + a + "o")
            for j, b in enumerate(ranks)
        ]
        for i, a in enumerate(ranks)
    ]
