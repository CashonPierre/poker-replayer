"""
Helpers for the quiz screen: choosing spots, suggesting bet sizes, and describing play in plain words.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any, Iterable

from core.replay_engine import (
    AGGRESSIVE_ACTIONS,
    DECISION_ACTIONS,
    ReplayStep,
    legal_actions,
    parse_actions_json,
    share_of_pot,
)

SUIT_GLYPHS = {"s": "♠", "h": "♥", "d": "♦", "c": "♣"}
POSTFLOP_SIZES = (0.33, 0.5, 0.75, 1.0, 1.5)
OPEN_SIZES_BB = (2.0, 2.5, 3.0, 4.0)
RERAISE_MULTIPLES = (2.5, 3.0, 4.0)

LABEL_TEXT = {
    "EXACT_MATCH": "Same play as {who}",
    "SIZING_DIFF_UNDERSIZED": "Right idea, but smaller than {who}",
    "SIZING_DIFF_OVERSIZED": "Right idea, but bigger than {who}",
    "PASSIVE_MISSED_AGGRESSION": "{who} was more aggressive",
    "PASSIVE_OVERFOLD": "You folded, {who} continued",
    "LOOSE_STATION": "You continued, {who} folded",
    "AGGRESSIVE_OVERBLUFF_OR_THIN": "You were more aggressive than {who}",
    "PASSIVE_DIFF": "Different from {who}",
}


@dataclass(frozen=True)
class Choice:
    """One button the hero can press. `amount` is the street total in chips."""

    label: str
    action: str
    amount: float = 0.0


def label_text(label: str, who: str = "the original player") -> str:
    """Plain words for a grade, naming the player whose hand is being replayed."""
    text = LABEL_TEXT.get(label, label).format(who=who)
    return text[0].upper() + text[1:]


def fmt_bb(chips: float, bb_size: float = 100.0) -> str:
    return f"{chips / bb_size:.2f}".rstrip("0").rstrip(".") + " BB"


def bet_choices(step: ReplayStep, bb_size: float = 100.0) -> list[Choice]:
    """Ready-made bet or raise sizes that are legal at `step`, smallest first."""
    action = next((a for a in legal_actions(step) if a in ("BET", "RAISE")), None)
    if action is None:
        return []

    if step.street != "PREFLOP":
        pot_after_call = step.pot_before + step.facing - step.committed
        sizes = [(f"{f:.0%}", step.facing + f * pot_after_call) for f in POSTFLOP_SIZES]
    elif step.facing <= bb_size:
        sizes = [("", x * bb_size) for x in OPEN_SIZES_BB]
    else:
        sizes = [(f"{m:g}x", m * step.facing) for m in RERAISE_MULTIPLES]

    verb = "Bet" if action == "BET" else "Raise to"
    choices: list[Choice] = []
    for name, total in sizes:
        total = float(round(total / 10) * 10)  # nearest 0.1 BB
        if step.min_raise_to <= total < step.all_in_total:
            hint = f" ({name})" if name else ""
            choices.append(Choice(f"{verb} {fmt_bb(total, bb_size)}{hint}", action, total))
    return choices


def basic_choices(step: ReplayStep, bb_size: float = 100.0) -> list[Choice]:
    """Fold / check / call at `step`."""
    legal = legal_actions(step)
    if "CHECK" in legal:
        return [Choice("Check", "CHECK")]
    price = min(step.facing - step.committed, step.stack_before)
    all_in = " (all-in)" if step.all_in_total <= step.facing else ""
    return [Choice("Fold", "FOLD"), Choice(f"Call {fmt_bb(price, bb_size)}{all_in}", "CALL")]


def past_tense(action: str, amount: float = 0.0, bb_size: float = 100.0) -> str:
    size = fmt_bb(amount, bb_size)
    return {
        "FOLD": "folded",
        "CHECK": "checked",
        "CALL": "called",
        "BET": f"bet {size}",
        "RAISE": f"raised to {size}",
        "ALL_IN": f"went all-in for {size}",
    }.get(action, action.lower())


def describe_decision(
    step: ReplayStep, action: str, amount: float = 0.0, bb_size: float = 100.0
) -> str:
    """Past-tense action, with postflop bets and raises also given as a share of the pot."""
    text = past_tense(action, amount, bb_size)
    if action in AGGRESSIVE_ACTIONS and step.street != "PREFLOP" and step.pot_before > 0:
        text += f" ({share_of_pot(step, amount):.0%} of the pot)"
    return text


def pretty_cards(raw: str) -> str:
    cards = raw.replace(" ", "")
    return " ".join(
        cards[i].upper() + SUIT_GLYPHS.get(cards[i + 1].lower(), "?")
        for i in range(0, len(cards) - 1, 2)
    )


def tell_story(steps: Iterable[ReplayStep], names: dict[int, str], bb_size: float = 100.0) -> str:
    """Summarise what happened over `steps`, e.g. 'UTG, HJ fold · CO raises to 2.5 BB'."""
    parts: list[str] = []
    folders: list[str] = []

    def flush() -> None:
        if folders:
            parts.append(f"{', '.join(folders)} fold{'s' if len(folders) == 1 else ''}")
            folders.clear()

    for s in steps:
        who = names.get(s.actor_seat or 0, "")
        if s.action_type == "FOLD":
            folders.append(who)
            continue
        flush()
        if s.action_type == "DEAL_BOARD":
            parts.append(f"{s.street.title()} {pretty_cards(s.raw_action.removeprefix('d db '))}")
        elif s.action_type == "CHECK":
            parts.append(f"{who} checks")
        elif s.action_type == "CALL":
            parts.append(f"{who} calls {fmt_bb(s.delta, bb_size)}")
        elif s.action_type == "BET":
            parts.append(f"{who} bets {fmt_bb(s.amount, bb_size)}")
        elif s.action_type == "RAISE":
            parts.append(f"{who} raises to {fmt_bb(s.amount, bb_size)}")
        elif s.action_type == "ALL_IN":
            parts.append(f"{who} goes all-in for {fmt_bb(s.amount, bb_size)}")
    flush()
    return " · ".join(parts)


def watch_stops(steps: list[ReplayStep], compared: int = -1) -> list[int]:
    """Steps to pause at when watching: each board card and move. Folds are grouped, except `compared`."""
    shown = [s for s in steps if s.action_type == "DEAL_BOARD" or s.action_type in DECISION_ACTIONS]
    return [s.index for s in shown if s.action_type != "FOLD" or s is shown[-1] or s.index == compared]


def next_decision(steps: list[ReplayStep], seat: int, after: int = -1) -> int | None:
    """Index of the seat's first decision after step `after`."""
    return next(
        (
            s.index
            for s in steps
            if s.index > after and s.actor_seat == seat and s.action_type in DECISION_ACTIONS
        ),
        None,
    )


def seats_with_decision(actions: list[str], preflop: bool = False) -> list[int]:
    """Seats that act after the flop, or before it when `preflop` is set (folding counts)."""
    seats: set[int] = set()
    flop_dealt = False
    for raw in actions:
        parts = raw.split()
        if raw.startswith("d db "):
            flop_dealt = True
        elif flop_dealt != preflop and parts[0].startswith("p") and parts[1] in ("f", "fold", "cc", "cbr"):
            seats.add(int(parts[0][1:]))
    return sorted(seats)


def pick_spot(
    rows: list[dict[str, Any]],
    player: str | None = None,
    avoid: Iterable[str] = (),
    rng: random.Random | None = None,
    preflop: bool = False,
) -> tuple[str, int] | None:
    """
    Pick a random (hand_id, seat) where that seat has a postflop decision, or with `preflop`
    any seat that acted before the flop, so most hands dealt are folds as at a real table.
    `player` limits it to one player; hands in `avoid` come up only when nothing else is left.
    """
    rng = rng or random.Random()
    avoid = set(avoid)
    order = rng.sample(rows, len(rows))
    order.sort(key=lambda r: r["hand_id"] in avoid)
    for row in order:
        seats = seats_with_decision(parse_actions_json(row["actions_json"]), preflop)
        if player is not None:
            players = parse_actions_json(row["players_json"])
            seats = [s for s in seats if s <= len(players) and players[s - 1] == player]
        if seats:
            return row["hand_id"], rng.choice(seats)
    return None
