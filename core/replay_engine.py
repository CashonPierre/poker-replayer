"""
Street-by-street replay state machine, sizing buckets, divergence grading,
and snap-back continuation logic for 6-max NLHE PHH hands.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any


STREETS = ("PREFLOP", "FLOP", "TURN", "RIVER")
AGGRESSIVE_ACTIONS = frozenset({"BET", "RAISE", "ALL_IN"})
DECISION_ACTIONS = frozenset({"FOLD", "CHECK", "CALL"}) | AGGRESSIVE_ACTIONS

# Preflop raises have no pot-% bucket; "same size" means within this factor of the pro's raise-to.
PREFLOP_SIZE_TOLERANCE = 1.5


@dataclass(frozen=True)
class ReplayStep:
    index: int
    street: str
    actor_seat: int | None
    action_type: str  # DEAL_HOLE, DEAL_BOARD, FOLD, CHECK, CALL, BET, RAISE, ALL_IN, SHOWDOWN, OTHER
    amount: float
    pot_before: float
    sizing_bucket: str | None
    raw_action: str
    delta: float = 0.0
    # Betting state the actor faces, in chips. `facing` and `committed` are street totals.
    facing: float = 0.0
    committed: float = 0.0
    stack_before: float = 0.0
    min_raise_to: float = 0.0

    @property
    def all_in_total(self) -> float:
        """Street total the actor reaches by putting in their whole stack."""
        return self.committed + self.stack_before


def share_of_pot(step: ReplayStep, amount: float) -> float:
    """Size of a bet or raise to `amount`: chips on top of the call, over the pot after calling."""
    pot = step.pot_before + max(0.0, step.facing - step.committed)
    return (amount - step.facing) / pot if pot > 0 else 0.0


@dataclass(frozen=True)
class DivergenceResult:
    label: str
    user_action: str
    pro_action: str
    user_bucket: str | None
    pro_bucket: str | None
    pot_before: float
    notes: str


def classify_sizing_bucket(amount: float, pot_before: float) -> str:
    """
    Classify postflop bet/raise sizing relative to the pot.
      - Small: < 45%
      - Medium: 45% - 85%
      - Large: 85% - 115%
      - Overbet: > 115%
    All-ins are bucketed by their real size like any other bet.
    """
    if pot_before <= 0:
        return "Medium"
    ratio = amount / pot_before
    if ratio < 0.45:
        return "Small"
    if ratio <= 0.85:
        return "Medium"
    if ratio <= 1.15:
        return "Large"
    return "Overbet"


def bucket_for_total(
    total: float, pot_before: float, facing: float = 0.0, committed: float = 0.0
) -> str:
    """
    Bucket a bet or raise given as a street total ("raise to").
    A raise is measured the usual way: chips on top of the call, over the pot after calling.
    """
    to_call = max(0.0, facing - committed)
    return classify_sizing_bucket(max(0.0, total - facing), pot_before + to_call)


def legal_actions(step: ReplayStep) -> list[str]:
    """Actions open to the player acting at `step`. Folding when a check is free is left out."""
    if step.facing > step.committed:
        if step.all_in_total <= step.facing:
            return ["FOLD", "CALL", "ALL_IN"]
        return ["FOLD", "CALL", "RAISE", "ALL_IN"]
    return ["CHECK", "RAISE" if step.facing > 0 else "BET", "ALL_IN"]


def validate_decision(step: ReplayStep, action: str, amount: float = 0.0) -> str | None:
    """Return why a decision is not playable at `step`, or None if it is fine."""
    if step.action_type not in DECISION_ACTIONS:
        return "Nobody has a decision to make at this step."
    legal = legal_actions(step)
    if action not in legal:
        return f"{action} is not possible here. Options: {', '.join(legal)}."
    if action in ("BET", "RAISE"):
        if amount > step.all_in_total:
            return "That is more than your stack."
        if amount < min(step.min_raise_to, step.all_in_total):
            return f"{action} is below the minimum."
    return None


def _normalize_action_kind(raw: str) -> tuple[str, float, bool]:
    s = raw.strip()
    if s.startswith("d dh "):
        return ("DEAL_HOLE", 0.0, False)
    if s.startswith("d db "):
        return ("DEAL_BOARD", 0.0, False)

    m_cbr = re.match(r"^p(\d+)\s+cbr\s+([0-9.]+)", s)
    if m_cbr:
        amt = float(m_cbr.group(2))
        is_all_in = "allin" in s.lower()
        return ("BET_RAISE", amt, is_all_in)

    m_cc = re.match(r"^p(\d+)\s+cc\b", s)
    if m_cc:
        return ("CALL_CHECK", 0.0, False)

    m_fold = re.match(r"^p(\d+)\s+(?:f|fold)\b", s)
    if m_fold:
        return ("FOLD", 0.0, False)

    m_sm = re.match(r"^p(\d+)\s+sm\b", s)
    if m_sm:
        return ("SHOWDOWN", 0.0, False)

    return ("OTHER", 0.0, False)


def build_replay_steps(
    actions: list[str],
    initial_pot: float = 0.0,
    initial_committed: dict[int, float] | None = None,
    starting_stacks: list[float] | None = None,
    default_stack: float = 10000.0,
    big_blind: float = 100.0,
) -> list[ReplayStep]:
    """Convert raw PHH action strings into a deterministic street-by-street timeline."""
    street_idx = 0
    pot = float(initial_pot)
    committed: dict[int, float] = dict(initial_committed) if initial_committed else {}
    total_committed: dict[int, float] = dict(committed)
    steps: list[ReplayStep] = []
    min_increment = big_blind

    def _seat_stack(seat: int | None) -> float:
        if seat is None:
            return default_stack
        if starting_stacks and 1 <= seat <= len(starting_stacks):
            return float(starting_stacks[seat - 1])
        return default_stack

    for idx, raw in enumerate(actions):
        street = STREETS[min(street_idx, len(STREETS) - 1)]
        kind, amt, is_all_in = _normalize_action_kind(raw)

        if kind == "DEAL_BOARD":
            committed.clear()
            min_increment = big_blind
            street_idx = min(street_idx + 1, len(STREETS) - 1)
            street = STREETS[street_idx]
            steps.append(
                ReplayStep(
                    index=idx,
                    street=street,
                    actor_seat=None,
                    action_type="DEAL_BOARD",
                    amount=0.0,
                    pot_before=pot,
                    sizing_bucket=None,
                    raw_action=raw,
                    delta=0.0,
                )
            )
            continue

        if kind == "DEAL_HOLE":
            steps.append(
                ReplayStep(
                    index=idx,
                    street=street,
                    actor_seat=None,
                    action_type="DEAL_HOLE",
                    amount=0.0,
                    pot_before=pot,
                    sizing_bucket=None,
                    raw_action=raw,
                    delta=0.0,
                )
            )
            continue

        m_seat = re.match(r"^p(\d+)\s+", raw.strip())
        seat = int(m_seat.group(1)) if m_seat else None
        pot_before = pot
        step_delta = 0.0
        facing = max(committed.values(), default=0.0)
        seat_committed = committed.get(seat, 0.0) if seat is not None else 0.0
        stack_before = max(0.0, _seat_stack(seat) - total_committed.get(seat, 0.0))
        min_raise_to = facing + min_increment

        if kind == "FOLD":
            action_type = "FOLD"
            bucket = None
        elif kind == "SHOWDOWN":
            action_type = "SHOWDOWN"
            bucket = None
        elif kind == "CALL_CHECK":
            to_call = max(0.0, facing - seat_committed)
            if to_call > 0:
                action_type = "CALL"
                step_delta = to_call
                pot += to_call
                if seat is not None:
                    committed[seat] = facing
                    total_committed[seat] = total_committed.get(seat, 0.0) + to_call
            else:
                action_type = "CHECK"
            bucket = None
        elif kind == "BET_RAISE":
            delta = max(0.0, amt - seat_committed)
            min_increment = max(min_increment, amt - facing)
            step_delta = delta
            pot += delta
            if seat is not None:
                committed[seat] = max(facing, amt)
                total_committed[seat] = total_committed.get(seat, 0.0) + delta
                shove_all_in = is_all_in or (total_committed[seat] >= _seat_stack(seat))
            else:
                shove_all_in = is_all_in
            action_type = (
                "ALL_IN"
                if shove_all_in
                else ("RAISE" if facing > 0 else "BET")
            )
            bucket = (
                bucket_for_total(amt, pot_before, facing, seat_committed)
                if street != "PREFLOP"
                else None
            )
        else:
            action_type = "OTHER"
            bucket = None

        steps.append(
            ReplayStep(
                index=idx,
                street=street,
                actor_seat=seat,
                action_type=action_type,
                amount=amt,
                pot_before=pot_before,
                sizing_bucket=bucket,
                raw_action=raw,
                delta=step_delta,
                facing=facing,
                committed=seat_committed,
                stack_before=stack_before,
                min_raise_to=min_raise_to,
            )
        )

    return steps


def _compare_sizing(
    user_amount: float,
    pro_amount: float,
    user_bucket: str | None,
    pro_bucket: str | None,
    user_all_in: bool,
    pro_all_in: bool,
) -> str:
    """Compare two aggressive actions by size alone, whatever each one is called."""
    if user_amount == pro_amount:
        return "EXACT_MATCH"
    if user_all_in == pro_all_in:
        if user_bucket is not None:
            same_size = user_bucket == pro_bucket
        else:
            low, high = sorted((user_amount, pro_amount))
            same_size = high <= low * PREFLOP_SIZE_TOLERANCE
        if same_size:
            return "EXACT_MATCH"
    return (
        "SIZING_DIFF_UNDERSIZED"
        if user_amount < pro_amount
        else "SIZING_DIFF_OVERSIZED"
    )


def grade_divergence(
    user_action_type: str,
    pro_action_type: str,
    pot_before: float,
    user_amount: float = 0.0,
    pro_amount: float = 0.0,
    user_all_in: bool = False,
    pro_all_in: bool = False,
    is_postflop: bool = True,
    facing: float = 0.0,
    committed: float = 0.0,
) -> DivergenceResult:
    """
    Grade a hero's decision against the pro's historical action.

    Both amounts are street totals ("raise to"), as are `facing` (the bet to match)
    and `committed` (what hero already has in on this street).
    """
    u = user_action_type.upper()
    p = pro_action_type.upper()

    # Putting the whole stack in without exceeding the bet faced is a call, not a raise.
    if u == "ALL_IN" and 0 < user_amount <= facing:
        u = "CALL"

    u_agg = u in AGGRESSIVE_ACTIONS
    p_agg = p in AGGRESSIVE_ACTIONS
    u_bucket = (
        bucket_for_total(user_amount, pot_before, facing, committed)
        if is_postflop and u_agg
        else None
    )
    p_bucket = (
        bucket_for_total(pro_amount, pot_before, facing, committed)
        if is_postflop and p_agg
        else None
    )

    if u_agg and p_agg:
        label = _compare_sizing(
            user_amount, pro_amount, u_bucket, p_bucket, user_all_in, pro_all_in
        )
        if label == "EXACT_MATCH":
            notes = "Matched pro action and sizing."
        else:
            direction = "smaller" if label == "SIZING_DIFF_UNDERSIZED" else "bigger"
            notes = f"Right idea, but {direction} than the pro ({u} vs {p})."
            if u_bucket and u_bucket != p_bucket:
                notes = f"{notes} Sizing {u_bucket} vs pro {p_bucket}."
        return DivergenceResult(
            label=label,
            user_action=u,
            pro_action=p,
            user_bucket=u_bucket,
            pro_bucket=p_bucket,
            pot_before=pot_before,
            notes=notes,
        )

    if u == p:
        return DivergenceResult(
            label="EXACT_MATCH",
            user_action=u,
            pro_action=p,
            user_bucket=None,
            pro_bucket=None,
            pot_before=pot_before,
            notes="Matched pro action.",
        )

    if u == "FOLD" and p in ("CALL", "CHECK", "BET", "RAISE", "ALL_IN"):
        return DivergenceResult(
            label="PASSIVE_OVERFOLD",
            user_action=u,
            pro_action=p,
            user_bucket=u_bucket,
            pro_bucket=p_bucket,
            pot_before=pot_before,
            notes=f"Folded where pro chose {p}.",
        )

    if u in ("CALL", "BET", "RAISE", "ALL_IN") and p == "FOLD":
        return DivergenceResult(
            label="LOOSE_STATION",
            user_action=u,
            pro_action=p,
            user_bucket=u_bucket,
            pro_bucket=p_bucket,
            pot_before=pot_before,
            notes=f"Continued with {u} where pro folded.",
        )

    if p_agg and not u_agg:
        return DivergenceResult(
            label="PASSIVE_MISSED_AGGRESSION",
            user_action=u,
            pro_action=p,
            user_bucket=u_bucket,
            pro_bucket=p_bucket,
            pot_before=pot_before,
            notes=f"Chose {u} instead of pro aggression ({p} {p_bucket or ''}).".strip(),
        )

    if u_agg and not p_agg:
        return DivergenceResult(
            label="AGGRESSIVE_OVERBLUFF_OR_THIN",
            user_action=u,
            pro_action=p,
            user_bucket=u_bucket,
            pro_bucket=p_bucket,
            pot_before=pot_before,
            notes=f"Chose {u} ({u_bucket or ''}) where pro played {p}.".strip(),
        )

    return DivergenceResult(
        label="PASSIVE_DIFF",
        user_action=u,
        pro_action=p,
        user_bucket=u_bucket,
        pro_bucket=p_bucket,
        pot_before=pot_before,
        notes=f"User {u} vs pro {p}.",
    )


def apply_snap_back_continuation(
    steps: list[ReplayStep],
    step_index: int,
    mode: str = "adopt_pro",
) -> dict[str, Any]:
    """
    Snap-back helper when a user diverges from the pro's historical step.
      - mode='adopt_pro': keep opponent hole cards hidden, advance to next step using pro action.
      - mode='reveal_hand': stop continuation and flag showdown/hole-card reveal.
    """
    if not steps:
        raise ValueError("Cannot apply snap-back on an empty step list.")
    clamped = max(0, min(step_index, len(steps) - 1))
    current = steps[clamped]

    if mode == "reveal_hand":
        return {
            "mode": "reveal_hand",
            "next_index": clamped,
            "reveal_all_holes": True,
            "adopted_action": current.raw_action,
        }
    if mode == "adopt_pro":
        return {
            "mode": "adopt_pro",
            "next_index": min(clamped + 1, len(steps) - 1),
            "reveal_all_holes": False,
            "adopted_action": current.raw_action,
        }
    raise ValueError(f"Unsupported snap-back mode: {mode!r}")


def parse_actions_json(actions_json: str) -> list[str]:
    data = json.loads(actions_json)
    if not isinstance(data, list):
        raise ValueError("Expected JSON list of PHH actions.")
    return [str(x) for x in data]
