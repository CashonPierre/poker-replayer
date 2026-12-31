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


@dataclass(frozen=True)
class DivergenceResult:
    label: str
    user_action: str
    pro_action: str
    user_bucket: str | None
    pro_bucket: str | None
    pot_before: float
    notes: str


def classify_sizing_bucket(amount: float, pot_before: float, is_all_in: bool = False) -> str:
    """
    Classify postflop bet/raise sizing relative to pot before the action.
      - Small: < 45%
      - Medium: 45% - 85%
      - Large: 85% - 115%
      - Overbet: > 115% or all-in
    """
    if is_all_in:
        return "Overbet"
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
) -> list[ReplayStep]:
    """Convert raw PHH action strings into a deterministic street-by-street timeline."""
    street_idx = 0
    pot = float(initial_pot)
    committed: dict[int, float] = dict(initial_committed) if initial_committed else {}
    total_committed: dict[int, float] = dict(committed)
    steps: list[ReplayStep] = []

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
            street_idx = min(street_idx + 1, len(STREETS) - 1)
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

        if kind == "FOLD":
            action_type = "FOLD"
            bucket = None
        elif kind == "SHOWDOWN":
            action_type = "SHOWDOWN"
            bucket = None
        elif kind == "CALL_CHECK":
            prev_max = max(committed.values(), default=0.0)
            prev_seat = committed.get(seat, 0.0) if seat is not None else 0.0
            to_call = max(0.0, prev_max - prev_seat)
            if to_call > 0:
                action_type = "CALL"
                step_delta = to_call
                pot += to_call
                if seat is not None:
                    committed[seat] = prev_max
                    total_committed[seat] = total_committed.get(seat, 0.0) + to_call
            else:
                action_type = "CHECK"
            bucket = None
        elif kind == "BET_RAISE":
            prev_max = max(committed.values(), default=0.0)
            prev_seat = committed.get(seat, 0.0) if seat is not None else 0.0
            delta = max(0.0, amt - prev_seat)
            step_delta = delta
            pot += delta
            if seat is not None:
                committed[seat] = max(prev_max, amt)
                total_committed[seat] = total_committed.get(seat, 0.0) + delta
                shove_all_in = is_all_in or (total_committed[seat] >= _seat_stack(seat))
            else:
                shove_all_in = is_all_in
            action_type = (
                "ALL_IN"
                if shove_all_in
                else ("RAISE" if prev_max > 0 else "BET")
            )
            bucket = (
                classify_sizing_bucket(delta, pot_before, is_all_in=shove_all_in)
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
            )
        )

    return steps

def grade_divergence(
    user_action_type: str,
    pro_action_type: str,
    pot_before: float,
    user_amount: float = 0.0,
    pro_amount: float = 0.0,
    user_all_in: bool = False,
    pro_all_in: bool = False,
    is_postflop: bool = True,
) -> DivergenceResult:
    """Grade a hero's decision against the pro's historical action."""
    u = user_action_type.upper()
    p = pro_action_type.upper()

    u_bucket = (
        classify_sizing_bucket(user_amount, pot_before, is_all_in=user_all_in)
        if is_postflop and u in ("BET", "RAISE", "ALL_IN")
        else None
    )
    p_bucket = (
        classify_sizing_bucket(pro_amount, pot_before, is_all_in=pro_all_in)
        if is_postflop and p in ("BET", "RAISE", "ALL_IN")
        else None
    )

    u_agg = u in ("BET", "RAISE", "ALL_IN")
    p_agg = p in ("BET", "RAISE", "ALL_IN")

    if u == p:
        if u_agg and u_bucket != p_bucket:
            order = {"Small": 1, "Medium": 2, "Large": 3, "Overbet": 4}
            if order.get(u_bucket or "", 0) < order.get(p_bucket or "", 0):
                label = "SIZING_DIFF_UNDERSIZED"
            else:
                label = "SIZING_DIFF_OVERSIZED"
            return DivergenceResult(
                label=label,
                user_action=u,
                pro_action=p,
                user_bucket=u_bucket,
                pro_bucket=p_bucket,
                pot_before=pot_before,
                notes=f"Same aggression class ({u}), sizing {u_bucket} vs pro {p_bucket}.",
            )
        return DivergenceResult(
            label="EXACT_MATCH",
            user_action=u,
            pro_action=p,
            user_bucket=u_bucket,
            pro_bucket=p_bucket,
            pot_before=pot_before,
            notes="Matched pro action and sizing bucket.",
        )

    if u_agg and p_agg:
        order = {"Small": 1, "Medium": 2, "Large": 3, "Overbet": 4}
        label = (
            "SIZING_DIFF_UNDERSIZED"
            if order.get(u_bucket or "", 0) < order.get(p_bucket or "", 0)
            else "SIZING_DIFF_OVERSIZED"
        )
        return DivergenceResult(
            label=label,
            user_action=u,
            pro_action=p,
            user_bucket=u_bucket,
            pro_bucket=p_bucket,
            pot_before=pot_before,
            notes=f"Aggression sizing mismatch ({u} vs {p}).",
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