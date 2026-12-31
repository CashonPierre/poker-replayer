"""
Streamlit UI for the Pluribus NLHE replay, snap-back training, and leak analytics engine.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd
import streamlit as st

from core.drill import (
    LABEL_TEXT,
    SUIT_GLYPHS,
    basic_choices,
    bet_choices,
    fmt_bb,
    next_decision,
    past_tense,
    pick_spot,
    tell_story,
)
from core.flop_tagger import canonicalize_flop
from core.progress_store import (
    export_decisions_csv,
    fetch_decisions,
    log_decision,
    set_snap_back_mode,
)
from core.replay_engine import (
    DECISION_ACTIONS,
    build_replay_steps,
    grade_divergence,
    parse_actions_json,
    validate_decision,
)

CORPUS_DB = Path("data/corpus_index.duckdb")
PROGRESS_DB = Path("data/user_progress.duckdb")
EXPORT_CSV = Path("data/exports/decision_logs.csv")

# Pluribus 6-max benchmark defaults: 50/100 blinds, 10,000 starting stacks (100 BB)
BB_SIZE = 100.0
SB_SIZE = 50.0
STARTING_STACK_CHIPS = 10000.0

POS_LABELS_BY_COUNT: dict[int, dict[int, str]] = {
    2: {1: "BTN/SB", 2: "BB"},
    3: {1: "SB", 2: "BB", 3: "BTN"},
    4: {1: "SB", 2: "BB", 3: "CO", 4: "BTN"},
    5: {1: "SB", 2: "BB", 3: "UTG", 4: "CO", 5: "BTN"},
    6: {1: "SB", 2: "BB", 3: "UTG", 4: "HJ", 5: "CO", 6: "BTN"},
}


def _flop_search_term(text: str) -> str:
    """Turn a full flop in any suits or order into its canonical form; keep partial text as is."""
    try:
        return canonicalize_flop(text)
    except ValueError:
        return text.strip()


def _describe_step(step: Any, hero_seat: int, reveal_all_holes: bool) -> str:
    """Describe a step without showing cards the hero could not see."""
    if step.action_type == "DEAL_HOLE":
        seat = step.raw_action.split()[2]
        if seat != f"p{hero_seat}" and not reveal_all_holes:
            return f"`{seat} is dealt two cards` (DEAL_HOLE)"
    amt_str = f" · {fmt_bb(step.amount)}" if step.amount > 0 else ""
    return f"`{step.raw_action}` ({step.action_type}{amt_str})"


@st.cache_data(show_spinner=False)
def load_corpus_rows(
    pot_type: str,
    flop_bucket: str,
    canonical_flop: str,
    min_players: int,
) -> list[dict[str, Any]]:
    if not CORPUS_DB.exists():
        return []

    clauses = ["saw_flop = TRUE", "players_saw_flop >= ?"]
    params: list[Any] = [min_players]

    if pot_type != "ALL":
        clauses.append("pot_type = ?")
        params.append(pot_type)
    if flop_bucket != "ALL":
        clauses.append("flop_bucket = ?")
        params.append(flop_bucket)
    if canonical_flop.strip():
        clauses.append("LOWER(canonical_flop) LIKE ?")
        params.append(f"%{canonical_flop.strip().lower()}%")

    where_sql = " AND ".join(clauses)
    con = duckdb.connect(str(CORPUS_DB), read_only=True)
    try:
        cur = con.execute(
            f"""
            SELECT
                hand_id, num_players, players_json, pot_type,
                players_saw_flop, flop_bucket, canonical_flop,
                pfa_seat, actions_json, hole_cards_json
            FROM hands
            WHERE {where_sql}
            ORDER BY hand_id
            """,
            params,
        )
        cols = [d[0] for d in cur.description]
        return [dict(zip(cols, row)) for row in cur.fetchall()]
    finally:
        con.close()


@st.cache_data(show_spinner=False)
def load_filter_options() -> tuple[list[str], list[str]]:
    if not CORPUS_DB.exists():
        return (["ALL"], ["ALL"])
    con = duckdb.connect(str(CORPUS_DB), read_only=True)
    try:
        pot_types = [
            r[0]
            for r in con.execute(
                "SELECT DISTINCT pot_type FROM hands WHERE saw_flop = TRUE ORDER BY pot_type"
            ).fetchall()
            if r[0]
        ]
        buckets = [
            r[0]
            for r in con.execute(
                "SELECT DISTINCT flop_bucket FROM hands WHERE saw_flop = TRUE ORDER BY flop_bucket"
            ).fetchall()
            if r[0]
        ]
        return (["ALL", *pot_types], ["ALL", *buckets])
    finally:
        con.close()


def _extract_board_cards(actions: list[str], step_idx: int) -> list[str]:
    """Extract board cards dealt up through the current replay step."""
    board: list[str] = []
    for raw in actions[: step_idx + 1]:
        s = raw.strip()
        if s.startswith("d db "):
            payload = s.removeprefix("d db ").strip()
            tokens = (
                payload.split()
                if " " in payload
                else [payload[i : i + 2] for i in range(0, len(payload), 2)]
            )
            board.extend(t for t in tokens if len(t) >= 2)
    return board[:5]


def _render_card_html(card: str, face_down: bool = False, small: bool = False) -> str:
    size_cls = " sm" if small else ""
    if face_down or not card:
        return f'<div class="pcard back{size_cls}"></div>'
    rank = card[:-1].upper()
    suit = card[-1].lower()
    glyph = SUIT_GLYPHS.get(suit, suit)
    color = "red" if suit in ("h", "d") else "dark"
    return (
        f'<div class="pcard {color}{size_cls}">'
        f'<span class="rk">{rank}</span><span class="st">{glyph}</span>'
        f"</div>"
    )


def _compute_table_state(
    steps: list[Any],
    step_idx: int,
    num_players: int,
) -> tuple[set[int], dict[int, float], dict[int, str], dict[int, float], int | None]:
    """
    Compute folded seats, current-street commitments, last action text,
    remaining stacks (in chips), and live preflop aggressor entering step_idx.
    """
    folded: set[int] = set()
    street_bets: dict[int, float] = {}
    last_action: dict[int, str] = {}
    stacks: dict[int, float] = {
        seat: STARTING_STACK_CHIPS for seat in range(1, num_players + 1)
    }
    live_pfa_seat: int | None = None

    if num_players >= 2:
        street_bets[1] = SB_SIZE
        street_bets[2] = BB_SIZE
        stacks[1] -= SB_SIZE
        stacks[2] -= BB_SIZE
        last_action[1] = f"SB {fmt_bb(SB_SIZE)}"
        last_action[2] = f"BB {fmt_bb(BB_SIZE)}"

    for s in steps[:step_idx]:
        if s.action_type == "DEAL_BOARD":
            street_bets.clear()
            last_action.clear()
            last_action.update({f: "FOLDED" for f in folded})
            continue

        seat = s.actor_seat
        if seat is None:
            continue

        prev_committed = street_bets.get(seat, 0.0)

        if s.action_type == "FOLD":
            folded.add(seat)
            last_action[seat] = "FOLDED"
        elif s.action_type == "CHECK":
            last_action[seat] = "CHECK"
        elif s.action_type == "CALL":
            target = max(street_bets.values(), default=0.0)
            delta = max(0.0, target - prev_committed)
            stacks[seat] = max(0.0, stacks.get(seat, STARTING_STACK_CHIPS) - delta)
            street_bets[seat] = target
            last_action[seat] = f"CALL {fmt_bb(target)}" if target > 0 else "CALL"
        elif s.action_type in ("BET", "RAISE", "ALL_IN"):
            delta = max(0.0, s.amount - prev_committed)
            stacks[seat] = max(0.0, stacks.get(seat, STARTING_STACK_CHIPS) - delta)
            street_bets[seat] = s.amount
            verb = "ALL-IN" if s.action_type == "ALL_IN" else s.action_type
            last_action[seat] = f"{verb} {fmt_bb(s.amount)}"
            if s.street == "PREFLOP":
                live_pfa_seat = seat

    if steps and steps[step_idx].action_type == "DEAL_BOARD":
        street_bets.clear()
        last_action.clear()
        last_action.update({f: "FOLDED" for f in folded})

    return folded, street_bets, last_action, stacks, live_pfa_seat


def render_poker_table(
    num_players: int,
    players: list[str],
    hero_seat: int,
    holes: dict[str, Any],
    board_cards: list[str],
    steps: list[Any],
    step_idx: int,
    street: str,
    pot_before: float,
    active_seat: int | None,
    reveal_all_holes: bool,
) -> None:
    folded, street_bets, last_action, stacks, live_pfa_seat = _compute_table_state(
        steps, step_idx, num_players
    )
    pos_map = POS_LABELS_BY_COUNT.get(num_players, {})
    btn_seat = 1 if num_players == 2 else num_players

    # Rotate clockwise so Hero always sits at bottom-center (90 deg)
    ordered_seats = [
        ((hero_seat - 1 + offset) % num_players) + 1 for offset in range(num_players)
    ]

    seats_markup: list[str] = []
    bets_markup: list[str] = []

    for idx, seat in enumerate(ordered_seats):
        angle_deg = 90.0 + (360.0 * idx / max(1, num_players))
        rad = math.radians(angle_deg)

        sx = 50.0 + 38.5 * math.cos(rad)
        sy = 50.0 + 36.5 * math.sin(rad)

        bx = 50.0 + 21.5 * math.cos(rad)
        by = 50.0 + 20.0 * math.sin(rad)

        raw_cards = holes.get(str(seat), holes.get(seat, []))
        cards = (
            [raw_cards]
            if isinstance(raw_cards, str) and raw_cards
            else list(raw_cards or [])
        )
        is_hero = seat == hero_seat
        is_folded = seat in folded

        if (is_hero or reveal_all_holes) and cards:
            cards_html = "".join(_render_card_html(c, small=not is_hero) for c in cards[:2])
        elif is_folded:
            cards_html = ""
        else:
            cards_html = _render_card_html("", face_down=True, small=True) * 2

        player_name = (
            players[seat - 1] if 0 <= seat - 1 < len(players) else f"Seat {seat}"
        )
        if is_hero:
            player_name = "You"
        pos_label = pos_map.get(seat, f"P{seat}")
        is_active = active_seat == seat

        badges = [f'<span class="pos">{pos_label}</span>']
        if live_pfa_seat == seat:
            badges.append('<span class="tag pfa">RAISER</span>')
        if seat == btn_seat:
            badges.append('<span class="dealer-btn">D</span>')

        if is_active:
            status_text = "YOUR TURN" if is_hero else "TO ACT"
        else:
            status_text = last_action.get(seat, "")

        stack_text = fmt_bb(stacks.get(seat, STARTING_STACK_CHIPS))
        state_cls = " active" if is_active else (" folded" if is_folded else "")

        seats_markup.append(
            f"""
            <div class="seat-pod{state_cls}" style="left:{sx:.2f}%; top:{sy:.2f}%;">
              <div class="hole-row">{cards_html}</div>
              <div class="hud-plate">
                <div class="hud-top">
                  <span class="pname">{player_name[:10]}</span>
                  <span class="badges">{"".join(badges)}</span>
                </div>
                <div class="hud-stack">{stack_text}</div>
                <div class="hud-sub">{status_text}</div>
              </div>
            </div>
            """
        )

        bet_amt = street_bets.get(seat, 0.0)
        if bet_amt > 0:
            bets_markup.append(
                f"""
                <div class="chip-pill" style="left:{bx:.2f}%; top:{by:.2f}%;">
                  <span class="chip-dot"></span>{fmt_bb(bet_amt)}
                </div>
                """
            )

    board_slots = [
        _render_card_html(board_cards[i])
        if i < len(board_cards)
        else '<div class="pcard slot"></div>'
        for i in range(5)
    ]

    html = f"""
    <style>
      .stage, .stage * {{ box-sizing: border-box; }}
      .stage {{
        position: relative;
        width: 100%;
        height: 425px;
        container-type: inline-size;
        font-family: ui-sans-serif, system-ui, -apple-system, sans-serif;
        line-height: 1.3;
        background: radial-gradient(circle at 50% 50%, #172033 0%, #0b101b 100%);
        border-radius: 18px;
        border: 1px solid #1e293b;
        overflow: hidden;
      }}
      .rail {{
        position: absolute;
        left: 14%;
        right: 14%;
        top: 18%;
        bottom: 18%;
        border-radius: 999px;
        background: linear-gradient(180deg, #432c1d 0%, #1f130c 100%);
        padding: 14px;
        box-shadow: 0 20px 45px rgba(0,0,0,0.7), inset 0 2px 3px rgba(255,255,255,0.16);
      }}
      .felt {{
        position: relative;
        width: 100%;
        height: 100%;
        border-radius: 999px;
        background: radial-gradient(ellipse at 50% 45%, #1d7c4d 0%, #125434 65%, #0b3721 100%);
        border: 2px solid rgba(250, 204, 21, 0.25);
        box-shadow: inset 0 0 38px rgba(0,0,0,0.6);
      }}
      .felt::after {{
        content: "";
        position: absolute;
        inset: 22px;
        border-radius: 999px;
        border: 1px solid rgba(255,255,255,0.12);
        pointer-events: none;
      }}
      .center-hud {{
        position: absolute;
        left: 50%;
        top: 49%;
        transform: translate(-50%, -50%);
        text-align: center;
        z-index: 2;
      }}
      .pot-banner {{
        display: inline-block;
        background: rgba(9, 14, 26, 0.85);
        color: #f8fafc;
        border: 1px solid rgba(250, 204, 21, 0.4);
        border-radius: 999px;
        padding: 4px 14px;
        font-size: 12px;
        font-weight: 800;
        letter-spacing: 0.4px;
        margin-bottom: 8px;
      }}
      .board-row {{
        display: flex;
        gap: 6px;
        justify-content: center;
      }}
      .pcard {{
        width: 42px;
        height: 58px;
        border-radius: 6px;
        background: #ffffff;
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        font-weight: 800;
        line-height: 1.05;
        box-shadow: 0 3px 8px rgba(0,0,0,0.45);
        user-select: none;
      }}
      .pcard.sm {{
        width: 34px;
        height: 46px;
        border-radius: 5px;
      }}
      .pcard .rk {{ font-size: 14px; }}
      .pcard.sm .rk {{ font-size: 12px; }}
      .pcard .st {{ font-size: 15px; }}
      .pcard.sm .st {{ font-size: 13px; }}
      .pcard.red {{ color: #dc2626; }}
      .pcard.dark {{ color: #0f172a; }}
      .pcard.back {{
        background: repeating-linear-gradient(
          45deg,
          #1e3a8a,
          #1e3a8a 4px,
          #172554 4px,
          #172554 8px
        );
        border: 2px solid #cbd5e1;
      }}
      .pcard.slot {{
        background: rgba(255,255,255,0.06);
        border: 1px dashed rgba(255,255,255,0.22);
        box-shadow: none;
      }}
      .seat-pod {{
        position: absolute;
        transform: translate(-50%, -50%);
        width: 150px;
        display: flex;
        flex-direction: column;
        align-items: center;
        z-index: 4;
        transition: opacity 0.15s ease;
      }}
      .seat-pod.folded {{
        opacity: 0.38;
        filter: grayscale(0.75);
      }}
      .hole-row {{
        display: flex;
        gap: 4px;
        margin-bottom: -7px;
        z-index: 1;
      }}
      .hud-plate {{
        width: 100%;
        background: rgba(15, 23, 42, 0.95);
        border: 1.5px solid rgba(148, 163, 184, 0.28);
        border-radius: 10px;
        padding: 7px 9px 6px;
        color: #f8fafc;
        box-shadow: 0 6px 14px rgba(0,0,0,0.5);
        z-index: 2;
      }}
      .seat-pod.active .hud-plate {{
        border-color: #facc15;
        box-shadow: 0 0 0 2px rgba(250, 204, 21, 0.35), 0 8px 18px rgba(0,0,0,0.6);
      }}
      .hud-top {{
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 4px;
        font-size: 11px;
        font-weight: 700;
      }}
      .pname {{
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
      }}
      .badges {{
        display: inline-flex;
        align-items: center;
        gap: 3px;
        flex-shrink: 0;
      }}
      .pos {{
        font-size: 9px;
        padding: 1px 4px;
        border-radius: 4px;
        background: #334155;
        color: #e2e8f0;
      }}
      .tag {{
        font-size: 9px;
        padding: 1px 5px;
        border-radius: 4px;
        font-weight: 800;
        color: #0f172a;
      }}
      .tag.pfa {{ background: #fbbf24; }}
      .dealer-btn {{
        display: inline-flex;
        align-items: center;
        justify-content: center;
        width: 15px;
        height: 15px;
        border-radius: 999px;
        background: #f8fafc;
        color: #0f172a;
        font-size: 9px;
        font-weight: 900;
        border: 1px solid #94a3b8;
      }}
      .hud-stack {{
        margin-top: 2px;
        font-size: 12px;
        font-weight: 800;
        color: #38bdf8;
        text-align: center;
      }}
      .hud-sub {{
        margin-top: 2px;
        font-size: 10px;
        font-weight: 700;
        color: #cbd5e1;
        text-align: center;
      }}
      .seat-pod.active .hud-sub {{
        color: #facc15;
      }}
      .chip-pill {{
        position: absolute;
        transform: translate(-50%, -50%);
        background: rgba(15, 23, 42, 0.9);
        color: #fef08a;
        border: 1px solid rgba(250, 204, 21, 0.45);
        border-radius: 999px;
        padding: 2px 8px;
        font-size: 11px;
        font-weight: 700;
        display: inline-flex;
        align-items: center;
        gap: 5px;
        z-index: 3;
        box-shadow: 0 2px 6px rgba(0,0,0,0.45);
      }}
      .chip-dot {{
        width: 8px;
        height: 8px;
        border-radius: 999px;
        background: #ef4444;
        border: 1.5px dashed #ffffff;
      }}
      @container (max-width: 620px) {{
        .seat-pod {{ width: 104px; }}
        .hud-plate {{ padding: 4px 5px; }}
        .hud-top {{ flex-wrap: wrap; justify-content: center; font-size: 10px; }}
        .chip-pill {{ display: none; }}  /* no room; each seat already shows its bet */
        .rail {{ left: 6%; right: 6%; }}
        .board-row {{ gap: 3px; }}
        .board-row .pcard {{ width: 32px; height: 45px; }}
      }}
    </style>
    <div class="stage">
      <div class="rail">
        <div class="felt"></div>
      </div>
      <div class="center-hud">
        <div class="pot-banner">{street} · POT {fmt_bb(pot_before)}</div>
        <div class="board-row">{"".join(board_slots)}</div>
      </div>
      {"".join(bets_markup)}
      {"".join(seats_markup)}
    </div>
    """
    st.html(html)


PAGE_CSS = """
<style>
  .block-container { padding-top: 3.4rem; padding-bottom: 1.5rem; max-width: 1080px; }
  .block-container [data-testid="stVerticalBlock"] { gap: 0.6rem; }
  .story { font-size: 0.92rem; opacity: 0.8; min-height: 1.4em; }
</style>
"""

POT_TYPE_TEXT = {
    "ALL": "Any pot",
    "LIMP": "Limped pot",
    "SRP": "Single-raised pot",
    "3BET": "3-bet pot",
    "4BET_PLUS": "4-bet+ pot",
}
ANY_SEAT = "Anyone who sees the flop"
BOT_NAME = "Pluribus"
ONLY_BOT = "Only Pluribus (the AI)"


def _texture_text(bucket: str) -> str:
    """'ace_high|two_tone|unpaired|connected' -> 'Ace high, two tone, unpaired, connected'."""
    if bucket == "ALL":
        return "Any flop"
    parts = [p.replace("_", " ") for p in bucket.split("|")]
    parts = [p for p in parts if p != "paired board"]  # already said by the pairing tag
    return ", ".join(parts).capitalize()


# --- Session state transitions. All run as widget callbacks, before the page redraws. ---


def _open_spot(hand_id: str, seat: int) -> None:
    st.session_state["hand_id"] = hand_id
    st.session_state["hero_seat"] = seat
    st.session_state["step_idx"] = None  # the page starts at the hero's first decision
    st.session_state["feedback"] = None


def _deal_next_hand(rows: list[dict[str, Any]], play_as: str) -> None:
    played = st.session_state.setdefault("played", set())
    if st.session_state.get("hand_id"):
        played.add(st.session_state["hand_id"])
    spot = pick_spot(rows, player=BOT_NAME if play_as == ONLY_BOT else None, avoid=played)
    if spot is None:  # nothing fits the seat preference; any seat beats an empty screen
        spot = pick_spot(rows) or (rows[0]["hand_id"], 1)
    _open_spot(*spot)


def _go_to_step(step_idx: int) -> None:
    st.session_state["step_idx"] = step_idx
    st.session_state["feedback"] = None


def _on_hand_or_seat_change() -> None:
    _open_spot(st.session_state["hand_id"], st.session_state["hero_seat"])


def _on_slider_change() -> None:
    _go_to_step(st.session_state["step_slider"])


def _mark_seen(seen_key: tuple[str, int], up_to: int) -> None:
    """Remember how much of the hand this hero has seen; earlier spots are no longer a test."""
    seen = st.session_state.setdefault("seen_steps", {})
    seen[seen_key] = max(seen.get(seen_key, 0), up_to)


def _decide(
    hand: dict[str, Any],
    step: Any,
    hero_seat: int,
    position: str,
    session_id: str,
    action: str,
    amount: float = 0.0,
) -> None:
    """Grade one decision, log it if it was a fair attempt, and show the feedback."""
    if action == "CUSTOM":
        action = "RAISE" if step.facing > 0 else "BET"
        # Rounded because 2.3 BB * 100 is not exactly 230 chips in floating point.
        amount = round(st.session_state["custom_bb"] * BB_SIZE, 2)
    if action == "ALL_IN":
        amount = step.all_in_total
    problem = validate_decision(step, action, amount)
    if problem:
        st.session_state["problem"] = problem
        return

    grading = grade_divergence(
        user_action_type=action,
        pro_action_type=step.action_type,
        pot_before=step.pot_before,
        user_amount=amount,
        pro_amount=step.amount,
        user_all_in=amount >= step.all_in_total,
        pro_all_in=(step.action_type == "ALL_IN"),
        is_postflop=step.street != "PREFLOP",
        facing=step.facing,
        committed=step.committed,
    )
    matched = grading.label == "EXACT_MATCH"
    seen_key = (hand["hand_id"], hero_seat)
    row_id = None
    if st.session_state["seen_steps"].get(seen_key, 0) <= step.index:
        row_id = log_decision(
            {
                "session_id": session_id,
                "hand_id": hand["hand_id"],
                "street": step.street,
                "hero_seat": hero_seat,
                "hero_position": position,
                "pot_type": hand["pot_type"],
                "flop_bucket": hand["flop_bucket"],
                "canonical_flop": hand["canonical_flop"],
                "step_index": step.index,
                "user_action": grading.user_action,
                "pro_action": step.action_type,
                "user_bucket": grading.user_bucket,
                "pro_bucket": grading.pro_bucket,
                "divergence_label": grading.label,
                "snap_back_mode": "none" if matched else "adopt_pro",
                "pot_before": step.pot_before,
            },
            db_path=PROGRESS_DB,
        )
    if row_id is not None:
        st.session_state.setdefault("score", []).append(matched)

    _mark_seen(seen_key, step.index + 1)
    st.session_state["feedback"] = {
        "label": grading.label,
        "you": past_tense(grading.user_action, amount),
        "pro": past_tense(step.action_type, step.amount),
        "row_id": row_id,
        "revealed": False,
    }


def _reveal_cards(seen_key: tuple[str, int], last_step: int) -> None:
    """Show every hand. Later decisions in this hand stop counting."""
    feedback = st.session_state["feedback"]
    feedback["revealed"] = True
    _mark_seen(seen_key, last_step + 1)
    if feedback["row_id"] is not None and feedback["label"] != "EXACT_MATCH":
        set_snap_back_mode(feedback["row_id"], "reveal_hand", db_path=PROGRESS_DB)


# --- Page sections ---


def _render_choices(step: Any, args: tuple[Any, ...]) -> None:
    """One button per playable action. F folds, K checks or calls, numbers pick a size."""
    with st.container(horizontal=True, key="basic_actions"):
        for c in basic_choices(step):
            st.button(
                c.label, key=f"act_{c.action}", shortcut="F" if c.action == "FOLD" else "K",
                on_click=_decide, args=(*args, c.action),
            )
        can_raise = step.all_in_total > step.facing
        if can_raise:
            st.button(
                f"All-in {fmt_bb(step.all_in_total)}", key="act_ALL_IN",
                on_click=_decide, args=(*args, "ALL_IN"),
            )
    if not can_raise:
        return
    with st.container(horizontal=True, key="bet_actions", gap="xsmall"):
        for i, c in enumerate(bet_choices(step)):
            st.button(
                c.label, key=f"size_{i}", shortcut=str(i + 1),
                on_click=_decide, args=(*args, c.action, c.amount),
            )
        low = min(step.min_raise_to, step.all_in_total) / BB_SIZE
        with st.popover("Other size"):
            st.number_input(
                "Total for this street (BB)", min_value=low,
                max_value=step.all_in_total / BB_SIZE, value=low, step=0.5, key="custom_bb",
            )
            st.button(
                "Raise" if step.facing > 0 else "Bet", key="act_CUSTOM", type="primary",
                on_click=_decide, args=(*args, "CUSTOM"),
            )


def _render_feedback(feedback: dict[str, Any], pro_name: str, hand_goes_on: bool) -> None:
    text = f"**{LABEL_TEXT[feedback['label']]}.** You {feedback['you']}. {pro_name} {feedback['pro']}."
    if hand_goes_on and feedback["label"] != "EXACT_MATCH":
        text += " The hand continues with the pro's play."
    if feedback["row_id"] is None:
        text += " _(Practice only, not counted.)_"
    if feedback["label"] == "EXACT_MATCH":
        st.success(text, icon=":material/check_circle:")
    else:
        st.warning(text, icon=":material/compare_arrows:")


def render_play_tab(rows: list[dict[str, Any]], play_as: str, session_id: str) -> None:
    hand = next(r for r in rows if r["hand_id"] == st.session_state["hand_id"])
    hand_id = hand["hand_id"]
    hero_seat = int(st.session_state["hero_seat"])
    seen_key = (hand_id, hero_seat)

    actions = parse_actions_json(hand["actions_json"])
    holes = json.loads(hand["hole_cards_json"])
    players = json.loads(hand["players_json"])
    num_players = int(hand["num_players"])
    pos_map = POS_LABELS_BY_COUNT.get(num_players, {})
    position = pos_map.get(hero_seat, f"p{hero_seat}")
    names = {**pos_map, hero_seat: "You"}
    pro_name = players[hero_seat - 1] if hero_seat <= len(players) else "The pro"
    steps = build_replay_steps(
        actions,
        initial_pot=SB_SIZE + BB_SIZE,
        initial_committed={1: SB_SIZE, 2: BB_SIZE},
        starting_stacks=[STARTING_STACK_CHIPS] * num_players,
    )
    last_step = len(steps) - 1

    if st.session_state.get("step_idx") is None:
        st.session_state["step_idx"] = next_decision(steps, hero_seat) or 0
    step_idx = min(st.session_state["step_idx"], last_step)
    step = steps[step_idx]
    _mark_seen(seen_key, step_idx)

    feedback = st.session_state.get("feedback")
    is_hero_turn = step.actor_seat == hero_seat and step.action_type in DECISION_ACTIONS
    following = next_decision(steps, hero_seat, after=step_idx)
    hand_over = step_idx == last_step and not (is_hero_turn and not feedback)
    # Cards turn over when asked for, or once the hand has been played out.
    reveal_all_holes = hand_over or bool(feedback and feedback["revealed"])
    if hand_over:
        _mark_seen(seen_key, last_step + 1)

    # Header: who you are, plus only what a player at the table would know by now.
    flop_step = next((s.index for s in steps if s.action_type == "DEAL_BOARD"), last_step + 1)
    facts = [f"Playing **{pro_name}**'s hand from **{position}**"]
    if step_idx >= flop_step:
        facts.append(POT_TYPE_TEXT.get(hand["pot_type"], hand["pot_type"]))
        facts.append(f"{hand['players_saw_flop']} players saw the flop")
    score = st.session_state.get("score", [])
    if score:
        facts.append(f"This session: {sum(score)} of {len(score)} matched")
    st.markdown(" &nbsp;·&nbsp; ".join(facts))

    # What happened since the hero's previous decision.
    previous = max(
        (s.index for s in steps[:step_idx] if s.actor_seat == hero_seat
         and s.action_type in DECISION_ACTIONS),
        default=-1,
    )
    # Include the current step only if it is not a hero decision still to be made.
    until = step_idx if is_hero_turn else step_idx + 1
    story = tell_story(steps[previous + 1 : until], names)
    st.html(f'<div class="story">{story or "You are first to act."}</div>')

    render_poker_table(
        num_players=num_players,
        players=players,
        hero_seat=hero_seat,
        holes=holes,
        board_cards=_extract_board_cards(actions, step_idx),
        steps=steps,
        step_idx=step_idx,
        street=step.street,
        pot_before=step.pot_before + (step.delta if hand_over else 0.0),
        active_seat=None if hand_over or feedback else step.actor_seat,
        reveal_all_holes=reveal_all_holes,
    )

    def next_hand_button(primary: bool) -> None:
        st.button(
            "Next hand", key="next_hand", shortcut="Enter" if primary else "N", icon=":material/style:",
            type="primary" if primary else "secondary",
            on_click=_deal_next_hand, args=(rows, play_as),
        )

    problem = st.session_state.pop("problem", None)
    if problem:
        st.error(problem)

    if feedback:
        _render_feedback(feedback, pro_name, hand_goes_on=following is not None)
        with st.container(horizontal=True, key="after_decision"):
            if following is not None:
                st.button(
                    "Continue", key="continue", type="primary", shortcut="Enter",
                    on_click=_go_to_step, args=(following,),
                )
            elif step_idx < last_step:
                st.button(
                    "See how it ended", key="continue", type="primary", shortcut="Enter",
                    on_click=_go_to_step, args=(last_step,),
                )
            next_hand_button(primary=step_idx == last_step)
            if not reveal_all_holes:
                st.button(
                    "Show all cards", key="reveal", type="tertiary",
                    help="Later decisions in this hand won't count.",
                    on_click=_reveal_cards, args=(seen_key, last_step),
                )
    elif is_hero_turn:
        if st.session_state["seen_steps"][seen_key] > step_idx:
            st.caption("You have already seen this answer, so this attempt won't count.")
        _render_choices(step, (hand, step, hero_seat, position, session_id))
    else:
        with st.container(horizontal=True, key="after_decision"):
            if following is not None:
                st.button(
                    "Go to my next decision", key="continue", type="primary", shortcut="Enter",
                    on_click=_go_to_step, args=(following,),
                )
            next_hand_button(primary=following is None)

    with st.expander("Step through the hand"):
        st.session_state["step_slider"] = step_idx
        st.slider("Step", 0, last_step, key="step_slider", on_change=_on_slider_change)
        with st.container(horizontal=True, key="step_buttons"):
            for label, target in (
                ("Start", 0),
                ("Back", max(0, step_idx - 1)),
                ("Forward", min(last_step, step_idx + 1)),
            ):
                st.button(
                    label, key=f"step_{label}", disabled=target == step_idx,
                    on_click=_go_to_step, args=(target,),
                )
        if is_hero_turn and not feedback:
            st.caption("This step is your decision, so the pro's play is hidden.")
        else:
            st.caption(f"This step: {_describe_step(step, hero_seat, reveal_all_holes)}")
        if st.toggle("Show the full hand (spoiler)", key=f"timeline_{hand_id}_{hero_seat}"):
            _mark_seen(seen_key, last_step + 1)
            st.dataframe(
                pd.DataFrame(
                    {
                        "Step": s.index,
                        "Street": s.street.title(),
                        "Player": pos_map.get(s.actor_seat, "") if s.actor_seat else "",
                        "Action": s.action_type.replace("_", " ").capitalize(),
                        "Amount": fmt_bb(s.amount) if s.amount > 0 else "",
                        "Pot before": fmt_bb(s.pot_before),
                    }
                    for s in steps
                    if s.action_type != "DEAL_HOLE"
                ),
                hide_index=True,
            )


def render_analytics_tab() -> None:
    decisions = fetch_decisions(db_path=PROGRESS_DB)
    if not decisions:
        st.info("Nothing here yet. Play a few hands and your results will show up.")
        return

    df = pd.DataFrame(decisions)
    df["matched"] = df["divergence_label"] == "EXACT_MATCH"
    misses = df[~df["matched"]]

    col1, col2, col3 = st.columns(3)
    col1.metric("Decisions", len(df))
    col2.metric("Matched the pro", f"{df['matched'].mean():.0%}")
    col3.metric("Hands played", df["hand_id"].nunique())
    if len(df) < 50:
        st.caption(
            "Small sample: these numbers move a lot until you have around 50 decisions."
        )

    if not misses.empty:
        st.markdown("##### Where you differ from the pro")
        counts = misses["divergence_label"].map(lambda x: LABEL_TEXT.get(x, x)).value_counts()
        st.dataframe(
            pd.DataFrame({"Difference": counts.index, "Times": counts.values}),
            hide_index=True,
            column_config={
                "Times": st.column_config.ProgressColumn(
                    format="%d", min_value=0, max_value=int(counts.max())
                )
            },
        )

    st.markdown("##### Match rate by spot")
    group_names = {
        "Street": df["street"].str.title(),
        "Position": df["hero_position"],
        "Pot type": df["pot_type"].map(lambda x: POT_TYPE_TEXT.get(x, x)),
        "Flop": df["flop_bucket"].map(_texture_text),
    }
    by = st.segmented_control(
        "Group by", list(group_names), default="Street", required=True, label_visibility="collapsed"
    )
    table = (
        df.groupby(group_names[by])["matched"]
        .agg(["size", "mean"])
        .sort_values("size", ascending=False)
        .reset_index()
    )
    table.columns = [by, "Decisions", "Matched"]
    st.dataframe(
        table,
        hide_index=True,
        column_config={
            "Matched": st.column_config.ProgressColumn(
                format="percent", min_value=0.0, max_value=1.0
            )
        },
    )

    if st.button("Export to CSV", icon=":material/download:"):
        exported = export_decisions_csv(out_csv=EXPORT_CSV, db_path=PROGRESS_DB)
        st.success(f"Exported {exported} rows to `{EXPORT_CSV}`.")


def main() -> None:
    st.set_page_config(page_title="Poker Replayer", page_icon="♠", layout="wide")
    st.html(PAGE_CSS)

    if not CORPUS_DB.exists():
        st.warning(
            f"No hands indexed yet (`{CORPUS_DB}` is missing). "
            "Run `python scripts/build_corpus_index.py` first."
        )
        return

    pot_options, bucket_options = load_filter_options()
    with st.sidebar:
        st.header("What to practise")
        play_as = st.selectbox("Play as", [ANY_SEAT, ONLY_BOT])
        pot_type = st.selectbox(
            "Pot", pot_options, format_func=lambda x: POT_TYPE_TEXT.get(x, x)
        )
        flop_bucket = st.selectbox("Flop type", bucket_options, format_func=_texture_text)
        min_players = st.slider("Players on the flop, at least", 2, 6, 2)
        flop_search = st.text_input("Exact flop", placeholder="e.g. Kd7c2h")
        rows = load_corpus_rows(
            pot_type, flop_bucket, _flop_search_term(flop_search), min_players
        )
        st.caption(f"{len(rows):,} hands match")

    tab_play, tab_analytics = st.tabs(["Play", "My leaks"])
    with tab_play:
        if not rows:
            st.info("No hands match these filters. Try loosening one in the sidebar.")
        else:
            hand_ids = [r["hand_id"] for r in rows]
            if (
                st.session_state.get("hand_id") not in hand_ids
                or st.session_state.get("dealt_for") != play_as
            ):
                st.session_state["dealt_for"] = play_as
                _deal_next_hand(rows, play_as)
            players = json.loads(
                next(r for r in rows if r["hand_id"] == st.session_state["hand_id"])["players_json"]
            )
            pos_map = POS_LABELS_BY_COUNT.get(len(players), {})
            with st.sidebar.expander("Pick a specific hand"):
                st.selectbox("Hand", hand_ids, key="hand_id", on_change=_on_hand_or_seat_change)
                st.selectbox(
                    "Seat",
                    range(1, len(players) + 1),
                    key="hero_seat",
                    format_func=lambda s: f"{pos_map.get(s, s)}: {players[s - 1]}",
                    on_change=_on_hand_or_seat_change,
                )
                session_id = st.text_input(
                    "Session name",
                    value="default",
                    help="A spot counts once per session. Use a new name to be tested on it again.",
                )
            render_play_tab(rows, play_as, session_id)

    with tab_analytics:
        render_analytics_tab()


if __name__ == "__main__":
    main()
