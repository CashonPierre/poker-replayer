"""
Streamlit UI for the Pluribus NLHE replay, snap-back training, and leak analytics engine.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path
from statistics import median
from typing import Any

import duckdb
import pandas as pd
import streamlit as st

from core.drill import (
    SUIT_GLYPHS,
    basic_choices,
    bet_choices,
    describe_decision,
    fmt_bb,
    label_text,
    next_decision,
    pick_spot,
    pretty_cards,
    tell_story,
    watch_stops,
)
from core.flop_tagger import canonicalize_flop
from core.progress_store import (
    export_decisions_csv,
    fetch_decisions,
    log_decision,
    set_snap_back_mode,
)
from core.ranges import (
    BIG_BET,
    MIN_SIZES,
    SMALL_BET,
    STRENGTHS,
    Spot,
    bet_sizes,
    describe_spots,
    grid_hands,
    same_betting,
    similar_spots,
    size_split,
    winning_seats,
)
from core.replay_engine import (
    AGGRESSIVE_ACTIONS,
    DECISION_ACTIONS,
    build_replay_steps,
    grade_divergence,
    parse_actions_json,
    share_of_pot,
    validate_decision,
)

CORPUS_DB = Path("data/corpus_index.duckdb")
PROGRESS_DB = Path("data/user_progress.duckdb")
EXPORT_CSV = Path("data/exports/decision_logs.csv")

# Pluribus 6-max benchmark defaults: 50/100 blinds, 10,000 starting stacks (100 BB)
BB_SIZE = 100.0
SB_SIZE = 50.0
STARTING_STACK_CHIPS = 10000.0
BIG_BETS = "big"  # picker choice: every big bet, whatever the hand
WATCH_BUTTONS = 8  # hands offered per action before "Show all"
MIN_ROW_FOR_PERCENT = 10  # smaller table rows show counts: "5 of 5" claims less than "100%"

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
    all_hands: bool = False,
) -> list[dict[str, Any]]:
    """Hands that saw a flop and match the filters, or every hand with `all_hands`."""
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

    if all_hands:
        clauses, params = ["TRUE"], []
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


def load_hand(hand_id: str) -> dict[str, Any]:
    """One hand by id, whatever the sidebar filters are."""
    con = duckdb.connect(str(CORPUS_DB), read_only=True)
    try:
        cur = con.execute("SELECT * FROM hands WHERE hand_id = ?", [hand_id])
        return dict(zip([d[0] for d in cur.description], cur.fetchone()))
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


def _spots_version() -> tuple[float, ...]:
    """Changes whenever the index or the code that builds spots does."""
    sources = [CORPUS_DB, *sorted((Path(__file__).parent / "core").glob("*.py"))]
    return tuple(p.stat().st_mtime for p in sources)


@st.cache_resource(show_spinner="Reading how every hand was played…", max_entries=1)
def load_spots(version: tuple[float, ...]) -> list[Spot]:
    """
    Every decision in the corpus, including hands that ended preflop.
    `version` is only a cache key: without it, a running app keeps spots built by older code.
    """
    con = duckdb.connect(str(CORPUS_DB), read_only=True)
    try:
        cur = con.execute(
            "SELECT hand_id, num_players, players_json, pot_type, flop_bucket, "
            "actions_json, hole_cards_json FROM hands"
        )
        cols = [d[0] for d in cur.description]
        hands = [dict(zip(cols, row)) for row in cur.fetchall()]
    finally:
        con.close()
    spots: list[Spot] = []
    for hand in hands:
        num_players = int(hand["num_players"])
        steps = _build_steps(parse_actions_json(hand["actions_json"]), num_players)
        spots += describe_spots(hand, steps, POS_LABELS_BY_COUNT.get(num_players, {}))
    return spots


def _build_steps(actions: list[str], num_players: int) -> list[Any]:
    return build_replay_steps(
        actions,
        initial_pot=SB_SIZE + BB_SIZE,
        initial_committed={1: SB_SIZE, 2: BB_SIZE},
        starting_stacks=[STARTING_STACK_CHIPS] * num_players,
    )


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

    if step_idx < len(steps) and steps[step_idx].action_type == "DEAL_BOARD":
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
    hero_name: str = "You",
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
            player_name = hero_name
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

# A switch clicked with the mouse keeps the keyboard focus and would swallow the Enter shortcut.
RELEASE_FOCUS_JS = """
<script>
  if (!window.pokerReleaseFocus) {
    window.pokerReleaseFocus = true;
    document.addEventListener("click", (e) => {
      const toggle = e.detail > 0 && e.target.closest('button[role="radio"]');
      if (toggle) setTimeout(() => toggle.blur(), 0);
    }, true);  // capture: the switch stops the click from bubbling up
  }
</script>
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
WHOLE_HANDS, PREFLOP = "Whole hands", "Preflop"


def _texture_text(bucket: str) -> str:
    """'ace_high|two_tone|unpaired|connected' -> 'Ace high, two tone, unpaired, connected'."""
    if bucket == "ALL":
        return "Any flop"
    parts = [p.replace("_", " ") for p in bucket.split("|")]
    parts = [p for p in parts if p != "paired board"]  # already said by the pairing tag
    return ", ".join(parts).capitalize()


# --- Session state transitions. All run as widget callbacks, before the page redraws. ---


def _open_spot(hand_id: str, seat: int) -> None:
    st.session_state["watch"] = None
    st.session_state["left_at"] = None
    st.session_state["hand_id"] = hand_id
    st.session_state["hero_seat"] = seat
    st.session_state["step_idx"] = None  # the page starts at the hero's first decision
    st.session_state["feedback"] = None


def _deal_next_hand(rows: list[dict[str, Any]], play_as: str) -> None:
    played = st.session_state.setdefault("played", set())
    if st.session_state.get("hand_id"):
        played.add(st.session_state["hand_id"])
    preflop = st.session_state.get("practice") == PREFLOP
    player = BOT_NAME if play_as == ONLY_BOT else None
    spot = pick_spot(rows, player=player, avoid=played, preflop=preflop)
    if spot is None:  # nothing fits the seat preference; any seat beats an empty screen
        spot = pick_spot(rows, preflop=preflop) or (rows[0]["hand_id"], 1)
    _open_spot(*spot)


def _go_to_step(step_idx: int) -> None:
    st.session_state["step_idx"] = step_idx
    st.session_state["feedback"] = None


def _current_spot() -> tuple[str, int, int]:
    return tuple(st.session_state[k] for k in ("hand_id", "hero_seat", "step_idx"))


def _previous_answer(hand_ids: set[str]) -> tuple[str, int, int] | None:
    """The answer given before the one on screen, or the latest one if none is on screen."""
    spots = list(st.session_state.get("answers", {}))
    if st.session_state.get("feedback") and _current_spot() in spots:
        spots = spots[: spots.index(_current_spot())]
    return next((s for s in reversed(spots) if s[0] in hand_ids), None)


def _show_spot(spot: tuple[str, int, int], feedback: dict[str, Any] | None) -> None:
    for key, value in zip(("hand_id", "hero_seat", "step_idx"), spot):
        st.session_state[key] = value
    st.session_state["feedback"] = feedback


def _look_back(spot: tuple[str, int, int]) -> None:
    """Reopen an earlier answer, remembering where the hero left off."""
    if not st.session_state.get("left_at"):
        st.session_state["left_at"] = (_current_spot(), st.session_state["feedback"])
    _show_spot(spot, st.session_state["answers"][spot])


def _stop_looking_back() -> None:
    _show_spot(*st.session_state["left_at"])
    st.session_state["left_at"] = None


def _on_hand_or_seat_change() -> None:
    _open_spot(st.session_state["hand_id"], st.session_state["hero_seat"])


def _on_slider_change() -> None:
    _go_to_step(st.session_state["step_slider"])


def _mark_seen(seen_key: tuple[str, int], up_to: int) -> None:
    """Remember how much of the hand this hero has seen; earlier spots are no longer a test."""
    seen = st.session_state.setdefault("seen_steps", {})
    seen[seen_key] = max(seen.get(seen_key, 0), up_to)


def _watch_hand(spot: Spot, row_key: str) -> None:
    """Leave the quiz screen to watch another hand. The hero's own spot stays as it is."""
    hand = load_hand(spot.hand_id)
    steps = _build_steps(parse_actions_json(hand["actions_json"]), int(hand["num_players"]))
    players = json.loads(hand["players_json"])
    st.session_state["watch"] = {
        "hand_id": spot.hand_id,
        "seat": players.index(spot.player) + 1,
        "compared": spot.step_index,
        "at": watch_stops(steps, spot.step_index)[0],
        "keep": ["range_who", row_key],
    }
    # Every card is shown, so this hand can no longer be a fair test.
    st.session_state.setdefault("played", set()).add(spot.hand_id)
    for seat in range(1, len(players) + 1):
        _mark_seen((spot.hand_id, seat), len(steps))


def _watch_go(at: int) -> None:
    st.session_state["watch"]["at"] = at


def _keep_controls(keys: list[str]) -> None:
    """Set again the controls that are off screen; otherwise Streamlit resets them on return."""
    for key in keys:
        if key in st.session_state:
            st.session_state[key] = st.session_state[key]


def _stop_watching() -> None:
    _keep_controls(st.session_state["watch"]["keep"])
    st.session_state["watch"] = None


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
        "you": describe_decision(step, grading.user_action, amount),
        "pro": describe_decision(step, step.action_type, step.amount),
        "same_size": step.action_type not in AGGRESSIVE_ACTIONS or amount == step.amount,
        "amount": amount if grading.user_action in AGGRESSIVE_ACTIONS else None,
        "row_id": row_id,
        "revealed": False,
    }
    answers = st.session_state.setdefault("answers", {})
    spot = (*seen_key, step.index)
    answers.pop(spot, None)  # a retry moves to the end, so the order stays the order played
    answers[spot] = st.session_state["feedback"]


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


def _render_feedback(feedback: dict[str, Any], player_name: str, hand_goes_on: bool) -> None:
    headline = label_text(feedback["label"], player_name)
    if feedback["label"] == "EXACT_MATCH" and not feedback["same_size"]:
        headline = f"Same play as {player_name}, close in size"
    text = f"**{headline}.** You {feedback['you']}. In this hand, {player_name} {feedback['pro']}."
    if hand_goes_on and feedback["label"] != "EXACT_MATCH":
        text += f" The hand continues with {player_name}'s play."
    if feedback["row_id"] is None:
        text += " _(Practice only, not counted.)_"
    if feedback["label"] == "EXACT_MATCH":
        st.success(text, icon=":material/check_circle:")
    else:
        st.warning(text, icon=":material/compare_arrows:")


def _render_preflop_grid(spots: list[Spot], my_cards: str, names: dict[str, str]) -> None:
    """13x13 starting-hand chart, each cell split by how often the hand was raised, called or folded."""
    by_hand: dict[str, Counter] = {}
    for s in spots:
        by_hand.setdefault(s.cards, Counter())[s.action] += 1

    cells = []
    for row in grid_hands():
        for hand in row:
            counts = by_hand.get(hand, Counter())
            total = sum(counts.values())
            style, tip = "", f"{hand}: not seen here"
            if total:
                raised = 100 * counts["RAISE"] / total
                played = raised + 100 * counts["CALL"] / total
                style = (
                    f"background:linear-gradient(90deg,#c2410c {raised:.0f}%,"
                    f"#15803d {raised:.0f}% {played:.0f}%,#334155 {played:.0f}%);color:#fff"
                )
                parts = [f"{names[a]} {counts[a]}" for a in names if counts[a]]
                tip = f"{hand}: {', '.join(parts)} of {total}"
            mine = " mine" if hand == my_cards else ""
            cells.append(f'<div class="rc{mine}" style="{style}" title="{tip}">{hand}</div>')
    legend = "".join(
        f'<span><i style="background:{color}"></i>{names[action]}</span>'
        for action, color in (("RAISE", "#c2410c"), ("CALL", "#15803d"), ("FOLD", "#334155"))
        if action in names
    )
    st.html(
        f"""
        <style>
          .rgrid {{ display:grid; grid-template-columns:repeat(13,1fr); gap:2px; max-width:640px; }}
          .rc {{ font:600 11px/1 ui-sans-serif,system-ui,sans-serif; text-align:center;
                 padding:9px 0; border-radius:3px; background:rgba(128,128,128,.12);
                 color:rgba(128,128,128,.8); }}
          .rc.mine {{ outline:3px solid #facc15; outline-offset:-1px; }}
          .rlegend {{ display:flex; gap:16px; font-size:.85rem; margin-top:8px; }}
          .rlegend i {{ display:inline-block; width:11px; height:11px; border-radius:3px;
                        margin-right:5px; }}
          @media (max-width:520px) {{ .rc {{ font-size:8px; padding:6px 0; }} }}
        </style>
        <div class="rgrid">{"".join(cells)}</div>
        <div class="rlegend">{legend}<span><i style="border:2px solid #facc15"></i>Your hand</span></div>
        """
    )


def _size_line(
    spots: list[Spot], step: Any, my_amount: float | None, player_name: str, verb: str
) -> str:
    """How big the bets or raises were, next to the hero's and the original player's."""
    if not any(s.size is not None for s in spots):
        return ""
    sizes = bet_sizes(spots)
    preflop = step.street == "PREFLOP"
    if not sizes:
        text = f"Too few {verb}s here to say what size is usual."
    elif preflop:
        low, high = (sizes[round(q * (len(sizes) - 1))] for q in (0.1, 0.9))
        text = f"When they {verb}: usually to **{fmt_bb(median(sizes))}**"
        text += f", mostly {fmt_bb(low)} to {fmt_bb(high)}." if low < high else "."
    else:
        small, medium, big = size_split(sizes)
        text = (
            f"When they {verb}: small **{small:.0%}** · medium **{medium:.0%}** · big **{big:.0%}**."
        )

    amounts = {"You": my_amount}
    amounts[player_name] = step.amount if step.action_type in AGGRESSIVE_ACTIONS else None
    past = "bet" if verb == "bet" else "raised"
    told = [
        f"{who} {past} " + (f"to {fmt_bb(x)}" if preflop else f"{share_of_pot(step, x):.0%}")
        for who, x in amounts.items()
        if x is not None
    ]
    return f"{text} {', '.join(told)}." if told else text


def _render_strength_table(
    spots: list[Spot], my_strength: str, names: dict[str, str], exact: set[Spot]
) -> None:
    """
    One row per hand strength: how often each action was chosen, and with which hands.
    Hands in `exact` are highlighted.
    """

    def examples(group: list[Spot], action: str) -> str:
        counts = Counter(s.cards for s in group if s.action == action)
        ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
        marked = {s.cards for s in group if s.action == action and s in exact}
        return ", ".join(f"<mark>{c}</mark>" if c in marked else c for c, _ in ranked)

    def rate(count: int, total: int) -> str:
        if total < MIN_ROW_FOR_PERCENT:
            return f"{count} of {total}"
        share = f"{count / total:.0%}"
        return f'<div class="sbar"><i><b style="width:{share}"></b></i>{share}</div>'

    def usual_size(group: list[Spot]) -> str:
        sizes = bet_sizes(group)
        if sizes:
            return f"{median(sizes):.0%}"
        # Too few to call any size usual, so show what there is: the smallest and the largest.
        few = sorted(s.size for s in group if s.size is not None)
        return " to ".join(dict.fromkeys(f"{x:.0%}" for x in (few[:1] + few[-1:])))

    size_help = (
        "The middle size, as a share of the pot. "
        f"With fewer than {MIN_SIZES} bets: the smallest and the largest."
    )
    head = ["They held", "Times", *names.values()]
    head_html = "".join(f"<th>{h}</th>" for h in head)
    head_html += f'<th title="{size_help}">Usual size</th>'
    head_html += "".join(f"<th>Hands: {name.lower()}</th>" for name in names.values())

    rows = []
    for strength in STRENGTHS:
        group = [s for s in spots if s.strength == strength]
        mine = strength == my_strength
        if not group:
            if mine:
                rows.append(
                    f'<tr class="mine"><td>{strength} (you)</td><td>0</td>'
                    f'<td colspan="{2 * len(names) + 1}">Nobody else held this in a similar spot</td></tr>'
                )
            continue
        cells = [strength + (" (you)" if mine else ""), str(len(group))]
        cells += [rate(sum(s.action == a for s in group), len(group)) for a in names]
        cells.append(usual_size(group))
        html = "".join(f"<td>{c}</td>" for c in cells)
        html += "".join(f'<td class="hands">{examples(group, a)}</td>' for a in names)
        rows.append(f"<tr{' class=mine' if mine else ''}>{html}</tr>")
    st.html(
        f"""
        <style>
          .swrap {{ overflow-x:auto; border:1px solid rgba(128,128,128,.25); border-radius:8px; }}
          .stab {{ border-collapse:collapse; width:100%; font-size:.85rem; }}
          .stab th, .stab td {{ padding:8px 7px; text-align:left; white-space:nowrap;
                                border-bottom:1px solid rgba(128,128,128,.2); }}
          .stab tr:last-child td {{ border-bottom:0; }}
          .stab th {{ font-weight:400; opacity:.7; background:rgba(128,128,128,.08); }}
          .stab td.hands {{ white-space:normal; min-width:80px; }}
          .stab mark {{ background:rgba(37,99,235,.2); color:inherit; border-radius:4px;
                        padding:1px 4px; }}
          .stab tr.mine td {{ font-weight:600; background:rgba(250,204,21,.14); }}
          .sbar {{ display:flex; align-items:center; gap:6px; }}
          .sbar i {{ width:28px; height:6px; border-radius:3px; overflow:hidden;
                     background:rgba(128,128,128,.2); }}
          .sbar b {{ display:block; height:100%; background:#b8434a; }}
        </style>
        <div class="swrap"><table class="stab"><thead><tr>{head_html}</tr></thead>
        <tbody>{"".join(rows)}</tbody></table></div>
        """
    )


def _render_hands_behind(spots: list[Spot], mine: Spot, names: dict[str, str]) -> None:
    """The real hands behind the table, since a hand's strength depends on its board."""
    ranked = sorted(spots, key=lambda s: (STRENGTHS.index(s.strength), s.action, s.cards))
    with st.expander("See each hand with its board"):
        st.dataframe(
            pd.DataFrame(
                {
                    "Made": s.strength,
                    "Hand": pretty_cards("".join(s.hole)),
                    "Board": pretty_cards("".join(s.board)),
                    "Played": names[s.action],
                    "Size": s.size,
                    "Bet like yours": same_betting(s, mine),
                    "Player": s.player,
                    "Hand ID": s.hand_id,
                }
                for s in ranked
            ),
            hide_index=True,
            column_config={
                "Size": st.column_config.NumberColumn(format="percent", help="Share of the pot.")
            },
        )


def _render_watch_picker(
    spots: list[Spot], mine: Spot, names: dict[str, str], exact: set[Spot]
) -> None:
    """A button for each hand in one row of the table, or each big bet, to watch how it was played."""
    rows = [x for x in STRENGTHS if any(s.strength == x for s in spots)]
    big = [s for s in spots if s.size is not None and s.size > BIG_BET]
    big_label = f"All big {names['RAISE'].lower()}s ({len(big)})"
    row_key = f"watch_row_{mine.hand_id}_{mine.step_index}"
    if st.session_state.get(row_key) not in ([*rows, BIG_BETS] if big else rows):
        st.session_state[row_key] = mine.strength if mine.strength in rows else rows[0]
    st.markdown("##### Watch how they played it")
    choice = st.selectbox(
        "They held", [*rows, BIG_BETS] if big else rows, key=row_key, width=260,
        format_func=lambda x: big_label if x == BIG_BETS else x + (" (you)" if x == mine.strength else ""),
    )
    if choice == BIG_BETS:
        groups = {x: [s for s in big if s.strength == x] for x in rows}
    else:
        groups = {
            name: [s for s in spots if s.strength == choice and s.action == action]
            for action, name in names.items()
        }
    for name, group in groups.items():
        if not group:
            continue
        group.sort(key=lambda s: (-(s.size or 0), s.cards, s.hand_id))  # biggest bets first
        show_all = f"{row_key}_{choice}_{name}_all"
        shown = group if st.session_state.get(show_all) else group[:WATCH_BUTTONS]
        st.caption(f"{name} ({len(group)})")
        with st.container(horizontal=True, gap="xsmall", key=f"watch_{name}"):
            for s in shown:
                hole, board = pretty_cards("".join(s.hole)), pretty_cards("".join(s.board))
                st.button(
                    f"{hole} on {board}" + (f" · {s.size:.0%}" if s.size is not None else ""),
                    key=f"watch_{s.hand_id}_{s.step_index}",
                    icon=":material/star:" if s in exact else None,
                    on_click=_watch_hand, args=(s, row_key),
                )
            if len(shown) < len(group):
                st.button(
                    f"Show all {len(group)}", key=f"more_{name}", type="tertiary",
                    on_click=st.session_state.__setitem__, args=(show_all, True),
                )


def render_watch() -> None:
    """Another hand from the table, move by move, with every card face up."""
    watch = st.session_state["watch"]
    _keep_controls(watch["keep"])

    hand = load_hand(watch["hand_id"])
    actions = parse_actions_json(hand["actions_json"])
    players = json.loads(hand["players_json"])
    holes = json.loads(hand["hole_cards_json"])
    num_players = int(hand["num_players"])
    positions = POS_LABELS_BY_COUNT.get(num_players, {})
    steps = _build_steps(actions, num_players)
    stops = watch_stops(steps, watch["compared"])
    at, seat = watch["at"], watch["seat"]
    i = stops.index(at)
    step = steps[at]
    player = players[seat - 1]

    st.markdown(
        f"Watching **{player}**'s hand from **{positions.get(seat, seat)}** &nbsp;·&nbsp; "
        f"{POT_TYPE_TEXT.get(hand['pot_type'], hand['pot_type'])} &nbsp;·&nbsp; "
        f"Move {i + 1} of {len(stops)} &nbsp;·&nbsp; Not counted in your score"
    )
    latest = tell_story(steps[stops[i - 1] + 1 if i else 0 : at + 1], positions)
    st.html(f'<div class="story">{latest}</div>')

    board = _extract_board_cards(actions, at)
    so_far = steps[: at + 1]
    render_poker_table(
        num_players=num_players,
        players=players,
        hero_seat=seat,
        holes=holes,
        board_cards=board,
        steps=so_far,
        step_idx=len(so_far),
        street=step.street,
        pot_before=step.pot_before + step.delta,
        active_seat=None,
        reveal_all_holes=True,
        hero_name=player,
    )

    if at == watch["compared"]:
        st.info("This is the move counted in the table.", icon=":material/target:")
    last = i == len(stops) - 1
    if last:
        folded = _compute_table_state(so_far, len(so_far), num_players)[0]
        live = [s for s in range(1, num_players + 1) if s not in folded]
        winners = live
        if len(live) > 1:
            winners = winning_seats({s: holes[str(s)] for s in live}, board) if len(board) == 5 else []
        if winners:
            who = " and ".join(f"{players[s - 1]} ({positions.get(s, s)})" for s in winners)
            how = "everyone else folded" if len(live) == 1 else "best hand at showdown"
            st.success(f"**{who} {'split' if len(winners) > 1 else 'wins'} the pot**, {how}.")

    with st.container(horizontal=True, key="watch_controls"):
        if not last:
            st.button(
                "Next", key="watch_next", type="primary", shortcut="Right",
                on_click=_watch_go, args=(stops[i + 1],),
            )
        st.button(
            "Previous", key="watch_previous", disabled=i == 0, shortcut="Left",
            on_click=_watch_go, args=(stops[max(0, i - 1)],),
        )
        if at != watch["compared"]:
            st.button(
                "Jump to the move in the table", key="watch_jump",
                on_click=_watch_go, args=(watch["compared"],),
            )
        st.button(
            "Back to my hand", key="watch_stop", icon=":material/undo:",
            type="primary" if last else "secondary", shortcut="B",
            on_click=_stop_watching,
        )
    st.caption(f"So far: {tell_story(so_far, positions)}")


def render_ranges(
    hand: dict[str, Any],
    steps: list[Any],
    step: Any,
    positions: dict[int, str],
    my_amount: float | None,
    player_name: str,
) -> None:
    """What other hands were played which way in spots like this one."""
    mine = next(
        (s for s in describe_spots(hand, steps, positions) if s.step_index == step.index), None
    )
    if mine is None:
        return
    st.markdown("##### What they play this way")
    who = st.segmented_control(
        "Whose hands", ["Everyone", BOT_NAME], default="Everyone", required=True,
        key="range_who", label_visibility="collapsed",
    )
    pool = load_spots(_spots_version())
    if who == BOT_NAME:
        pool = [s for s in pool if s.player == BOT_NAME]
    spots, description = similar_spots(mine, pool)
    if not spots:
        st.caption("No similar spots in the data.")
        return

    facing_bet = step.facing > step.committed
    names = {
        "RAISE": "Raise" if step.facing > 0 else "Bet",
        "CALL": "Call" if facing_bet else "Check",
    }
    if facing_bet:
        names["FOLD"] = "Fold"
    totals = Counter(s.action for s in spots)
    summary = " · ".join(f"**{names[a]} {totals[a] / len(spots):.0%}**" for a in names)
    st.markdown(f"{summary} &nbsp; across {len(spots):,} decisions")
    size_line = _size_line(spots, step, my_amount, player_name, names["RAISE"].lower())
    if size_line:
        st.markdown(size_line)
    warning = " Very few examples, so treat this as a hint." if len(spots) < 40 else ""
    st.caption(
        f"Matched on: {description}. The hand you're playing is not counted.{warning} "
        "This is what's common, not proof of what's best."
    )

    if step.street == "PREFLOP":
        _render_preflop_grid(spots, mine.cards, names)
    else:
        same = {s for s in spots if same_betting(s, mine)}
        exact = set() if len(same) == len(spots) else same  # marking every hand would say nothing
        if exact:
            st.markdown(
                f":blue-background[Highlighted]: {len(same)} of {len(spots)} hands were bet exactly "
                "like yours after the flop, move for move. Sizes may differ."
            )
        elif same:
            st.markdown("All of these were bet exactly like yours after the flop. Sizes may differ.")
        else:
            st.markdown("None of these were bet exactly like yours after the flop.")
        _render_strength_table(spots, mine.strength, names, exact)
        st.caption(
            "Each hand is rated on its own board, so 77 can be a full house in one hand "
            "and a weaker pair in another. Sizes are a share of the pot: small is up to "
            f"{SMALL_BET:.0%}, big is over {BIG_BET:.0%}. Rows with fewer than {MIN_SIZES} bets show "
            "the smallest and largest size instead of the usual one."
        )
        _render_watch_picker(spots, mine, names, exact)
        _render_hands_behind(spots, mine, names)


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
    player_name = players[hero_seat - 1] if hero_seat <= len(players) else "the original player"
    steps = _build_steps(actions, num_players)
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
    # Cards turn over when asked for, or once the hero has nothing left to decide.
    hero_done = following is None and (bool(feedback) or not is_hero_turn)
    reveal_all_holes = hero_done or bool(feedback and feedback["revealed"])
    if hand_over:
        _mark_seen(seen_key, last_step + 1)

    # Header: who you are, plus only what a player at the table would know by now.
    flop_step = next((s.index for s in steps if s.action_type == "DEAL_BOARD"), last_step + 1)
    facts = [f"Playing **{player_name}**'s hand from **{position}**"]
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

    looking_back = bool(st.session_state.get("left_at"))
    earlier = _previous_answer({r["hand_id"] for r in rows})

    def previous_answer_button() -> None:
        if earlier is not None:
            st.button(
                "Previous answer", key="previous_answer", shortcut="B", type="tertiary",
                icon=":material/undo:", on_click=_look_back, args=(earlier,),
            )

    problem = st.session_state.pop("problem", None)
    if problem:
        st.error(problem)

    if feedback:
        _render_feedback(feedback, player_name, hand_goes_on=following is not None)
        # In preflop practice Enter deals the next hand as soon as the preflop part is over.
        preflop_done = (
            st.session_state.get("practice") == PREFLOP
            and step.street == "PREFLOP"
            and (following is None or steps[following].street != "PREFLOP")
        )
        next_first = preflop_done or step_idx == last_step
        look = {"type": "primary", "shortcut": "Enter"}
        if next_first:  # Enter belongs to "Next hand" here
            look = {"shortcut": "E" if following is None else "P"}
        if looking_back:
            st.caption("You are looking back at an earlier answer. Your place is kept.")
        with st.container(horizontal=True, key="after_decision"):
            if looking_back:
                st.button(
                    "Return to where I was", key="return", type="primary", shortcut="Enter",
                    on_click=_stop_looking_back,
                )
            else:
                if next_first:
                    next_hand_button(primary=True)
                if following is not None:
                    st.button(
                        "Play the flop" if preflop_done else "Continue", key="continue",
                        on_click=_go_to_step, args=(following,), **look,
                    )
                elif step_idx < last_step:
                    st.button(
                        "See how it ended", key="continue",
                        on_click=_go_to_step, args=(last_step,), **look,
                    )
                if not next_first:
                    next_hand_button(primary=False)
            previous_answer_button()
            if not reveal_all_holes:
                st.button(
                    "Show all cards", key="reveal", type="tertiary",
                    help="Later decisions in this hand won't count.",
                    on_click=_reveal_cards, args=(seen_key, last_step),
                )
        render_ranges(hand, steps, step, pos_map, feedback.get("amount"), player_name)
    elif is_hero_turn:
        if st.session_state["seen_steps"][seen_key] > step_idx:
            st.caption("You have already seen this answer, so this attempt won't count.")
        _render_choices(step, (hand, step, hero_seat, position, session_id))
        previous_answer_button()
    else:
        with st.container(horizontal=True, key="after_decision"):
            if following is not None:
                st.button(
                    "Go to my next decision", key="continue", type="primary", shortcut="Enter",
                    on_click=_go_to_step, args=(following,),
                )
            next_hand_button(primary=following is None)
            previous_answer_button()

    if looking_back:  # stepping through the hand from here would lose the hero's place
        return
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
            st.caption("This step is your decision, so the original play is hidden.")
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
    col2.metric("Matched the original play", f"{df['matched'].mean():.0%}")
    col3.metric("Hands played", df["hand_id"].nunique())
    if len(df) < 50:
        st.caption(
            "Small sample: these numbers move a lot until you have around 50 decisions."
        )

    if not misses.empty:
        st.markdown("##### Where you played differently")
        counts = misses["divergence_label"].map(label_text).value_counts()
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
    preflop = df["street"] == "PREFLOP"  # the pot and flop were not known yet
    group_names = {
        "Street": df["street"].str.title(),
        "Position": df["hero_position"],
        "Pot type": df["pot_type"].map(lambda x: POT_TYPE_TEXT.get(x, x)).mask(
            preflop, "Before the flop"
        ),
        "Flop": df["flop_bucket"].map(_texture_text).mask(preflop, "Before the flop"),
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
    st.html(RELEASE_FOCUS_JS, unsafe_allow_javascript=True)

    if not CORPUS_DB.exists():
        st.warning(
            f"No hands indexed yet (`{CORPUS_DB}` is missing). "
            "Run `python scripts/build_corpus_index.py` first."
        )
        return

    pot_options, bucket_options = load_filter_options()
    with st.sidebar:
        st.header("What to practise")
        practice = st.segmented_control(
            "Practise", [WHOLE_HANDS, PREFLOP], default=WHOLE_HANDS, required=True, key="practice",
        )
        preflop = practice == PREFLOP
        play_as = st.selectbox(
            "Play as", [ANY_SEAT, ONLY_BOT],
            format_func=lambda x: "Anyone at the table" if preflop and x == ANY_SEAT else x,
        )
        if preflop:
            rows = load_corpus_rows("ALL", "ALL", "", 2, all_hands=True)
            st.caption("Any hand can come up, so most should be folded, as at a real table.")
        else:
            st.caption("Only hands that reach the flop, so folding preflop is never the answer.")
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
                or st.session_state.get("dealt_for") != (practice, play_as)
            ):
                st.session_state["dealt_for"] = (practice, play_as)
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
            if st.session_state.get("watch"):
                render_watch()
            else:
                render_play_tab(rows, play_as, session_id)

    with tab_analytics:
        render_analytics_tab()


if __name__ == "__main__":
    main()
