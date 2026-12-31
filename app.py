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
import streamlit.components.v1 as components

from core.progress_store import (
    export_decisions_csv,
    fetch_leak_summary,
    log_decision,
)
from core.replay_engine import (
    apply_snap_back_continuation,
    build_replay_steps,
    grade_divergence,
    parse_actions_json,
)

CORPUS_DB = Path("data/corpus_index.duckdb")
PROGRESS_DB = Path("data/user_progress.duckdb")
EXPORT_CSV = Path("data/exports/decision_logs.csv")

# Pluribus 6-max benchmark defaults: 50/100 blinds, 10,000 starting stacks (100 BB)
BB_SIZE = 100.0
SB_SIZE = 50.0
STARTING_STACK_CHIPS = 10000.0
DECISION_ACTIONS = {"FOLD", "CHECK", "CALL", "BET", "RAISE", "ALL_IN"}

SUIT_GLYPHS = {"s": "♠", "h": "♥", "d": "♦", "c": "♣"}
POS_LABELS_BY_COUNT: dict[int, dict[int, str]] = {
    2: {1: "BTN/SB", 2: "BB"},
    3: {1: "SB", 2: "BB", 3: "BTN"},
    4: {1: "SB", 2: "BB", 3: "CO", 4: "BTN"},
    5: {1: "SB", 2: "BB", 3: "UTG", 4: "CO", 5: "BTN"},
    6: {1: "SB", 2: "BB", 3: "UTG", 4: "HJ", 5: "CO", 6: "BTN"},
}


def _fmt_bb(chips: float, bb_size: float = BB_SIZE) -> str:
    bb = chips / bb_size
    formatted = f"{bb:.2f}".rstrip("0").rstrip(".")
    return f"{formatted} BB"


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
        last_action[1] = f"SB {_fmt_bb(SB_SIZE)}"
        last_action[2] = f"BB {_fmt_bb(BB_SIZE)}"

    for s in steps[:step_idx]:
        if s.action_type == "DEAL_BOARD":
            street_bets.clear()
            last_action.clear()
            continue

        seat = s.actor_seat
        if seat is None:
            continue

        prev_committed = street_bets.get(seat, 0.0)

        if s.action_type == "FOLD":
            folded.add(seat)
            last_action[seat] = "FOLD"
        elif s.action_type == "CHECK":
            last_action[seat] = "CHECK"
        elif s.action_type == "CALL":
            target = max(street_bets.values(), default=0.0)
            delta = max(0.0, target - prev_committed)
            stacks[seat] = max(0.0, stacks.get(seat, STARTING_STACK_CHIPS) - delta)
            street_bets[seat] = target
            last_action[seat] = f"CALL {_fmt_bb(target)}" if target > 0 else "CALL"
        elif s.action_type in ("BET", "RAISE", "ALL_IN"):
            delta = max(0.0, s.amount - prev_committed)
            stacks[seat] = max(0.0, stacks.get(seat, STARTING_STACK_CHIPS) - delta)
            street_bets[seat] = s.amount
            verb = "ALL-IN" if s.action_type == "ALL_IN" else s.action_type
            last_action[seat] = f"{verb} {_fmt_bb(s.amount)}"
            if s.street == "PREFLOP":
                live_pfa_seat = seat

    if steps and steps[step_idx].action_type == "DEAL_BOARD":
        street_bets.clear()
        last_action.clear()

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
    max_street_bet = max(street_bets.values(), default=0.0)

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

        bx = 50.0 + 24.5 * math.cos(rad)
        by = 50.0 + 20.0 * math.sin(rad)

        raw_cards = holes.get(str(seat), holes.get(seat, []))
        cards = (
            [raw_cards]
            if isinstance(raw_cards, str) and raw_cards
            else list(raw_cards or [])
        )
        show_cards = (seat == hero_seat) or reveal_all_holes

        if show_cards and cards:
            cards_html = "".join(_render_card_html(c, small=True) for c in cards[:2])
        else:
            cards_html = _render_card_html("", face_down=True, small=True) * 2

        player_name = (
            players[seat - 1] if 0 <= seat - 1 < len(players) else f"Seat {seat}"
        )
        pos_label = pos_map.get(seat, f"P{seat}")
        is_folded = seat in folded
        is_active = active_seat == seat

        badges = [f'<span class="pos">{pos_label}</span>']
        if seat == hero_seat:
            badges.append('<span class="tag hero">HERO</span>')
        if live_pfa_seat == seat:
            badges.append('<span class="tag pfa">PFA</span>')
        if seat == btn_seat:
            badges.append('<span class="dealer-btn">D</span>')

        if is_active:
            to_call = max(0.0, max_street_bet - street_bets.get(seat, 0.0))
            status_text = (
                f"TO ACT · Call {_fmt_bb(to_call)}"
                if to_call > 0
                else "TO ACT · Check/Bet"
            )
        else:
            status_text = last_action.get(seat, "WAITING")

        stack_text = _fmt_bb(stacks.get(seat, STARTING_STACK_CHIPS))
        state_cls = " active" if is_active else (" folded" if is_folded else "")

        seats_markup.append(
            f"""
            <div class="seat-pod{state_cls}" style="left:{sx:.2f}%; top:{sy:.2f}%;">
              <div class="hole-row">{cards_html}</div>
              <div class="hud-plate">
                <div class="hud-top">
                  <span class="pname">p{seat} · {player_name[:9]}</span>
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
                  <span class="chip-dot"></span>{_fmt_bb(bet_amt)}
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
      * {{ box-sizing: border-box; }}
      body {{ margin: 0; padding: 0; background: transparent; font-family: ui-sans-serif, system-ui, -apple-system, sans-serif; }}
      .stage {{
        position: relative;
        width: 100%;
        height: 525px;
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
        width: 166px;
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
      .tag.hero {{ background: #38bdf8; }}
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
    </style>
    <div class="stage">
      <div class="rail">
        <div class="felt"></div>
      </div>
      <div class="center-hud">
        <div class="pot-banner">{street} · POT {_fmt_bb(pot_before)}</div>
        <div class="board-row">{"".join(board_slots)}</div>
      </div>
      {"".join(bets_markup)}
      {"".join(seats_markup)}
    </div>
    """
    components.html(html, height=540)


def main() -> None:
    st.set_page_config(page_title="Pluribus NLHE Replayer", layout="wide")
    st.title("Pluribus NLHE Replay & Leak Analytics")

    if not CORPUS_DB.exists():
        st.warning(
            f"Corpus index not found at `{CORPUS_DB}`. Run `scripts/build_corpus_index.py` first."
        )

    pot_options, bucket_options = load_filter_options()

    with st.sidebar:
        st.header("Corpus Filters")
        pot_type = st.selectbox("Pot Formation", pot_options)
        flop_bucket = st.selectbox("Flop Texture Bucket", bucket_options)
        canonical_flop = st.text_input("Canonical Flop Filter", placeholder="e.g. As9s2h")
        min_players = st.slider("Min Players Seeing Flop", 2, 6, 2)
        session_id = st.text_input("Session ID", value="default")
        hide_pro_on_hero = st.checkbox("Hide Pro Action on Hero's Turn", value=True)

    tab_replay, tab_analytics = st.tabs(["Replay & Snap-Back", "Leak Analytics"])

    with tab_replay:
        rows = load_corpus_rows(pot_type, flop_bucket, canonical_flop, min_players)
        if not rows:
            st.info("No indexed hands match the current filters.")
        else:
            hand_ids = [r["hand_id"] for r in rows]
            selected_id = st.selectbox("Select Hand", hand_ids)
            hand = next(r for r in rows if r["hand_id"] == selected_id)

            actions = parse_actions_json(hand["actions_json"])
            holes = json.loads(hand["hole_cards_json"])
            players = json.loads(hand["players_json"])
            num_players = int(hand["num_players"])
            pos_map = POS_LABELS_BY_COUNT.get(num_players, {})
            initial_blinds = {1: SB_SIZE, 2: BB_SIZE} if num_players >= 2 else {}
            steps = build_replay_steps(
                actions,
                initial_pot=SB_SIZE + BB_SIZE,
                initial_committed=initial_blinds,
                starting_stacks=[STARTING_STACK_CHIPS] * num_players,
            )

            col_meta1, col_meta2, col_meta3, col_meta4 = st.columns(4)
            col_meta1.metric("Pot Type", hand["pot_type"])
            col_meta2.metric("Canonical Flop", hand["canonical_flop"])
            col_meta3.metric("Players Flop", hand["players_saw_flop"])
            pfa_num = int(hand["pfa_seat"]) if hand["pfa_seat"] is not None else None
            pfa_display = f"p{pfa_num} ({pos_map.get(pfa_num, '')})" if pfa_num else "-"
            col_meta4.metric("Final Preflop PFA", pfa_display)

            hero_seat = st.selectbox(
                "Hero Seat",
                options=list(range(1, num_players + 1)),
                format_func=lambda s: f"p{s} ({pos_map.get(s, f'Seat {s}')}) — {players[s - 1] if s - 1 < len(players) else ''}",
                index=0,
            )

            if (
                "step_idx" not in st.session_state
                or st.session_state.get("active_hand") != selected_id
                or st.session_state.get("active_hero") != int(hero_seat)
            ):
                st.session_state["active_hand"] = selected_id
                st.session_state["active_hero"] = int(hero_seat)
                first_hero = next(
                    (
                        s.index
                        for s in steps
                        if s.actor_seat == int(hero_seat)
                        and s.action_type in DECISION_ACTIONS
                    ),
                    0,
                )
                st.session_state["step_idx"] = first_hero
                st.session_state["reveal_all_holes"] = False
                st.session_state["last_grading"] = None

            max_step = max(0, len(steps) - 1)
            nav1, nav2, nav3, nav4 = st.columns(4)
            if nav1.button("⏮ Deal (Step 0)", width="stretch"):
                st.session_state["step_idx"] = 0
                st.rerun()
            if nav2.button("◀ Prev Step", width="stretch"):
                st.session_state["step_idx"] = max(0, st.session_state["step_idx"] - 1)
                st.rerun()
            if nav3.button("▶ Next Step", width="stretch"):
                st.session_state["step_idx"] = min(max_step, st.session_state["step_idx"] + 1)
                st.rerun()
            if nav4.button("⏭ Next Hero Turn", width="stretch"):
                nxt = next(
                    (
                        s.index
                        for s in steps
                        if s.index > st.session_state["step_idx"]
                        and s.actor_seat == int(hero_seat)
                        and s.action_type in DECISION_ACTIONS
                    ),
                    None,
                )
                if nxt is not None:
                    st.session_state["step_idx"] = nxt
                    st.rerun()

            step_idx = st.slider(
                "Replay Step",
                0,
                max_step,
                value=min(st.session_state["step_idx"], max_step),
            )
            st.session_state["step_idx"] = step_idx
            current_step = steps[step_idx]

            st.subheader(
                f"Street: {current_step.street} | Pot Before: {_fmt_bb(current_step.pot_before)}"
            )
            is_hero_turn = current_step.actor_seat == int(hero_seat)
            if is_hero_turn and hide_pro_on_hero:
                st.caption("Pro Action: `Hidden while it is Hero's turn (submit decision or uncheck in sidebar)`")
            else:
                amt_str = f" · {_fmt_bb(current_step.amount)}" if current_step.amount > 0 else ""
                st.caption(
                    f"Pro Action: `{current_step.raw_action}` ({current_step.action_type}{amt_str})"
                )

            board_cards = _extract_board_cards(actions, step_idx)
            render_poker_table(
                num_players=num_players,
                players=players,
                hero_seat=int(hero_seat),
                holes=holes,
                board_cards=board_cards,
                steps=steps,
                step_idx=step_idx,
                street=current_step.street,
                pot_before=current_step.pot_before,
                active_seat=current_step.actor_seat,
                reveal_all_holes=bool(st.session_state["reveal_all_holes"]),
            )

            if st.session_state["reveal_all_holes"]:
                with st.expander("Revealed All Hole Cards", expanded=False):
                    st.json(holes)

            st.markdown("#### Grade Your Decision vs. Pro")
            c1, c2, c3 = st.columns(3)
            user_action = c1.selectbox(
                "Your Action",
                ["FOLD", "CHECK", "CALL", "BET", "RAISE", "ALL_IN"],
            )
            user_amount_bb = c2.number_input(
                "Your Amount (BB)", min_value=0.0, value=0.0, step=0.5
            )
            snap_mode = c3.selectbox(
                "On Divergence Snap-Back", ["adopt_pro", "reveal_hand"]
            )

            if st.button("Submit & Grade Decision"):
                is_postflop = current_step.street != "PREFLOP"
                user_amount_chips = user_amount_bb * BB_SIZE
                pro_sizing_amt = (
                    current_step.delta if current_step.delta > 0 else current_step.amount
                )
                grading = grade_divergence(
                    user_action_type=user_action,
                    pro_action_type=current_step.action_type,
                    pot_before=current_step.pot_before,
                    user_amount=user_amount_chips,
                    pro_amount=pro_sizing_amt,
                    user_all_in=(user_action == "ALL_IN"),
                    pro_all_in=(current_step.action_type == "ALL_IN"),
                    is_postflop=is_postflop,
                )
                snap = apply_snap_back_continuation(steps, step_idx, mode=snap_mode)

                log_decision(
                    {
                        "session_id": session_id,
                        "hand_id": hand["hand_id"],
                        "street": current_step.street,
                        "hero_seat": hero_seat,
                        "hero_position": pos_map.get(int(hero_seat), f"p{hero_seat}"),
                        "pot_type": hand["pot_type"],
                        "flop_bucket": hand["flop_bucket"],
                        "canonical_flop": hand["canonical_flop"],
                        "step_index": step_idx,
                        "user_action": user_action,
                        "pro_action": current_step.action_type,
                        "user_bucket": grading.user_bucket,
                        "pro_bucket": grading.pro_bucket,
                        "divergence_label": grading.label,
                        "snap_back_mode": snap_mode,
                        "pot_before": current_step.pot_before,
                    },
                    db_path=PROGRESS_DB,
                )

                st.session_state["last_grading"] = grading.__dict__
                st.session_state["reveal_all_holes"] = snap["reveal_all_holes"]
                st.session_state["step_idx"] = snap["next_index"]
                st.rerun()

            if st.session_state.get("last_grading"):
                g = st.session_state["last_grading"]
                st.info(f"**{g['label']}** — {g['notes']}")

            with st.expander("Full Hand Timeline (Spoiler)", expanded=False):
                timeline_rows = []
                for s in steps:
                    row = dict(s.__dict__)
                    row["amount_bb"] = _fmt_bb(s.amount) if s.amount > 0 else "-"
                    row["pot_before_bb"] = _fmt_bb(s.pot_before)
                    timeline_rows.append(row)
                st.dataframe(pd.DataFrame(timeline_rows), width="stretch", hide_index=True)

    with tab_analytics:
        summary = fetch_leak_summary(db_path=PROGRESS_DB)
        if not summary:
            st.info("No logged decisions in `data/user_progress.duckdb` yet.")
        else:
            df = pd.DataFrame(
                summary,
                columns=["pot_type", "flop_bucket", "divergence_label", "total"],
            )
            st.dataframe(df, width="stretch", hide_index=True)
            st.bar_chart(df, x="divergence_label", y="total")

            if st.button("Export Decisions CSV"):
                exported = export_decisions_csv(out_csv=EXPORT_CSV, db_path=PROGRESS_DB)
                st.success(f"Exported {exported} rows to `{EXPORT_CSV}`.")


if __name__ == "__main__":
    main()