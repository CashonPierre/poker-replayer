"""
Streamlit UI for the Pluribus NLHE replay, snap-back training, and leak analytics engine.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd
import streamlit as st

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
            LIMIT 500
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
            steps = build_replay_steps(actions, initial_pot=150.0)

            col_meta1, col_meta2, col_meta3, col_meta4 = st.columns(4)
            col_meta1.metric("Pot Type", hand["pot_type"])
            col_meta2.metric("Canonical Flop", hand["canonical_flop"])
            col_meta3.metric("Players Flop", hand["players_saw_flop"])
            col_meta4.metric("PFA Seat", hand["pfa_seat"] or "-")

            hero_seat = st.selectbox(
                "Hero Seat",
                options=list(range(1, int(hand["num_players"]) + 1)),
                index=0,
            )

            if "step_idx" not in st.session_state or st.session_state.get("active_hand") != selected_id:
                st.session_state["active_hand"] = selected_id
                st.session_state["step_idx"] = 0
                st.session_state["reveal_all_holes"] = False
                st.session_state["last_grading"] = None

            step_idx = st.slider(
                "Replay Step",
                0,
                max(0, len(steps) - 1),
                value=min(st.session_state["step_idx"], max(0, len(steps) - 1)),
            )
            st.session_state["step_idx"] = step_idx
            current_step = steps[step_idx]

            st.subheader(f"Street: {current_step.street} | Pot Before: {current_step.pot_before:.1f}")
            st.caption(f"Pro Action: `{current_step.raw_action}` ({current_step.action_type})")

            hero_cards = holes.get(str(hero_seat), holes.get(hero_seat, []))
            st.write(f"**Hero (p{hero_seat}) Hole Cards:** `{', '.join(hero_cards) or 'Hidden'}`")
            if st.session_state["reveal_all_holes"]:
                st.write("**Revealed Opponent Hole Cards:**")
                st.json(holes)

            st.markdown("#### Grade Your Decision vs. Pro")
            c1, c2, c3 = st.columns(3)
            user_action = c1.selectbox(
                "Your Action",
                ["CHECK", "BET", "RAISE", "CALL", "FOLD", "ALL_IN"],
            )
            user_amount = c2.number_input("Your Amount", min_value=0.0, value=0.0, step=10.0)
            snap_mode = c3.selectbox("On Divergence Snap-Back", ["adopt_pro", "reveal_hand"])

            if st.button("Submit & Grade Decision"):
                is_postflop = current_step.street != "PREFLOP"
                grading = grade_divergence(
                    user_action_type=user_action,
                    pro_action_type=current_step.action_type,
                    pot_before=current_step.pot_before,
                    user_amount=user_amount,
                    pro_amount=current_step.amount,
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
                        "hero_position": f"p{hero_seat}",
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

            st.markdown("#### Timeline")
            timeline_df = pd.DataFrame([s.__dict__ for s in steps])
            st.dataframe(timeline_df, use_container_width=True, hide_index=True)

    with tab_analytics:
        summary = fetch_leak_summary(db_path=PROGRESS_DB)
        if not summary:
            st.info("No logged decisions in `data/user_progress.duckdb` yet.")
        else:
            df = pd.DataFrame(
                summary,
                columns=["pot_type", "flop_bucket", "divergence_label", "total"],
            )
            st.dataframe(df, use_container_width=True, hide_index=True)
            st.bar_chart(df, x="divergence_label", y="total")

            if st.button("Export Decisions CSV"):
                exported = export_decisions_csv(out_csv=EXPORT_CSV, db_path=PROGRESS_DB)
                st.success(f"Exported {exported} rows to `{EXPORT_CSV}`.")


if __name__ == "__main__":
    main()