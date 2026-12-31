"""
Unit tests for replay state machine, sizing buckets, divergence grading,
snap-back continuation, and isolated user_progress.duckdb logging.
"""

from pathlib import Path
import unittest
import shutil
import tempfile

from core.progress_store import export_decisions_csv, fetch_leak_summary, log_decision
from core.replay_engine import (
    apply_snap_back_continuation,
    build_replay_steps,
    classify_sizing_bucket,
    grade_divergence,
    legal_actions,
    validate_decision,
)


class TestReplayEngine(unittest.TestCase):
    def test_sizing_buckets(self):
        self.assertEqual(classify_sizing_bucket(30.0, 100.0), "Small")
        self.assertEqual(classify_sizing_bucket(66.0, 100.0), "Medium")
        self.assertEqual(classify_sizing_bucket(100.0, 100.0), "Large")
        self.assertEqual(classify_sizing_bucket(150.0, 100.0), "Overbet")

    def test_build_replay_steps_and_pot_progression(self):
        actions = [
            "d dh p1 AsKs",
            "d dh p2 9c8c",
            "p1 cbr 250",
            "p2 cc",
            "d db Ts9s2d",
            "p1 cbr 180",
            "p2 cc",
        ]
        steps = build_replay_steps(actions, initial_pot=150.0)
        flop_bets = [s for s in steps if s.street == "FLOP" and s.action_type == "BET"]
        self.assertEqual(len(flop_bets), 1)
        self.assertEqual(flop_bets[0].pot_before, 650.0)
        self.assertEqual(flop_bets[0].sizing_bucket, "Small")

    def test_divergence_grading_matrix(self):
        self.assertEqual(
            grade_divergence("BET", "BET", 100.0, 66.0, 66.0).label,
            "EXACT_MATCH",
        )
        self.assertEqual(
            grade_divergence("BET", "BET", 100.0, 33.0, 100.0).label,
            "SIZING_DIFF_UNDERSIZED",
        )
        self.assertEqual(
            grade_divergence("CHECK", "BET", 100.0, 0.0, 75.0).label,
            "PASSIVE_MISSED_AGGRESSION",
        )
        self.assertEqual(
            grade_divergence("FOLD", "CALL", 100.0).label,
            "PASSIVE_OVERFOLD",
        )
        self.assertEqual(
            grade_divergence("CALL", "FOLD", 100.0).label,
            "LOOSE_STATION",
        )
        self.assertEqual(
            grade_divergence("BET", "CHECK", 100.0, 120.0, 0.0).label,
            "AGGRESSIVE_OVERBLUFF_OR_THIN",
        )

    def test_snap_back_and_progress_store(self):
        actions = ["d dh p1 AsKs", "p1 cbr 250", "d db Ts9s2d", "p1 cbr 180"]
        steps = build_replay_steps(actions, initial_pot=150.0)

        adopt = apply_snap_back_continuation(steps, 1, mode="adopt_pro")
        self.assertFalse(adopt["reveal_all_holes"])
        self.assertEqual(adopt["next_index"], 2)

        reveal = apply_snap_back_continuation(steps, 1, mode="reveal_hand")
        self.assertTrue(reveal["reveal_all_holes"])

        tmp_dir = Path("tests/.tmp_progress")
        tmp_dir.mkdir(parents=True, exist_ok=True)
        db_path = tmp_dir / "user_progress.duckdb"
        csv_path = tmp_dir / "exports" / "decision_logs.csv"
        try:
            log_decision(
                {
                    "session_id": "s1",
                    "hand_id": "h1",
                    "street": "FLOP",
                    "hero_seat": 1,
                    "hero_position": "BTN",
                    "pot_type": "SRP",
                    "flop_bucket": "ace_high|two_tone|unpaired|disconnected",
                    "canonical_flop": "As9s2h",
                    "step_index": 3,
                    "user_action": "CHECK",
                    "pro_action": "BET",
                    "user_bucket": None,
                    "pro_bucket": "Small",
                    "divergence_label": "PASSIVE_MISSED_AGGRESSION",
                    "snap_back_mode": "adopt_pro",
                    "pot_before": 650.0,
                },
                db_path=db_path,
            )
            summary = fetch_leak_summary(db_path=db_path)
            self.assertEqual(len(summary), 1)
            self.assertEqual(summary[0][3], 1)

            exported = export_decisions_csv(out_csv=csv_path, db_path=db_path)
            self.assertEqual(exported, 1)
            self.assertTrue(csv_path.exists())
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    def test_real_pluribus_shorthand_actions(self) -> None:
        actions = [
            "d dh p1 3cQs",
            "d dh p2 Kc3s",
            "d dh p3 AdQh",
            "d dh p4 6c6s",
            "d dh p5 5h7c",
            "d dh p6 Qd2h",
            "p3 cbr 200",
            "p4 cbr 625",
            "p5 f",
            "p6 f",
            "p1 f",
            "p2 f",
            "p3 cc",
            "d db 6h5dJc",
            "p3 cc",
            "p4 cbr 600",
            "p3 cc",
            "p3 sm AdQh",
            "p4 sm 6c6s",
        ]
        steps = build_replay_steps(
            actions,
            initial_pot=150.0,
            initial_committed={1: 50.0, 2: 100.0},
        )
        assert steps[6].action_type == "RAISE"   # UTG open-raise over BB
        assert steps[10].action_type == "FOLD"   # SB 'p1 f'
        assert steps[12].action_type == "CALL"   # UTG calls 3-bet
        assert steps[13].pot_before == 1400.0    # 50 + 100 + 625 + 625
        assert steps[14].action_type == "CHECK"  # Flop check
        assert steps[15].action_type == "BET"    # Flop c-bet
        assert steps[17].action_type == "SHOWDOWN"

    def test_stack_aware_all_in_detection(self) -> None:
        actions = [
            "d dh p1 AhKh",
            "d dh p2 QhQd",
            "p1 cbr 10000",
        ]
        steps = build_replay_steps(
            actions,
            initial_pot=150.0,
            initial_committed={1: 50.0, 2: 100.0},
            starting_stacks=[10000.0, 10000.0],
        )
        assert steps[2].action_type == "ALL_IN"

    def test_postflop_raise_uses_delta_for_sizing_bucket(self) -> None:
        actions = [
            "d db 2c7d9s",
            "p2 cbr 300",
            "p1 cbr 600",
            "p2 cbr 900",  # p2 already committed 300 -> delta = 600 on pot_before = 1500
        ]
        steps = build_replay_steps(actions, initial_pot=600.0)
        assert steps[3].delta == 600.0
        assert steps[3].sizing_bucket == "Small"  # 300 on top / (1500 + 300) = 0.17

    def test_raise_size_excludes_the_call(self) -> None:
        # Raise 600 -> 1800 into 1600: 1200 on top / (1600 + 600) = 0.55, not 1800 / 1600.
        steps = build_replay_steps(
            ["d db 2c7d9s", "p1 cbr 600", "p2 cbr 1800"], initial_pot=1000.0
        )
        assert steps[2].sizing_bucket == "Medium"

    def test_board_deal_belongs_to_the_new_street(self) -> None:
        steps = build_replay_steps(["d db 2c7d9s", "d db Ah", "d db Kh"])
        assert [s.street for s in steps] == ["FLOP", "TURN", "RIVER"]

    def test_all_in_is_bucketed_by_real_size(self) -> None:
        steps = build_replay_steps(
            ["d db 2c7d9s", "p1 cbr 500"], initial_pot=1000.0, starting_stacks=[500.0, 500.0]
        )
        assert steps[1].action_type == "ALL_IN"
        assert steps[1].sizing_bucket == "Medium"

    def test_same_raise_to_total_is_a_match(self) -> None:
        # Hero bet 150, faces 450, and both hero and pro raise to 1150.
        result = grade_divergence(
            "RAISE", "RAISE", 1200.0, 1150.0, 1150.0, facing=450.0, committed=150.0
        )
        assert result.label == "EXACT_MATCH"

    def test_all_in_grading(self) -> None:
        def grade(user, pro, user_amt, pro_amt, facing=0.0, **kw):
            return grade_divergence(user, pro, 1000.0, user_amt, pro_amt, facing=facing, **kw).label

        # Same chips are a match whatever the button is called.
        assert grade("BET", "ALL_IN", 900, 900, user_all_in=True, pro_all_in=True) == "EXACT_MATCH"
        # Calling a shove with the whole stack is a call.
        assert grade("ALL_IN", "CALL", 900, 0, facing=900, user_all_in=True) == "EXACT_MATCH"
        assert grade("ALL_IN", "FOLD", 900, 0, facing=900, user_all_in=True) == "LOOSE_STATION"
        # Both are Overbets, but shoving 9x pot is not the same play as betting 1.2x.
        assert grade("ALL_IN", "BET", 9000, 1200, user_all_in=True) == "SIZING_DIFF_OVERSIZED"
        assert grade("BET", "ALL_IN", 1200, 9000, pro_all_in=True) == "SIZING_DIFF_UNDERSIZED"

    def test_preflop_sizing_is_graded(self) -> None:
        def grade(user_amt, pro_amt):
            return grade_divergence(
                "RAISE", "RAISE", 150.0, user_amt, pro_amt, is_postflop=False, facing=100.0
            ).label

        assert grade(300, 225) == "EXACT_MATCH"
        assert grade(300, 5000) == "SIZING_DIFF_UNDERSIZED"
        assert grade(1000, 225) == "SIZING_DIFF_OVERSIZED"

    def test_only_playable_decisions_are_valid(self) -> None:
        steps = build_replay_steps(
            ["d dh p1 AsKs", "p1 cbr 300", "p2 cc", "d db 2c7d9s", "p1 cc", "p2 cbr 400", "p1 f"],
            initial_pot=150.0,
            initial_committed={1: 50.0, 2: 100.0},
            starting_stacks=[1000.0, 1000.0],
        )
        deal, free, facing_bet = steps[0], steps[4], steps[6]
        assert validate_decision(deal, "FOLD")
        assert legal_actions(free) == ["CHECK", "BET", "ALL_IN"]
        assert validate_decision(free, "BET", 0.0)
        assert validate_decision(free, "BET", 701.0)
        assert validate_decision(free, "BET", 100.0) is None
        assert validate_decision(facing_bet, "CHECK")
        assert validate_decision(facing_bet, "RAISE", 500.0)
        assert validate_decision(facing_bet, "RAISE", 700.0) is None

    def test_big_blind_option_and_facing_a_shove(self) -> None:
        blinds = {"initial_pot": 150.0, "initial_committed": {1: 50.0, 2: 100.0}}
        limped = build_replay_steps(["p1 cc", "p2 cc"], **blinds)
        assert legal_actions(limped[1]) == ["CHECK", "RAISE", "ALL_IN"]
        shoved = build_replay_steps(["p1 cbr 10000", "p2 cc"], **blinds)
        assert legal_actions(shoved[1]) == ["FOLD", "CALL", "ALL_IN"]

    def test_log_keeps_first_attempt_and_rejects_non_decisions(self) -> None:
        record = {
            "session_id": "s1", "hand_id": "h1", "street": "FLOP", "hero_seat": 1,
            "step_index": 3, "user_action": "CHECK", "pro_action": "BET",
            "divergence_label": "PASSIVE_MISSED_AGGRESSION",
        }
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "p.duckdb"
            assert log_decision(record, db_path=db) is not None
            assert log_decision({**record, "user_action": "BET"}, db_path=db) is None
            assert log_decision({**record, "session_id": "s2"}, db_path=db) is not None
            assert log_decision({**record, "step_index": 5}, db_path=db) is not None
            with self.assertRaises(ValueError):
                log_decision({**record, "step_index": 6, "pro_action": "DEAL_BOARD"}, db_path=db)
            assert sum(row[3] for row in fetch_leak_summary(db_path=db)) == 3


if __name__ == "__main__":
    unittest.main()
