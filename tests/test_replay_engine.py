"""
Unit tests for replay state machine, sizing buckets, divergence grading,
snap-back continuation, and isolated user_progress.duckdb logging.
"""

from pathlib import Path
import unittest
import shutil

from core.progress_store import export_decisions_csv, fetch_leak_summary, log_decision
from core.replay_engine import (
    apply_snap_back_continuation,
    build_replay_steps,
    classify_sizing_bucket,
    grade_divergence,
)


class TestReplayEngine(unittest.TestCase):
    def test_sizing_buckets(self):
        self.assertEqual(classify_sizing_bucket(30.0, 100.0), "Small")
        self.assertEqual(classify_sizing_bucket(66.0, 100.0), "Medium")
        self.assertEqual(classify_sizing_bucket(100.0, 100.0), "Large")
        self.assertEqual(classify_sizing_bucket(150.0, 100.0), "Overbet")
        self.assertEqual(classify_sizing_bucket(40.0, 100.0, is_all_in=True), "Overbet")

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


if __name__ == "__main__":
    unittest.main()