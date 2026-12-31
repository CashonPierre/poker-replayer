"""
Unit tests for PHH parsing, pot-type classification, and DuckDB indexing.
"""

from pathlib import Path
import unittest

import duckdb

from core.phh_indexer import index_phh_directory, parse_phh_file


SAMPLE_SRP_PHH = """variant = 'NT'
hand = 'pluribus_test_001'
players = ['p1', 'p2', 'p3', 'p4', 'p5', 'p6']
actions = [
  'd dh p1 AsKs',
  'd dh p2 9c8c',
  'p3 fold',
  'p4 fold',
  'p5 fold',
  'p6 fold',
  'p1 cbr 250',
  'p2 cc',
  'd db Ts9s2d',
  'p1 cbr 180',
  'p2 cc',
]
"""

SAMPLE_3BET_PHH = """variant = 'NT'
hand = 'pluribus_test_002'
players = ['p1', 'p2', 'p3', 'p4', 'p5', 'p6']
actions = [
  'd dh p1 KhKd',
  'd dh p2 QhJd',
  'p3 cbr 250',
  'p4 fold',
  'p5 fold',
  'p6 fold',
  'p1 cbr 800',
  'p2 cc',
  'p3 cc',
  'd db Ks7h2c',
]
"""


class TestPHHIndexer(unittest.TestCase):
    def test_parse_srp_and_3bet_formations(self):
        tmp_dir = Path("tests/.tmp_phh_parse")
        tmp_dir.mkdir(parents=True, exist_ok=True)
        try:
            srp_path = tmp_dir / "srp.phh"
            three_bet_path = tmp_dir / "3bet.phh"
            srp_path.write_text(SAMPLE_SRP_PHH, encoding="utf-8")
            three_bet_path.write_text(SAMPLE_3BET_PHH, encoding="utf-8")

            srp = parse_phh_file(srp_path)
            self.assertEqual(srp.hand_id, "pluribus_test_001")
            self.assertEqual(srp.pot_type, "SRP")
            self.assertTrue(srp.saw_flop)
            self.assertEqual(srp.players_saw_flop, 2)
            self.assertEqual(srp.canonical_flop, "Ts9s2h")
            self.assertEqual(srp.pfa_seat, 1)

            three_bet = parse_phh_file(three_bet_path)
            self.assertEqual(three_bet.pot_type, "3BET")
            self.assertEqual(three_bet.canonical_flop, "Ks7h2d")
            self.assertEqual(three_bet.pfa_seat, 1)
        finally:
            for f in tmp_dir.glob("*"):
                f.unlink()
            tmp_dir.rmdir()

    def test_index_and_rebuild_duckdb(self):
        tmp_dir = Path("tests/.tmp_phh_db")
        tmp_dir.mkdir(parents=True, exist_ok=True)
        db_path = tmp_dir / "corpus_index.duckdb"
        try:
            (tmp_dir / "h1.phh").write_text(SAMPLE_SRP_PHH, encoding="utf-8")
            (tmp_dir / "h2.phh").write_text(SAMPLE_3BET_PHH, encoding="utf-8")

            count1 = index_phh_directory(tmp_dir, db_path=db_path, rebuild=True)
            self.assertEqual(count1, 2)

            count2 = index_phh_directory(tmp_dir, db_path=db_path, rebuild=True)
            self.assertEqual(count2, 2)

            con = duckdb.connect(str(db_path), read_only=True)
            try:
                rows = con.execute("SELECT COUNT(*) FROM hands").fetchone()
                self.assertEqual(rows[0], 2)
            finally:
                con.close()
        finally:
            for f in tmp_dir.glob("*"):
                f.unlink()
            tmp_dir.rmdir()


if __name__ == "__main__":
    unittest.main()