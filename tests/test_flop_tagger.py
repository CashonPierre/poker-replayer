"""
Unit tests verifying exact 1,755 suit-isomorphic canonicalization and 4-axis flop textures.
Compatible with both `pytest` and `python -m unittest`.
"""

import unittest

from core.flop_tagger import (
    analyze_flop,
    canonicalize_flop,
    generate_all_canonical_flops,
    parse_flop,
)


class TestFlopTagger(unittest.TestCase):
    def test_exact_1755_canonical_flops(self):
        """All C(52, 3) = 22,100 flops must collapse to 1,755 unique canonical flops."""
        canons = generate_all_canonical_flops()
        self.assertEqual(len(canons), 1755)

    def test_canonical_breakdown_by_structure(self):
        """
        Combinatorial breakdown of the 1,755 canonical flops:
          - Trips: 13 ranks * 1 suit pattern = 13
          - Paired: 13 * 12 = 156 rank pairs * 2 suit patterns (rainbow vs two-tone) = 312
          - Unpaired: C(13, 3) = 286 rank triples * 5 suit patterns
            (1 monotone + 3 two-tone positions + 1 rainbow) = 1,430
          Total = 13 + 312 + 1,430 = 1,755
        """
        canons = generate_all_canonical_flops()
        counts = {"Trips": 0, "Paired": 0, "Unpaired": 0}
        for c in canons:
            info = analyze_flop(c)
            if info.paired_structure == "Trips":
                counts["Trips"] += 1
            elif info.paired_structure in ("Top-Paired", "Bottom-Paired"):
                counts["Paired"] += 1
            else:
                counts["Unpaired"] += 1

        self.assertEqual(counts["Trips"], 13)
        self.assertEqual(counts["Paired"], 312)
        self.assertEqual(counts["Unpaired"], 1430)

    def test_paired_suit_symmetry(self):
        """Equal-rank cards must canonicalize identically regardless of suit or input order."""
        self.assertEqual(canonicalize_flop(["Ks", "Kh", "7h"]), "KsKh7s")
        self.assertEqual(canonicalize_flop(["Kh", "Ks", "7h"]), "KsKh7s")
        self.assertEqual(canonicalize_flop(["7d", "Kc", "Kd"]), "KsKh7s")

        self.assertEqual(canonicalize_flop("As7s7h"), "As7s7h")
        self.assertEqual(canonicalize_flop("Ad7c7d"), "As7s7h")
        self.assertEqual(canonicalize_flop(["7h", "Ah", "7c"]), "As7s7h")

        self.assertEqual(canonicalize_flop("QcQh5d"), "QsQh5d")
        self.assertEqual(canonicalize_flop("5sQdQc"), "QsQh5d")

    def test_unpaired_two_tone_distinctions(self):
        """In unpaired two-tone flops, which two ranks share the suit is strategically distinct."""
        c_top_two = canonicalize_flop("AsKs7d")      # Top two suited
        c_first_third = canonicalize_flop("AsKh7s")  # First & third suited
        c_bottom_two = canonicalize_flop("AhKs7s")   # Bottom two suited

        self.assertEqual(len({c_top_two, c_first_third, c_bottom_two}), 3)
        self.assertEqual(c_top_two, "AsKs7h")
        self.assertEqual(c_first_third, "AsKh7s")
        self.assertEqual(c_bottom_two, "AsKh7h")

    def test_wheel_and_broadway_connectivity(self):
        wheel = analyze_flop("As 4d 2c")
        self.assertEqual(wheel.high_card_tier, "Ace-High")
        self.assertEqual(wheel.suit_texture, "Rainbow")
        self.assertEqual(wheel.paired_structure, "Unpaired")
        self.assertEqual(wheel.connectivity, "Connected")

        dry_ace = analyze_flop("As8h3d")
        self.assertEqual(dry_ace.connectivity, "Disconnected")
        self.assertEqual(dry_ace.suit_texture, "Rainbow")

        semi = analyze_flop("QhJd4c")
        self.assertEqual(semi.high_card_tier, "Broadway-High")
        self.assertEqual(semi.connectivity, "Semi-Connected")

        mono_wet = analyze_flop("Ts9s7s")
        self.assertEqual(mono_wet.high_card_tier, "Mid-High")
        self.assertEqual(mono_wet.suit_texture, "Monotone")
        self.assertEqual(mono_wet.connectivity, "Connected")

    def test_invalid_inputs_raise(self):
        with self.assertRaises(ValueError):
            parse_flop(["As", "As", "7d"])  # Duplicate card
        with self.assertRaises(ValueError):
            parse_flop("AsKs")  # Only 2 cards
        with self.assertRaises(ValueError):
            parse_flop(["1s", "Kh", "7d"])  # Invalid rank


if __name__ == "__main__":
    unittest.main()