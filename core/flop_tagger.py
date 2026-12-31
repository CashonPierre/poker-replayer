"""
Flop canonicalization (1,755 suit-isomorphic flops) and 4-axis board texture classification.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Sequence

RANK_ORDER = "23456789TJQKA"
RANK_TO_VAL = {r: i + 2 for i, r in enumerate(RANK_ORDER)}  # '2'->2 ... 'A'->14
VALID_SUITS = frozenset("shdc")
CANONICAL_SUITS = ("s", "h", "d", "c")


@dataclass(frozen=True)
class FlopAnalysis:
    raw_cards: tuple[str, str, str]
    canonical_flop: str
    high_card_tier: str
    suit_texture: str
    paired_structure: str
    connectivity: str
    bucket_key: str


def normalize_card(card: str) -> str:
    """Validate and normalize a 2-character card string like 'As' or 'td' -> 'Td'."""
    c = card.strip()
    if len(c) != 2:
        raise ValueError(f"Invalid card {card!r}: expected 2 characters like 'As'.")
    rank = c[0].upper()
    suit = c[1].lower()
    if rank not in RANK_TO_VAL:
        raise ValueError(f"Invalid rank {rank!r} in card {card!r}.")
    if suit not in VALID_SUITS:
        raise ValueError(f"Invalid suit {suit!r} in card {card!r}.")
    return f"{rank}{suit}"


def parse_flop(cards: Sequence[str] | str) -> tuple[str, str, str]:
    """
    Parse a 3-card flop from either a sequence ['As', 'Ks', '7d']
    or a compact/space-separated string ('AsKs7d' or 'As Ks 7d').
    """
    if isinstance(cards, str):
        cleaned = cards.strip().replace(" ", "")
        if len(cleaned) != 6:
            raise ValueError(
                f"Invalid flop string {cards!r}: expected 6 card chars like 'AsKs7d'."
            )
        parsed = [normalize_card(cleaned[i : i + 2]) for i in range(0, 6, 2)]
    else:
        parsed = [normalize_card(c) for c in cards]

    if len(parsed) != 3:
        raise ValueError(f"Expected 3 flop cards, got {len(parsed)}: {parsed!r}")
    if len(set(parsed)) != 3:
        raise ValueError(f"Duplicate cards in flop: {parsed!r}")

    return (parsed[0], parsed[1], parsed[2])


def canonicalize_flop(cards: Sequence[str] | str) -> str:
    """
    Convert any 3-card flop into its unique suit-isomorphic canonical string
    (one of 1,755 strategically distinct flops).

    Cards are ordered by rank descending. To ensure tied ranks (paired flops like
    Ks Kh 7h vs Kh Ks 7h) collapse identically regardless of input order, we test
    all valid permutations of equal-rank cards and pick the lexicographically
    smallest suit-relabeled representation using canonical suits ('s', 'h', 'd').
    """
    flop = parse_flop(cards)
    rank_sorted = sorted(flop, key=lambda c: RANK_TO_VAL[c[0]], reverse=True)
    r0, r1, r2 = rank_sorted[0][0], rank_sorted[1][0], rank_sorted[2][0]

    if r0 == r1 == r2:
        candidates = [rank_sorted]
    elif r0 == r1:
        candidates = [
            [rank_sorted[0], rank_sorted[1], rank_sorted[2]],
            [rank_sorted[1], rank_sorted[0], rank_sorted[2]],
        ]
    elif r1 == r2:
        candidates = [
            [rank_sorted[0], rank_sorted[1], rank_sorted[2]],
            [rank_sorted[0], rank_sorted[2], rank_sorted[1]],
        ]
    else:
        candidates = [rank_sorted]

    best_signature: tuple[int, ...] | None = None
    best_str = ""

    for ordered in candidates:
        suit_map: dict[str, int] = {}
        sig: list[int] = []
        chars: list[str] = []
        for card in ordered:
            rank, suit = card[0], card[1]
            if suit not in suit_map:
                suit_map[suit] = len(suit_map)
            idx = suit_map[suit]
            sig.append(idx)
            chars.append(f"{rank}{CANONICAL_SUITS[idx]}")
        sig_tuple = tuple(sig)
        if best_signature is None or sig_tuple < best_signature:
            best_signature = sig_tuple
            best_str = "".join(chars)

    return best_str


def _classify_high_card(ranks_desc: list[int]) -> str:
    top = ranks_desc[0]
    if top == 14:
        return "Ace-High"
    if top >= 11:  # K=13, Q=12, J=11
        return "Broadway-High"
    if top >= 8:   # T=10, 9, 8
        return "Mid-High"
    return "Low"


def _classify_suit_texture(suits: list[str]) -> str:
    unique_suits = len(set(suits))
    if unique_suits == 1:
        return "Monotone"
    if unique_suits == 2:
        return "Two-Tone"
    return "Rainbow"


def _classify_paired_structure(ranks_desc: list[int]) -> str:
    r0, r1, r2 = ranks_desc
    if r0 == r1 == r2:
        return "Trips"
    if r0 == r1:
        return "Top-Paired"
    if r1 == r2:
        return "Bottom-Paired"
    return "Unpaired"


def _classify_connectivity(ranks_desc: list[int], paired_structure: str) -> str:
    """
    Classify straight connectivity on flop textures.
    For paired/trips boards, returns 'Paired-Board'.
    For unpaired boards:
      - Connected: All 3 cards fit inside a 5-rank straight window (span <= 4,
        checking both Ace-high A=14 and wheel A=1, e.g. JT8 or A42).
      - Semi-Connected: All 3 cards fit inside a 6-rank window (span == 5, incl. wheel A53),
        OR two cards are connected/1-gap (rank gap <= 2 using standard ranks, e.g. QJ4, T82;
        Ace-wheel pairwise gap only counts when both cards are <= 5, e.g. A35, so dry A83/A92
        stay Disconnected).
      - Disconnected: No 3-card cluster and no meaningful 2-card straight draw (e.g. K72, A83).
    """
    if paired_structure != "Unpaired":
        return "Paired-Board"

    # 1. Check 3-card straight clusters across both Ace-high and Ace-wheel
    rank_sets = [ranks_desc]
    if 14 in ranks_desc:
        wheel_ranks = sorted([1 if r == 14 else r for r in ranks_desc], reverse=True)
        rank_sets.append(wheel_ranks)

    for rset in rank_sets:
        if rset[0] - rset[2] <= 4:
            return "Connected"

    for rset in rank_sets:
        if rset[0] - rset[2] == 5:
            return "Semi-Connected"

    # 2. Check 2-card straight-draw proximity (standard ranks, plus wheel A-2/A-3 when paired with low kicker)
    std_min_gap = min(ranks_desc[0] - ranks_desc[1], ranks_desc[1] - ranks_desc[2])
    if std_min_gap <= 2:
        return "Semi-Connected"
    if 14 in ranks_desc and ranks_desc[2] in (2, 3) and ranks_desc[1] <= 5:
        return "Semi-Connected"

    return "Disconnected"


def analyze_flop(cards: Sequence[str] | str) -> FlopAnalysis:
    """Return canonical representation and 4-axis board texture tags for a 3-card flop."""
    raw = parse_flop(cards)
    canonical = canonicalize_flop(raw)
    rank_sorted = sorted(raw, key=lambda c: RANK_TO_VAL[c[0]], reverse=True)
    ranks_desc = [RANK_TO_VAL[c[0]] for c in rank_sorted]
    suits = [c[1] for c in rank_sorted]

    high_tier = _classify_high_card(ranks_desc)
    suit_tex = _classify_suit_texture(suits)
    paired = _classify_paired_structure(ranks_desc)
    conn = _classify_connectivity(ranks_desc, paired)

    bucket_key = (
        f"{high_tier}|{suit_tex}|{paired}|{conn}"
        .lower()
        .replace("-", "_")
    )

    return FlopAnalysis(
        raw_cards=raw,
        canonical_flop=canonical,
        high_card_tier=high_tier,
        suit_texture=suit_tex,
        paired_structure=paired,
        connectivity=conn,
        bucket_key=bucket_key,
    )


def generate_all_canonical_flops() -> set[str]:
    """Generate all C(52, 3) = 22,100 flops and return the set of canonical strings."""
    deck = [f"{r}{s}" for r in RANK_ORDER for s in VALID_SUITS]
    return {canonicalize_flop(comb) for comb in itertools.combinations(deck, 3)}