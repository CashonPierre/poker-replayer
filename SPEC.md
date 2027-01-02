# Poker Replayer & Board-Texture Analytics Engine (`SPEC.md`)

## 1. Objective
Build a local, deterministic 6-max No-Limit Hold'em replay and statistical leak-tracking engine powered by open `.phh` datasets (`uoftcprg/phh-dataset`). Step into elite pro / Pluribus seats, filter spots by **Position + Pot Formation + Board Texture**, grade decision divergences, and overlay population tendencies.

## 2. Database Split & Version Control Rules
To prevent corpus index rebuilds from overwriting personal training history, storage is split into two untracked local DuckDB files under `data/`:
- `data/corpus_index.duckdb`: Reproducible index of parsed Pluribus hands (Phase 1) and HandHQ 21.6M population flop frequencies (Phase 2). Safe to delete and regenerate anytime.
- `data/user_progress.duckdb`: Strictly stores user sessions and street-by-street decision logs, with CSV/Parquet backup exports to `data/exports/`.

### Git Branching Convention
- `main`: Stable, passing test suites.
- `feat/m1-flop-tagger`: 1,755 suit-isomorphic flop canonicalizer + 4-axis texture bucketing + unit tests.
- `feat/m2-phh-indexer`: Pluribus `.phh` loader, seat normalizer (`UTG`, `HJ`, `CO`, `BTN`, `SB`, `BB`), SRP/3-bet/4-bet classifier, IP/OOP detector -> `corpus_index.duckdb`.
- `feat/m3-replay-engine`: Street-by-street state machine, pot-% sizing buckets, divergence grading matrix, and snap-back continuation mechanic.
- `feat/m4-streamlit-ui`: Local Streamlit table UI (`app.py`) + board/position leak analytics dashboard.

## 3. Core Mechanics Specification

### A. Flop Canonicalization & 4-Axis Board Texture (`core/flop_tagger.py`)
1. **Canonical Flop (`1,755` Equivalence Classes)**:
   - Cards sorted by rank descending (`A` down to `2`), equal-rank ties ordered so suit relabeling (`s, h, d`) produces the lexicographically smallest suit signature.
   - Mathematical invariant: all $\binom{52}{3} = 22,100$ flops map to `1,755` unique strings (`13` trips + `312` paired + `1,430` unpaired).
2. **4-Axis Texture Tags**:
   - `high_card_tier`: `Ace-High` (`A`), `Broadway-High` (`K–J`), `Mid-High` (`T–8`), `Low` (`7–2`).
   - `suit_texture`: `Monotone` (1 suit), `Two-Tone` (2 suits), `Rainbow` (3 suits).
   - `paired_structure`: `Unpaired`, `Top-Paired`, `Bottom-Paired`, `Trips`.
   - `connectivity`: `Paired-Board` (if paired/trips), otherwise evaluated across Ace-high (`A=14`) and wheel (`A=1`):
     - `Connected`: 3 cards fit inside a 5-rank straight window (`max_rank - min_rank <= 4`, e.g., `J-T-8`, `A-4-2`).
     - `Semi-Connected`: 3 cards fit inside a 6-rank window (`span == 5`, incl. wheel `A-5-3`), OR two cards have standard rank gap `<= 2` (plus wheel `A-2`/`A-3` when paired with a low card `<= 5`), keeping dry boards like `A-8-3` `Disconnected`.
     - `Disconnected`: No 3-card straight window and no meaningful 2-card straight draw (`K-7-2`, `A-8-3`).

### B. Formation & Position Indexing (`core/phh_indexer.py` — Milestone 2)
- Normalize 6-max seats relative to button & blinds (`UTG`, `HJ`, `CO`, `BTN`, `SB`, `BB`).
- Classify preflop pot type: `Limp`, `SRP` (2-bet), `3-Bet`, `4-Bet+`.
- Record flop player count (`Heads-Up` vs `Multiway`), `Preflop_Aggressor (PFA)`, and Hero `Relative_Position` (`IP` vs `OOP`).

### C. Replay State Machine & Divergence Matrix (`core/replay_engine.py` — Milestone 3)
- Default quiz mode fast-forwards preflop to the filtered Flop spot (with an optional Preflop quiz toggle).
- Postflop bet/raise sizing buckets (% of pot; a raise counts the chips on top of the call, over the pot after calling):
  - `Small` (`< 45%`), `Medium` (`45%–85%`), `Large` (`85%–115%`), `Overbet` (`> 115%`). All-ins are bucketed by their real size.
- Preflop raises match when the raise-to is within 1.5x of the pro's.
- Divergence labels:
  - `EXACT_MATCH`
  - `SIZING_DIFF_UNDERSIZED` / `SIZING_DIFF_OVERSIZED`
  - `PASSIVE_MISSED_AGGRESSION` (checked/called when pro bet/raised)
  - `PASSIVE_OVERFOLD` (folded when pro called/raised)
  - `LOOSE_STATION` (called/raised when pro folded)
  - `AGGRESSIVE_OVERBLUFF_OR_THIN` (bet/raised when pro checked/called)
- **Snap-Back Continuation**: After each graded decision, `Continue` follows the pro's historical action to the hero's next decision with opponent cards hidden. `Show all cards` reveals all 6 hands, and later decisions in that hand are not logged. All hands are also revealed right after the hero's last decision.
- **Ranges** (`core/ranges.py`): after each answer, show how similar spots were played. Preflop: 13x13 chart by position and action so far. Postflop: by hand strength on that board. "Similar" starts at the same flop type and the same board state (paired, number of suited cards) on the current street, and widens only when there are too few examples; on the turn and river it also needs the same player to have bet last (or nobody) on each earlier street, and the board is loosened before that is given up; hands with exactly the same moves after the flop as the hero's are highlighted in the table and starred in the list (sizes may differ); the page always states the match used and the sample size. Bet sizes: preflop as the usual raise in BB, postflop as a small (up to 40% of the pot) / medium / big (over 80%) split plus the median per hand strength; with fewer than 5 bets the split is hidden and a row shows its smallest and largest size. The hero's own row always shows, even when nobody else held it. Hand-strength rows with fewer than 10 hands show counts ("5 of 5") instead of percentages. Each bet is listed with its size, biggest first, and all big bets can be listed together. Any postflop hand in the table can be watched move by move with all cards shown; it is never graded, its cards count as seen, and the hero returns to the same spot.
- **Looking back**: "Previous answer" (B) reopens earlier answers with their table and ranges, across hands; "Return to where I was" (Enter) restores the hero's place. Looking back changes no score and adds no log row, and the next decision still counts unless the hero asks to see all cards. In preflop practice, P plays the flop and E shows how the hand ended.
- **Spot dealing**: `Next hand` picks a random hand matching the filters and a seat with a postflop decision (optionally only Pluribus's seat). `Preflop` practice instead deals any of the 10,000 hands to any seat that acted before the flop, folds included, and Enter moves to the next hand once the preflop decisions are over.