"""
Parse 6-max No-Limit Hold'em .phh hand histories and index them into DuckDB.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import duckdb

from core.flop_tagger import analyze_flop

SEAT_LABELS_6MAX = ("UTG", "HJ", "CO", "BTN", "SB", "BB")


@dataclass(frozen=True)
class IndexedHand:
    hand_id: str
    source_file: str
    num_players: int
    players_json: str
    pot_type: str
    saw_flop: bool
    players_saw_flop: int
    flop_bucket: str
    canonical_flop: str
    pfa_seat: int | None
    actions_json: str
    hole_cards_json: str


def _parse_simple_phh(text: str) -> dict[str, Any]:
    """
    Lightweight parser for .phh TOML-like files without requiring extra TOML libs.
    Supports standard keys like variant, players, starting_stacks, blinds_or_straddles,
    actions, min_bet, and optional hand/event metadata.
    """
    try:
        import tomllib  # Python 3.11+

        return tomllib.loads(text)
    except Exception:
        pass

    data: dict[str, Any] = {}
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, val = stripped.split("=", 1)
        key = key.strip()
        val = val.strip()
        try:
            data[key] = json.loads(val.replace("'", '"'))
        except Exception:
            data[key] = val.strip('"').strip("'")
    return data


def _extract_board_cards(actions: list[str]) -> list[str]:
    board: list[str] = []
    for act in actions:
        if act.startswith("d db "):
            cards_str = act.removeprefix("d db ").strip()
            chunks = re.findall(r"[2-9TJQKA][shdc]", cards_str, flags=re.IGNORECASE)
            board.extend(chunks)
    return board


def _extract_hole_cards(actions: list[str], num_players: int) -> dict[int, list[str]]:
    holes: dict[int, list[str]] = {i: [] for i in range(1, num_players + 1)}
    for act in actions:
        m = re.match(r"^d dh p(\d+)\s+(.+)$", act.strip())
        if m:
            seat = int(m.group(1))
            cards = re.findall(r"[2-9TJQKA][shdc]", m.group(2), flags=re.IGNORECASE)
            holes[seat] = cards
    return holes


def _classify_preflop_pot_type(actions: list[str]) -> tuple[str, int | None]:
    """
    Classify preflop pot formation from PHH action strings.
    Returns (pot_type, pfa_seat_1_indexed).
    """
    raises = 0
    last_aggressor: int | None = None
    saw_flop_marker = False

    for act in actions:
        if act.startswith("d db "):
            saw_flop_marker = True
            break
        m = re.match(r"^p(\d+)\s+cbr\s+([0-9.]+)", act.strip())
        if m:
            seat = int(m.group(1))
            raises += 1
            last_aggressor = seat

    if not saw_flop_marker and raises == 0:
        return ("PREFLOP_ONLY", None)
    if raises == 0:
        return ("LIMP", None)
    if raises == 1:
        return ("SRP", last_aggressor)
    if raises == 2:
        return ("3BET", last_aggressor)
    return ("4BET_PLUS", last_aggressor)


def _count_players_saw_flop(actions: list[str], num_players: int) -> int:
    folded: set[int] = set()
    for act in actions:
        if act.startswith("d db "):
            break
        m = re.match(r"^p(\d+)\s+(?:f|fold)\b", act.strip())
        if m:
            folded.add(int(m.group(1)))
    return max(0, num_players - len(folded))


def parse_phh_file(path: Path, root_dir: Path | None = None) -> IndexedHand:
    text = path.read_text(encoding="utf-8", errors="replace")
    raw = _parse_simple_phh(text)

    players = raw.get("players") or []
    num_players = len(players) if players else 6
    actions = [str(a) for a in (raw.get("actions") or [])]

    board = _extract_board_cards(actions)
    holes = _extract_hole_cards(actions, num_players)
    pot_type, pfa_seat = _classify_preflop_pot_type(actions)

    saw_flop = len(board) >= 3
    players_saw_flop = _count_players_saw_flop(actions, num_players) if saw_flop else 0

    if saw_flop:
        analysis = analyze_flop(board[:3])
        flop_bucket = analysis.bucket_key
        canonical_flop = analysis.canonical_flop
    else:
        flop_bucket = "NO_FLOP"
        canonical_flop = ""

    raw_hand = str(raw.get("hand") if raw.get("hand") is not None else path.stem)
    if root_dir is not None:
        rel = path.relative_to(root_dir)
        hand_id = rel.with_suffix("").as_posix() if len(rel.parts) > 1 else raw_hand
    else:
        hand_id = raw_hand

    return IndexedHand(
        hand_id=hand_id,
        source_file=str(path),
        num_players=num_players,
        players_json=json.dumps(players),
        pot_type=pot_type,
        saw_flop=saw_flop,
        players_saw_flop=players_saw_flop,
        flop_bucket=flop_bucket,
        canonical_flop=canonical_flop,
        pfa_seat=pfa_seat,
        actions_json=json.dumps(actions),
        hole_cards_json=json.dumps(holes),
    )


def init_corpus_db(db_path: Path) -> duckdb.DuckDBPyConnection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(db_path))
    con.execute(
        """
        CREATE TABLE IF NOT EXISTS hands (
            hand_id VARCHAR PRIMARY KEY,
            source_file VARCHAR,
            num_players INTEGER,
            players_json VARCHAR,
            pot_type VARCHAR,
            saw_flop BOOLEAN,
            players_saw_flop INTEGER,
            flop_bucket VARCHAR,
            canonical_flop VARCHAR,
            pfa_seat INTEGER,
            actions_json VARCHAR,
            hole_cards_json VARCHAR
        );
        """
    )
    return con


def index_phh_directory(
    phh_dir: Path,
    db_path: Path = Path("data/corpus_index.duckdb"),
    rebuild: bool = False,
) -> int:
    """
    Recursively index all .phh files under `phh_dir` into `corpus_index.duckdb`.
    Returns the number of hands indexed.
    """
    if rebuild and db_path.exists():
        db_path.unlink()

    con = init_corpus_db(db_path)
    phh_files = sorted(phh_dir.rglob("*.phh"))
    count = 0

    for path in phh_files:
        hand = parse_phh_file(path, root_dir=phh_dir)
        con.execute(
            """
            INSERT OR REPLACE INTO hands VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                hand.hand_id,
                hand.source_file,
                hand.num_players,
                hand.players_json,
                hand.pot_type,
                hand.saw_flop,
                hand.players_saw_flop,
                hand.flop_bucket,
                hand.canonical_flop,
                hand.pfa_seat,
                hand.actions_json,
                hand.hole_cards_json,
            ],
        )
        count += 1

    con.close()
    return count