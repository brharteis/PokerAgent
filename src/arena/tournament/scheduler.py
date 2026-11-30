"""Deterministic seat-balanced scheduling for toy and table games."""

from __future__ import annotations

import random
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

from arena.api.results import MatchResult
from arena.match.runner import run_match


@dataclass(frozen=True, slots=True)
class Standing:
    player_id: str
    hands: int
    total_chips: int
    chips_per_100: float
    timeouts: int
    invalid_actions: int
    crashes: int


@dataclass(frozen=True, slots=True)
class TournamentResult:
    game: str
    seed: int
    hands_per_matchup: int
    standings: tuple[Standing, ...]
    matches: tuple[MatchResult, ...]
    rounds: int = 1


def run_round_robin(
    agent_factories: Mapping[str, Callable[[], object]],
    *,
    game: str = "kuhn",
    hands_per_matchup: int = 1000,
    seed: int = 42,
    action_timeout_seconds: float = 0.1,
    replay_dir: str | Path | None = None,
) -> TournamentResult:
    """Play every pair once, with alternating seats inside each match."""
    if game not in {"kuhn", "leduc"}:
        raise ValueError("Round robin supports Kuhn and Leduc")
    if len(agent_factories) < 2:
        raise ValueError("A tournament requires at least two agents")
    if hands_per_matchup <= 0:
        raise ValueError("hands_per_matchup must be positive")

    names = tuple(agent_factories)
    totals = {
        name: {
            "hands": 0,
            "chips": 0,
            "timeouts": 0,
            "invalid": 0,
            "crashes": 0,
        }
        for name in names
    }
    matches: list[MatchResult] = []
    rng = random.Random(seed)
    replay_root = Path(replay_dir) if replay_dir is not None else None
    if replay_root is not None:
        replay_root.mkdir(parents=True, exist_ok=True)

    for left_index, left_name in enumerate(names):
        for right_name in names[left_index + 1 :]:
            match_seed = rng.getrandbits(63)
            match_id = f"round-robin-{left_index + 1}-{len(matches) + 1}"
            match = run_match(
                {
                    left_name: agent_factories[left_name](),
                    right_name: agent_factories[right_name](),
                },
                game=game,
                hands=hands_per_matchup,
                seed=match_seed,
                action_timeout_seconds=action_timeout_seconds,
                match_id=match_id,
                replay_path=(replay_root / f"{match_id}.jsonl")
                if replay_root is not None
                else None,
            )
            matches.append(match)
            for index, name in enumerate(match.players):
                row = totals[name]
                row["hands"] += match.hands
                row["chips"] += match.total_payouts[index]
                row["timeouts"] += match.timeouts[index]
                row["invalid"] += match.invalid_actions[index]
                row["crashes"] += match.crashes[index]

    standings = tuple(
        sorted(
            (
                Standing(
                    player_id=name,
                    hands=row["hands"],
                    total_chips=row["chips"],
                    chips_per_100=100.0 * row["chips"] / row["hands"],
                    timeouts=row["timeouts"],
                    invalid_actions=row["invalid"],
                    crashes=row["crashes"],
                )
                for name, row in totals.items()
            ),
            key=lambda standing: (-standing.chips_per_100, standing.player_id),
        )
    )
    return TournamentResult(
        game=game,
        seed=seed,
        hands_per_matchup=hands_per_matchup,
        standings=standings,
        matches=tuple(matches),
    )


def run_table_tournament(
    agent_factories: Mapping[str, Callable[[], object]],
    *,
    hands_per_matchup: int = 1000,
    rounds: int = 6,
    seed: int = 42,
    action_timeout_seconds: float = 0.5,
    replay_dir: str | Path | None = None,
) -> TournamentResult:
    """Shuffle teams into tables of 2–6 and rotate all seats each hand."""
    if len(agent_factories) < 2:
        raise ValueError("A tournament requires at least two agents")
    if hands_per_matchup <= 0 or rounds <= 0:
        raise ValueError("hands_per_matchup and rounds must be positive")
    names = tuple(agent_factories)
    rng = random.Random(seed)
    replay_root = Path(replay_dir) if replay_dir is not None else None
    if replay_root is not None:
        replay_root.mkdir(parents=True, exist_ok=True)
    totals = {
        name: {"hands": 0, "chips": 0, "timeouts": 0, "invalid": 0, "crashes": 0}
        for name in names
    }
    matches: list[MatchResult] = []
    for round_number in range(1, rounds + 1):
        shuffled = list(names)
        rng.shuffle(shuffled)
        tables = [shuffled[index : index + 6] for index in range(0, len(names), 6)]
        if len(tables) > 1 and len(tables[-1]) == 1:
            tables[-1].insert(0, tables[-2].pop())
        for table_number, table in enumerate(tables, 1):
            match_id = f"table-r{round_number:03d}-t{table_number:03d}"
            match = run_match(
                {name: agent_factories[name]() for name in table},
                game="holdem",
                hands=hands_per_matchup,
                seed=rng.getrandbits(63),
                action_timeout_seconds=action_timeout_seconds,
                replay_path=(replay_root / f"{match_id}.jsonl")
                if replay_root is not None
                else None,
                match_id=match_id,
            )
            matches.append(match)
            for index, name in enumerate(match.players):
                row = totals[name]
                row["hands"] += match.hands
                row["chips"] += match.total_payouts[index]
                row["timeouts"] += match.timeouts[index]
                row["invalid"] += match.invalid_actions[index]
                row["crashes"] += match.crashes[index]
    standings = tuple(
        sorted(
            (
                Standing(
                    player_id=name,
                    hands=row["hands"],
                    total_chips=row["chips"],
                    chips_per_100=100.0 * row["chips"] / row["hands"],
                    timeouts=row["timeouts"],
                    invalid_actions=row["invalid"],
                    crashes=row["crashes"],
                )
                for name, row in totals.items()
            ),
            key=lambda standing: (-standing.chips_per_100, standing.player_id),
        )
    )
    return TournamentResult(
        game="holdem",
        seed=seed,
        hands_per_matchup=hands_per_matchup,
        standings=standings,
        matches=tuple(matches),
        rounds=rounds,
    )
