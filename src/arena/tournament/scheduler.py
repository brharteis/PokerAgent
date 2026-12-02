"""Deterministic seat-balanced scheduling for toy and table games."""

from __future__ import annotations

import random
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from math import ceil, gcd, lcm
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
    table_sizes: tuple[int, ...] = ()
    hands_per_size: int | None = None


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
    table_sizes: tuple[int, ...] | None = None,
    seed: int = 42,
    action_timeout_seconds: float = 0.5,
    replay_dir: str | Path | None = None,
) -> TournamentResult:
    """Give every team equal hand exposure at each exact table size."""
    if len(agent_factories) < 2:
        raise ValueError("A tournament requires at least two agents")
    if hands_per_matchup <= 0 or rounds <= 0:
        raise ValueError("hands_per_matchup and rounds must be positive")
    names = tuple(agent_factories)
    sizes = (
        table_sizes
        if table_sizes is not None
        else tuple(size for size in (2, 6, 9) if size <= len(names))
    )
    if (
        not sizes
        or any(type(size) is not int or size not in (2, 6, 9) for size in sizes)
        or len(set(sizes)) != len(sizes)
    ):
        raise ValueError("table_sizes must be a nonempty selection of 2, 6, and 9")
    if any(size > len(names) for size in sizes):
        raise ValueError(
            f"Requested table size exceeds {len(names)} submissions: {sizes}"
        )
    # A circular sweep forms N/gcd(N, size) tables and places each team in
    # size/gcd(N, size) tables. Scale match lengths so each team receives the
    # same number of hands at every size, with at least one full seat rotation.
    appearances = {size: size // gcd(len(names), size) for size in sizes}
    quantum = rounds * lcm(*(appearances[size] for size in sizes))
    minimum = max(rounds * appearances[size] * size for size in sizes)
    hands_per_size = ceil(max(hands_per_matchup, minimum) / quantum) * quantum
    rng = random.Random(seed)
    replay_root = Path(replay_dir) if replay_dir is not None else None
    if replay_root is not None:
        replay_root.mkdir(parents=True, exist_ok=True)
    totals = {
        name: {"hands": 0, "chips": 0, "timeouts": 0, "invalid": 0, "crashes": 0}
        for name in names
    }
    matches: list[MatchResult] = []
    for size in sizes:
        match_hands = hands_per_size // (rounds * appearances[size])
        for round_number in range(1, rounds + 1):
            shuffled = list(names)
            rng.shuffle(shuffled)
            table_count = len(names) // gcd(len(names), size)
            for table_number in range(table_count):
                start = (table_number * size) % len(names)
                table = [
                    shuffled[(start + offset) % len(names)] for offset in range(size)
                ]
                match_id = f"table-s{size}-r{round_number:03d}-t{table_number + 1:03d}"
                match = run_match(
                    {name: agent_factories[name]() for name in table},
                    game="holdem",
                    hands=match_hands,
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
        table_sizes=sizes,
        hands_per_size=hands_per_size,
    )
