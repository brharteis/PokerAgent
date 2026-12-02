"""Auditable reports derived from completed tournament replays."""

from __future__ import annotations

import csv
import json
import math
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from arena.match.replay import load_replays
from arena.tournament.scheduler import TournamentResult


@dataclass
class _AgentStats:
    hands: int = 0
    chips: int = 0
    sum_squares: int = 0
    wins: int = 0
    losses: int = 0
    pushes: int = 0
    showdowns: int = 0
    actions: Counter[str] = field(default_factory=Counter)
    seats: dict[str, dict[str, int]] = field(default_factory=dict)
    table_sizes: dict[str, dict[str, int | float]] = field(default_factory=dict)
    opponents: dict[str, dict[str, int]] = field(default_factory=dict)
    trend: list[list[int]] = field(default_factory=lambda: [[0, 0]])


def _csv_text(value: str) -> str:
    """Keep untrusted metadata from becoming a spreadsheet formula."""
    return f"'{value}" if value.lstrip().startswith(("=", "+", "-", "@")) else value


def _validated_hand(
    hand: dict[str, Any], path: Path, line: int
) -> tuple[list[str], list[int], bool, list[dict[str, Any]]]:
    """Check replay fields used by scoring before trusting a JSON record."""
    location = f"{path}:{line}"
    players = hand.get("players")
    payouts = hand.get("payouts")
    events = hand.get("events")
    if (
        not isinstance(players, list)
        or not 2 <= len(players) <= 9
        or not all(isinstance(name, str) for name in players)
    ):
        raise ValueError(
            f"Invalid replay record {location}: players must name 2–9 seats"
        )
    if (
        not isinstance(payouts, list)
        or len(payouts) != len(players)
        or not all(type(amount) is int for amount in payouts)
    ):
        raise ValueError(
            f"Invalid replay record {location}: payouts must match the seats"
        )
    if not isinstance(events, list) or not all(
        isinstance(event, dict) for event in events
    ):
        raise ValueError(f"Invalid replay record {location}: events must be a list")
    finished = [event for event in events if event.get("type") == "hand_finished"]
    if len(finished) != 1 or not isinstance(finished[0].get("showdown"), bool):
        raise ValueError(
            f"Invalid replay record {location}: expected one hand_finished event"
        )
    for event in events:
        if event.get("type") != "action":
            continue
        action = event.get("action")
        if (
            event.get("player_id") not in players
            or not isinstance(action, dict)
            or action.get("type") not in {"fold", "check", "call", "raise_to"}
        ):
            raise ValueError(f"Invalid replay record {location}: malformed action")
    return players, payouts, finished[0]["showdown"], events


def build_report(
    result: TournamentResult,
    replay_dir: Path,
    source_files: dict[str, str],
    metadata_by_team: dict[str, dict[str, Any]],
    *,
    timeout_ms: float,
) -> dict[str, Any]:
    """Summarize every hand, action, matchup, fault, and seat from replay data."""
    stats = {name: _AgentStats() for name in source_files}
    matches: list[dict[str, Any]] = []
    for match in result.matches:
        replay_file = replay_dir / f"{match.match_id}.jsonl"
        seen = 0
        match_chips = dict.fromkeys(match.players, 0)
        for hand in load_replays(replay_file):
            seen += 1
            players, payouts, showdown, events = _validated_hand(
                hand, replay_file, seen
            )
            if len(players) != len(match.players) or set(players) != set(match.players):
                raise ValueError(f"Unexpected players in {replay_file}:{seen}")
            if sum(payouts) != 0:
                raise ValueError(f"Non-zero-sum hand in {replay_file}:{seen}")
            for seat, name in enumerate(players):
                row = stats[name]
                payout = payouts[seat]
                row.hands += 1
                row.chips += payout
                match_chips[name] += payout
                row.sum_squares += payout * payout
                row.wins += payout > 0
                row.losses += payout < 0
                row.pushes += payout == 0
                row.showdowns += bool(showdown)
                seat_row = row.seats.setdefault(str(seat), {"hands": 0, "chips": 0})
                seat_row["hands"] += 1
                seat_row["chips"] += payout
                table_row = row.table_sizes.setdefault(
                    str(len(players)), {"hands": 0, "chips": 0}
                )
                table_row["hands"] += 1
                table_row["chips"] += payout
                for opponent in players:
                    if opponent == name:
                        continue
                    opponent_row = row.opponents.setdefault(
                        opponent, {"hands": 0, "chips": 0}
                    )
                    opponent_row["hands"] += 1
                    opponent_row["chips"] += payout
                # Keep the dashboard small even for long grading runs.
                expected_hands = (
                    (result.hands_per_size or result.hands_per_matchup)
                    * len(result.table_sizes)
                    if result.game == "holdem"
                    else result.hands_per_matchup * (len(stats) - 1)
                )
                stride = max(1, expected_hands // 200)
                if row.hands % stride == 0:
                    row.trend.append([row.hands, row.chips])
            for event in events:
                if event["type"] == "action":
                    stats[event["player_id"]].actions[event["action"]["type"]] += 1
        if seen != match.hands:
            raise ValueError(
                f"Expected {match.hands} hands in {replay_file}; found {seen}"
            )
        if tuple(match_chips[name] for name in match.players) != match.total_payouts:
            raise ValueError(
                f"Replay payouts disagree with match result: {replay_file}"
            )
        matches.append(
            {
                "id": match.match_id,
                "players": list(match.players),
                "seed": match.seed,
                "hands": match.hands,
                "chips": dict(zip(match.players, match.total_payouts, strict=True)),
                "faults": {
                    name: {
                        "timeouts": match.timeouts[index],
                        "invalid_actions": match.invalid_actions[index],
                        "crashes": match.crashes[index],
                    }
                    for index, name in enumerate(match.players)
                },
                "replay": f"replays/{match.match_id}.jsonl",
            }
        )

    agents: list[dict[str, Any]] = []
    for rank, standing in enumerate(result.standings, 1):
        row = stats[standing.player_id]
        metadata = metadata_by_team[standing.player_id]
        if row.hands != standing.hands or row.chips != standing.total_chips:
            raise ValueError(f"Replay totals disagree for {standing.player_id}")
        if row.trend[-1] != [row.hands, row.chips]:
            row.trend.append([row.hands, row.chips])
        for table_row in row.table_sizes.values():
            table_row["chips_per_100"] = 100 * table_row["chips"] / table_row["hands"]
            if result.game == "holdem":
                table_row["bb_per_100"] = table_row["chips_per_100"] / 2
        variance = (
            (row.sum_squares - row.chips * row.chips / row.hands) / (row.hands - 1)
            if row.hands > 1
            else 0.0
        )
        standard_error = 100 * math.sqrt(max(variance, 0.0) / row.hands)
        agents.append(
            {
                "rank": rank,
                "name": standing.player_id,
                "team": standing.player_id,
                "agent_name": str(metadata.get("agent_name") or standing.player_id),
                "version": str(metadata.get("version") or ""),
                "authors": metadata.get("authors", []),
                "metadata": metadata,
                "source": source_files[standing.player_id],
                "hands": row.hands,
                "chips": row.chips,
                "chips_per_100": standing.chips_per_100,
                "bb_per_100": standing.chips_per_100 / 2
                if result.game == "holdem"
                else None,
                "standard_error_per_100": standard_error,
                "wins": row.wins,
                "losses": row.losses,
                "pushes": row.pushes,
                "showdowns": row.showdowns,
                "actions": dict(row.actions),
                "seats": row.seats,
                "table_sizes": row.table_sizes,
                "opponents": row.opponents,
                "trend": row.trend,
                "timeouts": standing.timeouts,
                "invalid_actions": standing.invalid_actions,
                "crashes": standing.crashes,
            }
        )
    return {
        "schema_version": 1,
        "game": result.game,
        "seed": result.seed,
        "hands_per_matchup": result.hands_per_matchup,
        "requested_hands_per_size": result.hands_per_matchup
        if result.game == "holdem"
        else None,
        "rounds": result.rounds,
        "table_sizes": list(result.table_sizes),
        "hands_per_size": result.hands_per_size,
        "total_hands": sum(match.hands for match in result.matches),
        "timeout_ms": timeout_ms,
        "agents": agents,
        "matches": matches,
        "notes": [
            "Hold'em scores use bb/100 with a two-chip big blind."
            if result.game == "holdem"
            else "Toy-game scores use net chips per 100 hands; there are no blinds.",
            "Standard error is descriptive; hands within a matchup are not "
            "independent.",
            "Hold'em opponent rows show results while sharing a table, not "
            "pairwise zero-sum results."
            if result.game == "holdem"
            else "Opponent rows are heads-up results.",
            "Hold'em tables use the selected exact sizes; each team receives the "
            "same number of hands at every size."
            if result.game == "holdem"
            else "Each toy-game matchup has two seats.",
            "Action counts include referee fallback actions after agent faults.",
            "Replays contain hidden cards and are instructor/debug artifacts.",
            "Agent code runs in-process; use only trusted files for this "
            "development runner.",
        ],
    }


def write_report(report: dict[str, Any], output_dir: Path) -> None:
    """Write machine-readable, spreadsheet-friendly, and readable scoreboards."""
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    columns = (
        "rank",
        "team",
        "agent_name",
        "version",
        "authors",
        "hands",
        "chips",
        "chips_per_100",
        "bb_per_100",
        "bb_per_100_2",
        "bb_per_100_6",
        "bb_per_100_9",
        "standard_error_per_100",
        "wins",
        "losses",
        "pushes",
        "showdowns",
        "fold",
        "check",
        "call",
        "raise_to",
        "timeouts",
        "invalid_actions",
        "crashes",
        "source",
    )
    with (output_dir / "scoreboard.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        for agent in report["agents"]:
            writer.writerow(
                {
                    key: agent["actions"].get(key, 0)
                    if key in {"fold", "check", "call", "raise_to"}
                    else _csv_text("; ".join(agent["authors"]))
                    if key == "authors" and isinstance(agent["authors"], list)
                    else _csv_text(agent[key])
                    if key in {"team", "agent_name", "version", "source"}
                    else agent["table_sizes"]
                    .get(key.removeprefix("bb_per_100_"), {})
                    .get("bb_per_100", "")
                    if key.startswith("bb_per_100_")
                    else agent[key]
                    for key in columns
                }
            )

    is_holdem = report["game"] == "holdem"
    score_label = "bb/100" if is_holdem else "Chips/100"
    lines = [
        "# Texas Hold'em tournament report"
        if report["game"] == "holdem"
        else f"# {report['game'].title()} tournament report",
        "",
        f"Seed: {report['seed']} · {report['total_hands']} hands · "
        + (
            f"{report['hands_per_size']} hands per team per table size "
            f"({', '.join(map(str, report['table_sizes']))} seats)"
            f" from a {report['requested_hands_per_size']}-hand target"
            if is_holdem
            else f"{report['hands_per_matchup']} hands per matchup"
        )
        + " · "
        + f"{report['timeout_ms']:g} ms action timeout",
        "",
        f"| Rank | Team | Agent | Version | Hands | Chips | {score_label} | "
        + "".join(f"{size}-seat bb/100 | " for size in report["table_sizes"])
        + "SE/100 | W–L–P | Showdowns | Faults |",
        "| ---: | :--- | :--- | :--- | ---: | ---: | ---: | "
        + "---: | " * len(report["table_sizes"])
        + "---: | :--- | ---: | ---: |",
    ]
    for agent in report["agents"]:
        faults = agent["timeouts"] + agent["invalid_actions"] + agent["crashes"]
        size_scores = "".join(
            f"{agent['table_sizes'][str(size)]['bb_per_100']:+.2f} | "
            for size in report["table_sizes"]
        )
        lines.append(
            f"| {agent['rank']} | {agent['team'].replace('|', '&#124;')} | "
            f"{agent['agent_name'].replace('|', '&#124;')} | "
            f"{agent['version'].replace('|', '&#124;')} | "
            f"{agent['hands']} | {agent['chips']:+d} | "
            f"{(agent['bb_per_100'] if is_holdem else agent['chips_per_100']):+.2f} | "
            f"{size_scores}"
            f"{(agent['standard_error_per_100'] / (2 if is_holdem else 1)):.2f} | "
            f"{agent['wins']}–{agent['losses']}–{agent['pushes']} | "
            f"{agent['showdowns']} | {faults} |"
        )
    lines.extend(["", "## Agent details", ""])
    for agent in report["agents"]:
        actions = agent["actions"]
        action_text = ", ".join(
            f"{name}: {actions.get(name, 0)}"
            for name in ("fold", "check", "call", "raise_to")
        )
        seat_text = "; ".join(
            f"seat {seat}: {value['chips']:+d} chips / {value['hands']} hands"
            for seat, value in agent["seats"].items()
        )
        table_text = "; ".join(
            f"{size} players: {value['chips']:+d} chips / {value['hands']} hands"
            + (f" ({value['bb_per_100']:+.2f} bb/100)" if is_holdem else "")
            for size, value in agent["table_sizes"].items()
        )
        lines.extend(
            [
                f"### {agent['team']}",
                "",
                f"- Agent: {agent['agent_name']} "
                f"(version {agent['version'] or 'unspecified'})",
                "- Authors: "
                + (
                    ", ".join(agent["authors"])
                    if isinstance(agent["authors"], list)
                    else str(agent["authors"])
                ),
                f"- Source: `{agent['source']}`",
                f"- Record: {agent['wins']} wins, {agent['losses']} losses, "
                f"{agent['pushes']} pushes; {agent['showdowns']} showdowns",
                f"- Actions: {action_text}",
                f"- Seats: {seat_text}",
                f"- Table sizes: {table_text}",
                f"- Faults: {agent['timeouts']} timeouts, "
                f"{agent['invalid_actions']} invalid actions, "
                f"{agent['crashes']} crashes",
                "",
            ]
        )
    lines.extend(["", "## Tables" if is_holdem else "## Matchups", ""])
    for match in report["matches"]:
        result_text = ", ".join(
            f"{name}: {match['chips'][name]:+d}" for name in match["players"]
        )
        lines.append(
            f"- {result_text} ({match['hands']} hands; [replay]({match['replay']}))"
        )
    lines.extend(["", "## Interpretation", ""])
    lines.extend(f"- {note}" for note in report["notes"])
    (output_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
