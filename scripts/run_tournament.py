"""Run a poker tournament from submission directories or .py agents.

Usage: uv run python scripts/run_tournament.py ./submissions --hands 1000
Each submission directory needs agent.py with create_agent() and metadata.json.
"""

from __future__ import annotations

import argparse
import hashlib
import math
import subprocess
import sys
import unicodedata
from datetime import UTC, datetime
from pathlib import Path

from arena.submissions import SubmissionError, load_submission
from arena.tournament import run_round_robin, run_table_tournament
from arena.tournament.dashboard import write_dashboard
from arena.tournament.report import build_report, write_report


def _sources(root: Path) -> list[Path]:
    files = sorted(
        path
        for path in root.glob("*.py")
        if path.is_file() and path.name != "__init__.py"
    )
    for directory in sorted(root.iterdir()):
        if not directory.is_dir() or directory.name.startswith("."):
            continue
        if directory.name == "__pycache__":
            continue
        if not (directory / "agent.py").is_file():
            raise ValueError(f"Submission directory is missing agent.py: {directory}")
        files.append(directory)
    return files


def _git_commit() -> str | None:
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parents[1],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return None
    return completed.stdout.strip() if completed.returncode == 0 else None


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _clean_label(value: str, *, field: str, metadata_file: Path) -> str:
    label = value.strip()
    if not label:
        raise ValueError(f"{metadata_file}: {field} must not be empty")
    if any(unicodedata.category(char) == "Cc" for char in label):
        raise ValueError(f"{metadata_file}: {field} contains a control character")
    return label


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "agents", type=Path, help="directory of submission folders or .py agents"
    )
    parser.add_argument("--game", choices=("kuhn", "leduc", "holdem"), default="kuhn")
    parser.add_argument(
        "--hands",
        type=int,
        default=1000,
        help=(
            "hands per toy-game matchup, or target hands per team per "
            "Hold'em table size"
        ),
    )
    parser.add_argument("--rounds", type=int, default=6, help="Hold'em seating cycles")
    parser.add_argument(
        "--table-sizes",
        nargs="+",
        type=int,
        metavar="SEATS",
        help="Hold'em table sizes, selected from 2 6 9 (default: all feasible sizes)",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--timeout-ms", type=float)
    parser.add_argument("--output", type=Path, help="new report directory")
    args = parser.parse_args(argv)
    try:
        root = args.agents.expanduser().resolve()
        if not root.is_dir():
            raise ValueError(f"Agent directory does not exist: {root}")
        if args.hands <= 0:
            raise ValueError("--hands must be positive")
        timeout_ms = (
            args.timeout_ms
            if args.timeout_ms is not None
            else {"kuhn": 100.0, "leduc": 250.0, "holdem": 500.0}[args.game]
        )
        if not math.isfinite(timeout_ms) or timeout_ms <= 0:
            raise ValueError("--timeout-ms must be a positive finite number")
        if args.rounds <= 0:
            raise ValueError("--rounds must be positive")
        if args.table_sizes is not None and args.game != "holdem":
            raise ValueError("--table-sizes is only valid with --game holdem")
        paths = _sources(root)

        factories = {}
        source_files = {}
        source_hashes = {}
        metadata_by_team = {}
        team_paths = {}
        for path in paths:
            metadata_file = path / "metadata.json" if path.is_dir() else path
            if path.is_dir() and not metadata_file.is_file():
                raise ValueError(f"Missing JSON file: {metadata_file}")
            loaded = load_submission(path)
            team_value = loaded.metadata.get("team")
            if path.is_dir() and not isinstance(team_value, str):
                raise ValueError(f"{metadata_file}: team must be text")
            for key in ("agent_name", "version"):
                value = loaded.metadata.get(key)
                if value is not None and not isinstance(value, str):
                    raise ValueError(f"{metadata_file}: {key} must be text")
                if isinstance(value, str):
                    _clean_label(value, field=key, metadata_file=metadata_file)
            authors = loaded.metadata.get("authors")
            if authors is not None and (
                not isinstance(authors, list)
                or not all(isinstance(author, str) for author in authors)
            ):
                raise ValueError(f"{metadata_file}: authors must be a list of text")
            if isinstance(authors, list):
                for index, author in enumerate(authors):
                    _clean_label(
                        author, field=f"authors[{index}]", metadata_file=metadata_file
                    )
            team = (
                _clean_label(team_value, field="team", metadata_file=metadata_file)
                if isinstance(team_value, str)
                else loaded.display_name
            )
            existing = team_paths.get(team.casefold())
            if existing is not None:
                raise ValueError(
                    f"Duplicate team name {team!r} in {metadata_file} and {existing}"
                )
            team_paths[team.casefold()] = metadata_file
            factories[team] = lambda path=path: load_submission(path).agent
            source = path / "agent.py" if path.is_dir() else path
            source_files[team] = str(source)
            source_hashes[team] = _sha256(source)
            metadata_by_team[team] = loaded.metadata
        if len(factories) < 2:
            raise ValueError(f"Expected at least two submissions under {root}")

        stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S-%f")
        output = (
            (args.output or Path("data/tournaments") / f"run-{stamp}")
            .expanduser()
            .resolve()
        )
        if output.is_relative_to(root):
            raise ValueError("--output must be outside the submission directory")
        if output.exists() and not output.is_dir():
            raise ValueError(f"Output path is not a directory: {output}")
        if output.exists() and any(output.iterdir()):
            raise ValueError(f"Output directory must be empty: {output}")
        replay_dir = output / "replays"
        if args.game == "holdem":
            tournament = run_table_tournament(
                factories,
                hands_per_matchup=args.hands,
                rounds=args.rounds,
                table_sizes=tuple(args.table_sizes) if args.table_sizes else None,
                seed=args.seed,
                action_timeout_seconds=timeout_ms / 1000,
                replay_dir=replay_dir,
            )
        else:
            tournament = run_round_robin(
                factories,
                game=args.game,
                hands_per_matchup=args.hands,
                seed=args.seed,
                action_timeout_seconds=timeout_ms / 1000,
                replay_dir=replay_dir,
            )
        report = build_report(
            tournament,
            replay_dir,
            source_files,
            metadata_by_team,
            timeout_ms=timeout_ms,
        )
        lock_file = Path(__file__).resolve().parents[1] / "uv.lock"
        report["environment"] = {
            "python": sys.version.split()[0],
            "arena_git_commit": _git_commit(),
            "uv_lock_sha256": _sha256(lock_file) if lock_file.exists() else None,
            "source_sha256": source_hashes,
        }
        write_report(report, output)
        write_dashboard(report, output / "dashboard.html")
    except (OSError, ValueError, SubmissionError) as exc:
        parser.exit(2, f"error: {exc}\n")

    print(
        f"{args.game.title()} tournament: {report['total_hands']} hands, "
        f"seed {args.seed}"
    )
    if args.game == "holdem":
        print(
            f"Table sizes: {', '.join(map(str, report['table_sizes']))}; "
            f"{report['hands_per_size']} hands per team per size"
        )
    score_label = "bb/100" if args.game == "holdem" else "chips/100"
    print(f"rank team                     chips   {score_label:>9}   SE/100  faults")
    for agent in report["agents"]:
        faults = agent["timeouts"] + agent["invalid_actions"] + agent["crashes"]
        unit = 2 if args.game == "holdem" else 1
        print(
            f"{agent['rank']:4d} {agent['name'][:24]:24} "
            f"{agent['chips']:+7d} {agent['chips_per_100'] / unit:+11.2f} "
            f"{agent['standard_error_per_100'] / unit:8.2f} {faults:7d}"
        )
    print(f"Dashboard: {output / 'dashboard.html'}")
    print(f"Report:    {output / 'report.md'}")
    print(f"CSV:       {output / 'scoreboard.csv'}")
    print(f"JSON:      {output / 'report.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
