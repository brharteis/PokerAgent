"""JSONL replay persistence."""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any, TextIO


class ReplayWriter:
    """Append complete hand records as one JSON object per line."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._file: TextIO = self.path.open("a", encoding="utf-8")

    def write(self, record: Mapping[str, Any]) -> None:
        self._file.write(json.dumps(record, sort_keys=True, separators=(",", ":")))
        self._file.write("\n")
        self._file.flush()

    def close(self) -> None:
        self._file.close()

    def __enter__(self) -> ReplayWriter:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


def load_replays(path: str | Path) -> Iterator[dict[str, Any]]:
    """Yield validated top-level JSON objects from a replay JSONL file."""
    replay_path = Path(path).expanduser().resolve()
    try:
        with replay_path.open(encoding="utf-8-sig") as replay_file:
            for line_number, line in enumerate(replay_file, start=1):
                if not line.strip():
                    continue
                try:
                    value = json.loads(line, parse_constant=_reject_constant)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"Invalid JSON in {replay_path}:{line_number}:"
                        f"{exc.colno}: {exc.msg}"
                    ) from exc
                except ValueError as exc:
                    raise ValueError(
                        f"Invalid JSON in {replay_path}:{line_number}: {exc}"
                    ) from exc
                if not isinstance(value, dict):
                    raise ValueError(
                        f"JSON record in {replay_path}:{line_number} must be an object"
                    )
                yield value
    except UnicodeError as exc:
        raise ValueError(
            f"Cannot decode JSON file {replay_path} as UTF-8: {exc}"
        ) from exc
    except OSError as exc:
        raise ValueError(f"Cannot read JSON file {replay_path}: {exc}") from exc


def _reject_constant(value: str) -> None:
    raise ValueError(f"nonstandard number {value!r}")
