"""Render a self-contained, offline tournament dashboard."""

from __future__ import annotations

import json
from importlib.resources import files
from pathlib import Path
from typing import Any


def write_dashboard(report: dict[str, Any], output_path: Path) -> None:
    template = (
        files("arena.tournament").joinpath("dashboard.html").read_text(encoding="utf-8")
    )
    payload = json.dumps(report, ensure_ascii=False).replace("<", "\\u003c")
    output_path.write_text(
        template.replace("__REPORT_JSON__", payload), encoding="utf-8"
    )
