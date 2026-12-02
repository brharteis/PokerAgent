import json
import subprocess
import sys
from pathlib import Path

import pytest

from arena.submissions import SubmissionError, load_submission

ROOT = Path(__file__).resolve().parents[1]


def test_flat_python_agents_produce_dashboard_and_auditable_report(tmp_path) -> None:
    agents = tmp_path / "agents"
    agents.mkdir()
    (agents / "checker.py").write_text(
        """from arena import Check
class Agent:
    def act(self, observation, legal_actions):
        return next(
            (a for a in legal_actions if isinstance(a, Check)),
            legal_actions[0],
        )
def create_agent():
    return Agent()
""",
        encoding="utf-8",
    )
    (agents / "first.py").write_text(
        """class Agent:
    def act(self, observation, legal_actions):
        return legal_actions[0]
def create_agent():
    return Agent()
""",
        encoding="utf-8",
    )
    assert load_submission(agents / "checker.py").display_name == "checker"

    output = tmp_path / "results"
    run = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/run_tournament.py"),
            str(agents),
            "--hands",
            "12",
            "--seed",
            "7",
            "--output",
            str(output),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert run.returncode == 0, run.stderr
    report = json.loads((output / "report.json").read_text(encoding="utf-8"))
    assert report["total_hands"] == 12
    assert len(report["agents"]) == 2
    assert sum(row["chips"] for row in report["agents"]) == 0
    assert all(row["hands"] == 12 for row in report["agents"])
    assert all(row["seats"]["0"]["hands"] == 6 for row in report["agents"])
    assert all(row["seats"]["1"]["hands"] == 6 for row in report["agents"])
    assert all(sum(row["actions"].values()) > 0 for row in report["agents"])
    assert (output / "dashboard.html").is_file()
    assert (output / "scoreboard.csv").is_file()
    assert (output / "report.md").is_file()
    replay = output / report["matches"][0]["replay"]
    assert len(replay.read_text(encoding="utf-8").splitlines()) == 12


def test_submission_folders_use_team_and_preserve_metadata(tmp_path) -> None:
    submissions = tmp_path / "submissions"
    submissions.mkdir()
    example = submissions / "student_upload_001"
    example.mkdir()
    (example / "agent.py").write_text(
        """class Agent:
    def act(self, observation, legal_actions):
        return legal_actions[0]
def create_agent():
    return Agent()
""",
        encoding="utf-8",
    )
    (example / "metadata.json").write_text(
        json.dumps(
            {"team": "AgentRaj", "agent_name": "Example", "authors": ["a", "b", "c"]}
        ),
        encoding="utf-8",
    )
    other = submissions / "student_upload_002"
    other.mkdir()
    (other / "agent.py").write_text(
        """class Agent:
    def act(self, observation, legal_actions):
        return legal_actions[0]
def create_agent():
    return Agent()
""",
        encoding="utf-8",
    )
    (other / "metadata.json").write_text(
        json.dumps(
            {
                "team": "Second Team",
                "agent_name": "First Legal",
                "version": "2.0",
                "authors": ["d"],
                "assignment": "A01",
            }
        ),
        encoding="utf-8",
    )
    output = tmp_path / "results"
    run = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/run_tournament.py"),
            str(submissions),
            "--hands",
            "12",
            "--output",
            str(output),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert run.returncode == 0, run.stderr
    report = json.loads((output / "report.json").read_text(encoding="utf-8"))
    by_team = {row["team"]: row for row in report["agents"]}
    assert set(by_team) == {"AgentRaj", "Second Team"}
    assert by_team["AgentRaj"]["authors"] == ["a", "b", "c"]
    assert by_team["Second Team"]["agent_name"] == "First Legal"
    assert by_team["Second Team"]["version"] == "2.0"
    assert by_team["Second Team"]["metadata"]["assignment"] == "A01"
    assert "Second Team" in (output / "scoreboard.csv").read_text(encoding="utf-8")
    assert "First Legal" in (output / "dashboard.html").read_text(encoding="utf-8")


@pytest.mark.parametrize(
    ("bad_content", "expected"),
    [
        (b'{"team": "Broken",}', "Invalid JSON"),
        (b'["not an object"]', "must contain an object"),
        (b'{"team": "A", "team": "B"}', "duplicate key"),
        (b'{"team": NaN}', "nonstandard number"),
        (b'{"team": "\xff"}', "Cannot decode JSON file"),
    ],
)
def test_runner_names_bad_metadata_file(tmp_path, bad_content, expected) -> None:
    submissions = tmp_path / "submissions"
    broken = submissions / "broken"
    broken.mkdir(parents=True)
    (broken / "agent.py").write_text(
        "def create_agent():\n    return object()\n", encoding="utf-8"
    )
    metadata_file = broken / "metadata.json"
    metadata_file.write_bytes(bad_content)
    output = tmp_path / "results"
    run = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/run_tournament.py"),
            str(submissions),
            "--output",
            str(output),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert run.returncode == 2
    assert str(metadata_file) in run.stderr
    assert expected in run.stderr
    assert not output.exists()


def test_loader_names_malformed_metadata_file(tmp_path) -> None:
    submission = tmp_path / "team"
    submission.mkdir()
    (submission / "agent.py").write_text(
        "def create_agent():\n    return object()\n", encoding="utf-8"
    )
    metadata_file = submission / "metadata.json"
    metadata_file.write_text('{"team":', encoding="utf-8")
    with pytest.raises(SubmissionError) as error:
        load_submission(submission)
    assert f"{metadata_file}:1:" in str(error.value)


def test_loader_accepts_utf8_bom_metadata(tmp_path) -> None:
    submission = tmp_path / "team"
    submission.mkdir()
    (submission / "agent.py").write_text(
        "class Agent:\n    def act(self, observation, legal_actions):\n"
        "        return legal_actions[0]\n"
        "def create_agent():\n    return Agent()\n",
        encoding="utf-8",
    )
    (submission / "metadata.json").write_text(
        '{"team": "BOM Team"}', encoding="utf-8-sig"
    )
    assert load_submission(submission).metadata["team"] == "BOM Team"


def test_runner_names_missing_metadata_file(tmp_path) -> None:
    submissions = tmp_path / "submissions"
    submission = submissions / "team"
    submission.mkdir(parents=True)
    (submission / "agent.py").write_text(
        "def create_agent():\n    return object()\n", encoding="utf-8"
    )
    run = subprocess.run(
        [sys.executable, str(ROOT / "scripts/run_tournament.py"), str(submissions)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert run.returncode == 2
    assert f"Missing JSON file: {submission / 'metadata.json'}" in run.stderr


@pytest.mark.parametrize("game", ["leduc", "holdem"])
def test_runner_generates_other_game_dashboards(tmp_path, game) -> None:
    submissions = tmp_path / "submissions"
    for index in range(3):
        folder = submissions / f"upload_{index}"
        folder.mkdir(parents=True)
        (folder / "agent.py").write_text(
            """class Agent:
    def act(self, observation, legal_actions):
        return legal_actions[0]
def create_agent():
    return Agent()
""",
            encoding="utf-8",
        )
        (folder / "metadata.json").write_text(
            json.dumps({"team": f"Team {index}", "agent_name": "First"}),
            encoding="utf-8",
        )
    output = tmp_path / "results"
    run = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/run_tournament.py"),
            str(submissions),
            "--game",
            game,
            "--hands",
            "4",
            "--rounds",
            "2",
            *(["--table-sizes", "2"] if game == "holdem" else []),
            "--output",
            str(output),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert run.returncode == 0, run.stderr
    report = json.loads((output / "report.json").read_text(encoding="utf-8"))
    assert report["game"] == game
    if game == "holdem":
        assert report["table_sizes"] == [2]
        assert report["hands_per_size"] == 8
    assert report["total_hands"] == 12
    assert sum(row["chips"] for row in report["agents"]) == 0
    assert all(row["hands"] == 8 for row in report["agents"])
    assert all(
        sum(size["hands"] for size in row["table_sizes"].values()) == 8
        for row in report["agents"]
    )
    assert (output / "dashboard.html").is_file()
