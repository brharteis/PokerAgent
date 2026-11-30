from pathlib import Path

import pytest

from arena.submissions import SubmissionError, load_submission, validate_submission


def make_submission(path: Path, source: str) -> Path:
    path.mkdir()
    (path / "agent.py").write_text(source)
    (path / "metadata.json").write_text(
        '{"agent_name": "StudentAgent", "team": "Test Team"}'
    )
    return path


def test_submission_loader_accepts_structural_agent(tmp_path) -> None:
    path = make_submission(
        tmp_path / "student",
        """
class Agent:
    def act(self, observation, legal_actions):
        return legal_actions[0]

def create_agent():
    return Agent()
""",
    )
    loaded = load_submission(path)
    assert loaded.display_name == "StudentAgent"
    assert type(loaded.agent).__name__ == "Agent"
    assert validate_submission(path, hands=8).passed


def test_submission_validator_reports_invalid_agent(tmp_path) -> None:
    path = make_submission(
        tmp_path / "student",
        """
class Agent:
    def act(self, observation, legal_actions):
        return object()

def create_agent():
    return Agent()
""",
    )
    report = validate_submission(path, hands=4)
    assert not report.passed
    assert any(
        name == "legal actions are returned" and not ok for name, ok, _ in report.checks
    )


def test_submission_validator_detects_observation_mutation(tmp_path) -> None:
    path = make_submission(
        tmp_path / "student",
        """
class Agent:
    def act(self, observation, legal_actions):
        object.__setattr__(observation, "pot", 999)
        return legal_actions[0]

def create_agent():
    return Agent()
""",
    )
    report = validate_submission(path, hands=4)
    assert any(
        name == "observation is not mutated" and not ok for name, ok, _ in report.checks
    )


def test_submission_validator_supports_leduc_and_holdem(tmp_path) -> None:
    path = make_submission(
        tmp_path / "student",
        """class Agent:
    def act(self, observation, legal_actions):
        return legal_actions[0]

def create_agent():
    return Agent()
""",
    )
    assert validate_submission(path, game="leduc", hands=6).passed
    assert validate_submission(path, game="holdem", hands=6).passed


def test_submission_factory_system_exit_reports_file(tmp_path) -> None:
    path = make_submission(
        tmp_path / "student",
        "def create_agent():\n    raise SystemExit('oops')\n",
    )
    with pytest.raises(SubmissionError) as error:
        load_submission(path)
    assert str(path / "agent.py") in str(error.value)


def test_validator_fails_for_invalid_json_and_names_the_file(tmp_path) -> None:
    path = make_submission(
        tmp_path / "student",
        "class Agent:\n"
        "    def act(self, observation, legal_actions):\n"
        "        return legal_actions[0]\n"
        "def create_agent():\n"
        "    return Agent()\n",
    )
    config = path / "model" / "weights.json"
    config.parent.mkdir()
    config.write_text('{"weights": [1,}', encoding="utf-8")
    report = validate_submission(path, game="leduc", hands=4)
    assert not report.passed
    assert str(config) in report.checks[0][2]
    assert "Invalid JSON" in report.checks[0][2]


def test_validator_fails_for_missing_metadata_json(tmp_path) -> None:
    path = make_submission(
        tmp_path / "student",
        "class Agent:\n"
        "    def act(self, observation, legal_actions):\n"
        "        return legal_actions[0]\n"
        "def create_agent():\n"
        "    return Agent()\n",
    )
    (path / "metadata.json").unlink()
    report = validate_submission(path, hands=4)
    assert not report.passed
    assert str(path / "metadata.json") in report.checks[0][2]


@pytest.mark.parametrize(
    ("content", "message"),
    [
        (b'{"x": 1, "x": 2}', "duplicate key"),
        (b'{"x": NaN}', "nonstandard number"),
        (b"\xff", "Cannot decode JSON"),
    ],
)
def test_validator_rejects_other_invalid_json_forms(
    tmp_path, content: bytes, message: str
) -> None:
    path = make_submission(
        tmp_path / "student",
        "class Agent:\n"
        "    def act(self, observation, legal_actions):\n"
        "        return legal_actions[0]\n"
        "def create_agent():\n"
        "    return Agent()\n",
    )
    config = path / "model.json"
    config.write_bytes(content)
    report = validate_submission(path, hands=4)
    assert not report.passed
    assert str(config) in report.checks[0][2]
    assert message in report.checks[0][2]
