from pathlib import Path

REPOSITORY_ROOT = Path(__file__).parents[1]


def test_only_the_trivial_always_raise_example_is_shipped() -> None:
    example_agents = sorted(
        path.relative_to(REPOSITORY_ROOT).as_posix()
        for path in (REPOSITORY_ROOT / "examples").glob("*/agent.py")
    )
    assert example_agents == ["examples/always_raise/agent.py"]

    source = (REPOSITORY_ROOT / example_agents[0]).read_text(encoding="utf-8")
    assert "RaiseTo" in source
    assert "toy_private_card" not in source
    assert "private_cards" not in source
    assert "action_history" not in source


def test_no_submission_shaped_baselines_are_shipped() -> None:
    assert not list(REPOSITORY_ROOT.glob("baselines/*/agent.py"))
