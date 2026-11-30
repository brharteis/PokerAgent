import json

import pytest

from arena.baselines import AlwaysRaiseAgent
from arena.match import load_replays, run_kuhn_match


def test_replay_is_complete_and_reproducible(tmp_path) -> None:
    left_path = tmp_path / "left.jsonl"
    right_path = tmp_path / "right.jsonl"

    for path in (left_path, right_path):
        run_kuhn_match(
            {"alice": AlwaysRaiseAgent(), "bob": AlwaysRaiseAgent()},
            hands=5,
            seed=44,
            replay_path=path,
        )

    assert left_path.read_text() == right_path.read_text()
    records = list(load_replays(left_path))
    assert len(records) == 5
    assert all(record["seed"] is not None for record in records)
    assert all(len(record["private_cards"]) == 2 for record in records)
    assert all(record["undealt_card"] in {"J", "Q", "K"} for record in records)
    assert all(sum(record["payouts"]) == 0 for record in records)
    assert json.loads(left_path.read_text().splitlines()[0])["schema_version"] == 1


def test_replay_json_error_names_file_and_line(tmp_path) -> None:
    replay = tmp_path / "broken.jsonl"
    replay.write_text('{"valid": true}\n{"bad": }\n', encoding="utf-8")
    with pytest.raises(ValueError) as error:
        list(load_replays(replay))
    assert f"{replay}:2:" in str(error.value)


def test_replay_rejects_nonstandard_json_number_with_file_and_line(tmp_path) -> None:
    replay = tmp_path / "nan.jsonl"
    replay.write_text('{"payouts": [NaN, 1]}\n', encoding="utf-8")
    with pytest.raises(ValueError) as error:
        list(load_replays(replay))
    assert f"{replay}:1:" in str(error.value)
    assert "nonstandard number" in str(error.value)
