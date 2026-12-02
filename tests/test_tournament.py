import pytest

from arena.baselines import AlwaysRaiseAgent
from arena.tournament import run_round_robin, run_table_tournament


def test_round_robin_plays_each_pair_and_conserves_chips() -> None:
    result = run_round_robin(
        {
            "alpha": AlwaysRaiseAgent,
            "beta": AlwaysRaiseAgent,
            "gamma": AlwaysRaiseAgent,
        },
        hands_per_matchup=10,
        seed=11,
    )
    assert len(result.matches) == 3
    assert len(result.standings) == 3
    assert all(standing.hands == 20 for standing in result.standings)
    assert sum(standing.total_chips for standing in result.standings) == 0


def test_leduc_round_robin_and_holdem_tables_balance_hands() -> None:
    factories = {f"team-{index}": AlwaysRaiseAgent for index in range(7)}
    leduc = run_round_robin(factories, game="leduc", hands_per_matchup=4, seed=3)
    assert len(leduc.matches) == 21
    assert all(standing.hands == 24 for standing in leduc.standings)
    holdem = run_table_tournament(factories, hands_per_matchup=4, rounds=2, seed=3)
    assert holdem.table_sizes == (2, 6)
    assert len(holdem.matches) == 28
    assert all(standing.hands == 144 for standing in holdem.standings)
    assert {len(match.players) for match in holdem.matches} == {2, 6}
    assert sum(standing.total_chips for standing in holdem.standings) == 0


def test_nine_team_tournament_balances_each_exact_table_size(tmp_path) -> None:
    from arena.match.replay import load_replays
    from arena.tournament.dashboard import write_dashboard
    from arena.tournament.report import build_report, write_report

    factories = {f"team-{index}": AlwaysRaiseAgent for index in range(9)}
    result = run_table_tournament(
        factories, hands_per_matchup=5, rounds=1, seed=17, replay_dir=tmp_path
    )
    assert result.table_sizes == (2, 6, 9)
    assert result.hands_per_size == 12
    assert {len(match.players) for match in result.matches} == {2, 6, 9}
    assert len(result.matches) == 13
    assert all(standing.hands == 36 for standing in result.standings)
    for size in result.table_sizes:
        counts = dict.fromkeys(factories, 0)
        for match in result.matches:
            if len(match.players) == size:
                for name in match.players:
                    counts[name] += match.hands
                assert (
                    len(list(load_replays(tmp_path / f"{match.match_id}.jsonl")))
                    == match.hands
                )
        assert set(counts.values()) == {12}
    assert sum(standing.total_chips for standing in result.standings) == 0
    report = build_report(
        result,
        tmp_path,
        {name: f"{name}/agent.py" for name in factories},
        {name: {"team": name} for name in factories},
        timeout_ms=500,
    )
    assert report["table_sizes"] == [2, 6, 9]
    assert report["hands_per_size"] == 12
    for agent in report["agents"]:
        assert {size: row["hands"] for size, row in agent["table_sizes"].items()} == {
            "2": 12,
            "6": 12,
            "9": 12,
        }
        assert agent["bb_per_100"] == pytest.approx(
            sum(row["bb_per_100"] for row in agent["table_sizes"].values()) / 3
        )
    write_report(report, tmp_path)
    write_dashboard(report, tmp_path / "dashboard.html")
    assert "bb_per_100_6" in (tmp_path / "scoreboard.csv").read_text()
    assert "9-seat bb/100" in (tmp_path / "report.md").read_text()
    assert '"table_sizes": [2, 6, 9]' in (tmp_path / "dashboard.html").read_text()


def test_table_size_selection_rejects_unsupported_or_oversized_tables() -> None:
    factories = {f"team-{index}": AlwaysRaiseAgent for index in range(6)}
    with pytest.raises(ValueError, match="selection of 2, 6, and 9"):
        run_table_tournament(factories, table_sizes=(2, 5))
    with pytest.raises(ValueError, match="exceeds 6 submissions"):
        run_table_tournament(factories, table_sizes=(9,))
