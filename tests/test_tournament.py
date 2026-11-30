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
    assert len(holdem.matches) == 4
    assert all(standing.hands == 8 for standing in holdem.standings)
    assert all(2 <= len(match.players) <= 6 for match in holdem.matches)
    assert sum(standing.total_chips for standing in holdem.standings) == 0
