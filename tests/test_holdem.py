import json
from dataclasses import asdict

import pytest

from arena.api.actions import Call, Check, Fold, RaiseTo
from arena.games.base import IllegalActionError
from arena.games.holdem import HoldemHand
from arena.match.runner import run_match


class PassiveAgent:
    def act(self, observation, legal_actions):
        del observation
        return next(
            action for action in legal_actions if isinstance(action, (Check, Call))
        )


def test_holdem_observation_hides_deck_and_opponent_cards() -> None:
    hand = HoldemHand(("a", "b", "c"), seed=17, hand_id="holdem-1")
    seen = hand.observe(hand.current_player)
    assert seen.game == "holdem"
    assert len(seen.private_cards) == 2
    assert seen.board_cards == ()
    assert seen.dealer_seat == 2
    visible = str(asdict(seen))
    for seat, cards in enumerate(hand._hole):
        if seat != seen.seat:
            assert cards[0] not in visible
            assert cards[1] not in visible
    assert "_deck" not in visible


def test_holdem_all_in_runout_and_chip_conservation() -> None:
    hand = HoldemHand(
        ("a", "b", "c"),
        seed=3,
        hand_id="holdem-2",
        starting_stacks=(10, 20, 30),
    )
    while not hand.finished:
        seat = hand.current_player
        actions = hand.legal_actions(seat)
        raises = [action for action in actions if isinstance(action, RaiseTo)]
        action = (
            raises[-1]
            if raises
            else next(action for action in actions if isinstance(action, (Check, Call)))
        )
        hand.apply_action(seat, action)
    result = hand.result()
    assert len(hand.audit_replay()["board"]) == 5
    assert sum(result.payouts) == 0
    assert result.showdown
    assert result.winner_ids == ("a", "b")
    assert result.payouts == (20, 0, -20)
    assert set(hand.audit_replay()["starting_stacks"]) == {10, 20, 30}


def test_holdem_split_pot_on_board_straight() -> None:
    hand = HoldemHand(("a", "b"), seed=65, hand_id="holdem-tie")
    while not hand.finished:
        actions = hand.legal_actions(hand.current_player)
        hand.apply_action(
            hand.current_player,
            next(action for action in actions if isinstance(action, (Check, Call))),
        )
    assert hand.result().winner_ids == ("a", "b")
    assert hand.result().payouts == (0, 0)


def test_holdem_accepts_arbitrary_legal_raise_to_amount() -> None:
    hand = HoldemHand(("a", "b", "c"), seed=8, hand_id="holdem-range")
    seat = hand.current_player
    observation = hand.observe(seat)
    assert observation.min_raise_to is not None
    assert observation.max_raise_to is not None
    offered = set(hand.legal_actions(seat))
    amount = next(
        value
        for value in range(observation.min_raise_to, observation.max_raise_to + 1)
        if RaiseTo(value) not in offered
    )
    hand.apply_action(seat, RaiseTo(amount))
    assert hand.observe(seat).action_history[-1].action == RaiseTo(amount)

    with pytest.raises(IllegalActionError):
        hand.apply_action(hand.current_player, RaiseTo(10_000))

    class CustomAgent:
        def act(self, observation, legal_actions):
            if (
                observation.min_raise_to is not None
                and observation.max_raise_to is not None
            ):
                for value in range(
                    observation.min_raise_to, observation.max_raise_to + 1
                ):
                    candidate = RaiseTo(value)
                    if candidate not in legal_actions:
                        return candidate
            return next(
                action for action in legal_actions if isinstance(action, (Check, Call))
            )

    result = run_match(
        {"custom": CustomAgent(), "passive": PassiveAgent()},
        game="holdem",
        hands=4,
        seed=8,
    )
    assert result.invalid_actions == (0, 0)
    assert sum(result.total_payouts) == 0


def test_holdem_six_seat_rotation_and_replay(tmp_path) -> None:
    players = {f"team-{seat}": PassiveAgent() for seat in range(6)}
    replay = tmp_path / "holdem.jsonl"
    first = run_match(players, game="holdem", hands=6, seed=3, replay_path=replay)
    second = run_match(players, game="holdem", hands=6, seed=3)
    assert first == second
    assert sum(first.total_payouts) == 0
    hands = [json.loads(line) for line in replay.read_text().splitlines()]
    assert len(hands) == 6
    assert all(len(hand["players"]) == 6 for hand in hands)
    assert all(len(hand["board"]) == 5 for hand in hands)
    assert all(len(hand["private_cards"]) == 6 for hand in hands)
    assert {hand["players"][0] for hand in hands} == set(players)
    for hand in hands:
        cards = (
            [card for hole in hand["private_cards"] for card in hole]
            + hand["board"]
            + hand["burn_cards"]
            + hand["undealt_cards"]
        )
        assert len(cards) == len(set(cards)) == 52


def test_holdem_nine_seats_rotate_and_replay(tmp_path) -> None:
    players = {f"team-{seat}": PassiveAgent() for seat in range(9)}
    replay = tmp_path / "nine-seat.jsonl"
    first = run_match(players, game="holdem", hands=9, seed=31, replay_path=replay)
    second = run_match(players, game="holdem", hands=9, seed=31)
    assert first.total_payouts == second.total_payouts
    assert sum(first.total_payouts) == 0
    hands = [json.loads(line) for line in replay.read_text().splitlines()]
    assert len(hands) == 9
    assert all(len(hand["players"]) == 9 for hand in hands)
    assert {hand["players"][0] for hand in hands} == set(players)
    assert all(len(hand["private_cards"]) == 9 for hand in hands)


def test_holdem_fold_settles_without_board() -> None:
    hand = HoldemHand(("a", "b"), seed=4, hand_id="holdem-fold")
    assert Fold() in hand.legal_actions(hand.current_player)
    hand.apply_action(hand.current_player, Fold())
    assert hand.finished
    assert hand.audit_replay()["board"] == []
    assert sum(hand.result().payouts) == 0
