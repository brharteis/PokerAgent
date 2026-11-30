from dataclasses import asdict

import pytest

from arena.api.actions import Call, Check, Fold, RaiseTo
from arena.games.leduc import LEDUC_DECK, LeducHand
from arena.match.runner import run_match


class PassiveAgent:
    def act(self, observation, legal_actions):
        del observation
        return next(
            action for action in legal_actions if isinstance(action, (Check, Call))
        )


def test_leduc_observation_rounds_and_hidden_cards() -> None:
    hand = LeducHand(("a", "b"), seed=17, hand_id="leduc-1")
    first = hand.observe(0)
    assert first.game == "leduc"
    assert first.board_cards == ()
    assert first.toy_private_card in {"J", "Q", "K"}
    assert hand._private_cards[1] not in str(asdict(first))
    hand.apply_action(0, Check())
    hand.apply_action(1, Check())
    assert hand.observe(0).street == "board"
    assert len(hand.observe(0).board_cards) == 1
    hand.apply_action(0, Check())
    hand.apply_action(1, Check())
    assert hand.finished
    assert sum(hand.result().payouts) == 0


def test_leduc_betting_cap_and_seeded_match() -> None:
    hand = LeducHand(("a", "b"), seed=7, hand_id="leduc-2")
    assert RaiseTo(2) in hand.legal_actions(0)
    hand.apply_action(0, RaiseTo(2))
    assert RaiseTo(4) in hand.legal_actions(1)
    hand.apply_action(1, RaiseTo(4))
    assert not any(isinstance(action, RaiseTo) for action in hand.legal_actions(0))
    hand.apply_action(0, Fold())
    assert hand.result().payouts == (-3, 3)
    agents = {"a": PassiveAgent(), "b": PassiveAgent()}
    first = run_match(agents, game="leduc", hands=30, seed=9)
    second = run_match(agents, game="leduc", hands=30, seed=9)
    assert first == second
    assert sum(first.total_payouts) == 0


def test_leduc_agrees_with_openspiel_reference() -> None:
    pyspiel = pytest.importorskip("pyspiel")
    game = pyspiel.load_game("leduc_poker")
    for seed in range(40):
        hand = LeducHand(("a", "b"), seed=seed, hand_id=f"ref-{seed}")
        reference = game.new_initial_state()
        for card in hand._deck[:2]:
            reference.apply_action(LEDUC_DECK.index(card))
        while not hand.finished:
            if reference.is_chance_node():
                reference.apply_action(LEDUC_DECK.index(hand._deck[2]))
            assert reference.current_player() == hand.current_player
            legal = hand.legal_actions(hand.current_player)
            # Exercise checks, calls, raises, and folds across many deals.
            index = (seed + len(hand._history)) % len(legal)
            action = legal[index]
            mapping = (
                0
                if isinstance(action, Fold)
                else 2
                if isinstance(action, RaiseTo)
                else 1
            )
            assert mapping in reference.legal_actions()
            hand.apply_action(hand.current_player, action)
            reference.apply_action(mapping)
        assert (
            tuple(int(value) for value in reference.returns()) == hand.result().payouts
        )
