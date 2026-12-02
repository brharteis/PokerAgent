"""Seeded no-limit Hold'em backed by PokerKit."""

from __future__ import annotations

import random
from collections.abc import Sequence

from pokerkit import (
    Automation,
    ChipsPushing,
    HoleCardsShowingOrMucking,
    Mode,
    NoLimitTexasHoldem,
)

from arena.api.actions import Action, Call, Check, Fold, RaiseTo
from arena.api.observation import Observation, ObservedAction, PublicPlayerState
from arena.api.results import HandResult
from arena.games.base import HandFinishedError, IllegalActionError, OutOfTurnError

_AUTOMATIONS = (
    Automation.ANTE_POSTING,
    Automation.BET_COLLECTION,
    Automation.BLIND_OR_STRADDLE_POSTING,
    Automation.HOLE_CARDS_SHOWING_OR_MUCKING,
    Automation.HAND_KILLING,
    Automation.CHIPS_PUSHING,
    Automation.CHIPS_PULLING,
)
_STREETS = ("preflop", "flop", "turn", "river")
_DECK = tuple(f"{rank}{suit}" for rank in "23456789TJQKA" for suit in "cdhs")


class HoldemHand:
    """A two-to-nine-player hand with arbitrary legal integer raise sizes."""

    game = "holdem"

    def __init__(
        self,
        players: Sequence[str],
        *,
        seed: int,
        hand_id: str,
        starting_stack: int = 200,
        starting_stacks: Sequence[int] | None = None,
        small_blind: int = 1,
        big_blind: int = 2,
    ) -> None:
        if not 2 <= len(players) <= 9 or len(set(players)) != len(players):
            raise ValueError("Hold'em requires two to nine distinct players")
        stacks = (
            tuple(starting_stacks)
            if starting_stacks is not None
            else (starting_stack,) * len(players)
        )
        if len(stacks) != len(players) or any(
            not isinstance(stack, int) or stack <= big_blind for stack in stacks
        ):
            raise ValueError("Each player needs a stack larger than the big blind")
        if not 0 < small_blind < big_blind:
            raise ValueError("Require 0 < small blind < big blind")
        self.players = tuple(players)
        self.seed = seed
        self.hand_id = hand_id
        self.starting_stacks = stacks
        self.small_blind = small_blind
        self.big_blind = big_blind
        self.button_seat = len(players) - 1
        self._state = NoLimitTexasHoldem.create_state(
            _AUTOMATIONS,
            True,
            0,
            (small_blind, big_blind),
            big_blind,
            stacks,
            len(players),
            mode=Mode.CASH_GAME,
        )
        deck = list(_DECK)
        random.Random(seed).shuffle(deck)
        self._deck = deck
        self._deck_index = 0
        self._hole: list[list[str]] = [[] for _ in players]
        self._board: list[str] = []
        self._burns: list[str] = []
        self._folded = [False] * len(players)
        self._history: list[ObservedAction] = []
        self._advance_dealing()

    @property
    def finished(self) -> bool:
        return not self._state.status

    @property
    def current_player(self) -> int:
        if self.finished:
            raise HandFinishedError("The hand is already finished")
        actor = self._state.actor_index
        if actor is None:
            raise RuntimeError("PokerKit has no actor after dealing")
        return actor

    def legal_actions(self, seat: int) -> tuple[Action, ...]:
        if seat != self.current_player:
            raise OutOfTurnError(f"Seat {seat} is not the current player")
        to_call = max(self._state.bets) - self._state.bets[seat]
        actions: list[Action] = [Fold(), Call()] if to_call else [Check()]
        minimum, maximum = self._raise_bounds()
        pot_raise = self._state.pot_completion_betting_or_raising_to_amount
        if minimum is not None and maximum is not None:
            half_pot = (
                self._state.bets[seat]
                + to_call
                + (self._state.total_pot_amount + to_call + 1) // 2
            )
            candidates = {minimum, half_pot, pot_raise, maximum}
            for amount in sorted(value for value in candidates if value is not None):
                if self._state.can_complete_bet_or_raise_to(amount):
                    actions.append(RaiseTo(amount))
        return tuple(actions)

    def is_legal_action(self, action: Action) -> bool:
        """Accept supplied choices and any valid no-limit RaiseTo amount."""
        if isinstance(action, RaiseTo):
            minimum, maximum = self._raise_bounds()
            return (
                type(action.amount) is int
                and minimum is not None
                and maximum is not None
                and minimum <= action.amount <= maximum
                and self._state.can_complete_bet_or_raise_to(action.amount)
            )
        return action in self.legal_actions(self.current_player)

    def observe(self, seat: int) -> Observation:
        if not 0 <= seat < len(self.players):
            raise ValueError(f"Invalid seat: {seat}")
        current_bet = max(self._state.bets)
        street_index = self._state.street_index
        assert street_index is not None
        minimum, maximum = (
            self._raise_bounds() if self._state.actor_index == seat else (None, None)
        )
        return Observation(
            game=self.game,
            hand_id=self.hand_id,
            player_id=self.players[seat],
            seat=seat,
            private_cards=tuple(self._hole[seat]),
            board_cards=tuple(self._board),
            pot=self._state.total_pot_amount,
            current_bet=current_bet,
            amount_to_call=current_bet - self._state.bets[seat],
            dealer_seat=self.button_seat,
            small_blind=self.small_blind,
            big_blind=self.big_blind,
            players=tuple(
                PublicPlayerState(
                    seat=i,
                    player_id=self.players[i],
                    stack=self._state.stacks[i],
                    committed=self.starting_stacks[i] - self._state.stacks[i],
                    folded=self._folded[i],
                    all_in=self._state.stacks[i] == 0 and not self._folded[i],
                )
                for i in range(len(self.players))
            ),
            action_history=tuple(self._history),
            street=_STREETS[street_index],
            min_raise_to=minimum,
            max_raise_to=maximum,
        )

    def apply_action(self, seat: int, action: Action) -> None:
        if self.finished:
            raise HandFinishedError("The hand is already finished")
        if seat != self.current_player:
            raise OutOfTurnError(f"Seat {seat} is not the current player")
        if not self.is_legal_action(action):
            raise IllegalActionError(f"Illegal Hold'em action: {action!r}")
        if isinstance(action, Fold):
            self._state.fold()
            self._folded[seat] = True
        elif isinstance(action, RaiseTo):
            self._state.complete_bet_or_raise_to(action.amount)
        else:
            self._state.check_or_call()
        self._history.append(ObservedAction(seat, self.players[seat], action))
        self._advance_dealing()

    def result(self) -> HandResult:
        if not self.finished:
            raise HandFinishedError("Cannot settle an unfinished hand")
        payouts = tuple(int(value) for value in self._state.payoffs)
        if sum(payouts) != 0 or sum(self._state.stacks) != sum(self.starting_stacks):
            raise RuntimeError("PokerKit stack accounting failed")
        awarded = [0] * len(self.players)
        revealed: list[str | None] = [None] * len(self.players)
        for operation in self._state.operations:
            if isinstance(operation, ChipsPushing):
                for seat, amount in enumerate(operation.amounts):
                    awarded[seat] += amount
            elif (
                isinstance(operation, HoleCardsShowingOrMucking)
                and operation.hole_cards
            ):
                revealed[operation.player_index] = "".join(
                    map(str, operation.hole_cards)
                )
        return HandResult(
            game=self.game,
            hand_id=self.hand_id,
            seed=self.seed,
            players=self.players,
            payouts=payouts,
            winner_ids=tuple(
                player
                for player, amount in zip(self.players, awarded, strict=True)
                if amount > 0
            ),
            showdown=sum(not folded for folded in self._folded) > 1,
            revealed_cards=tuple(revealed),
            action_history=tuple(self._history),
        )

    def audit_replay(self) -> dict[str, object]:
        if not self.finished:
            raise HandFinishedError("Audit data is available only after the hand")
        return {
            "private_cards": [list(cards) for cards in self._hole],
            "board": list(self._board),
            "burn_cards": list(self._burns),
            "undealt_cards": self._deck[self._deck_index :],
            "starting_stacks": list(self.starting_stacks),
            "button_seat": self.button_seat,
            "small_blind": self.small_blind,
            "big_blind": self.big_blind,
        }

    def _draw(self) -> str:
        card = self._deck[self._deck_index]
        self._deck_index += 1
        return card

    def _raise_bounds(self) -> tuple[int | None, int | None]:
        minimum = self._state.min_completion_betting_or_raising_to_amount
        maximum = self._state.max_completion_betting_or_raising_to_amount
        if maximum is None or not self._state.can_complete_bet_or_raise_to(maximum):
            return None, None
        if minimum is None or not self._state.can_complete_bet_or_raise_to(minimum):
            minimum = maximum  # A short all-in can be the only legal raise.
        return minimum, maximum

    def _advance_dealing(self) -> None:
        while self._state.status and self._state.actor_index is None:
            if self._state.can_select_runout_count():
                self._state.select_runout_count(1)
            elif self._state.can_deal_hole():
                seat = self._state.hole_dealee_index
                assert seat is not None
                card = self._draw()
                self._state.deal_hole(card)
                self._hole[seat].append(card)
            elif self._state.can_burn_card():
                card = self._draw()
                self._state.burn_card(card)
                self._burns.append(card)
            elif self._state.can_deal_board():
                count = self._state.board_dealing_count
                if count is None:
                    raise RuntimeError("PokerKit did not provide board card count")
                cards = [self._draw() for _ in range(count)]
                self._state.deal_board("".join(cards))
                self._board.extend(cards)
            else:
                raise RuntimeError("PokerKit stalled without an actor or deal")
