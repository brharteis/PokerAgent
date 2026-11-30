"""Heads-up limit Leduc with the OpenSpiel two-round betting rules."""

from __future__ import annotations

import random
from collections.abc import Sequence

from arena.api.actions import Action, Call, Check, Fold, RaiseTo
from arena.api.observation import Observation, ObservedAction, PublicPlayerState
from arena.api.results import HandResult
from arena.games.base import HandFinishedError, IllegalActionError, OutOfTurnError

LEDUC_DECK = ("J1", "J2", "Q1", "Q2", "K1", "K2")
_RANK = {"J": 0, "Q": 1, "K": 2}
STARTING_STACK = 100


class LeducHand:
    """Two-player Leduc: ante 1, raises of 2/4, two raises per round."""

    game = "leduc"

    def __init__(self, players: Sequence[str], *, seed: int, hand_id: str) -> None:
        if len(players) != 2 or players[0] == players[1]:
            raise ValueError("Leduc requires two distinct players")
        self.players = (players[0], players[1])
        self.seed = seed
        self.hand_id = hand_id
        deck = list(LEDUC_DECK)
        random.Random(seed).shuffle(deck)
        self._deck = tuple(deck)
        self._private_cards = (deck[0], deck[1])
        self._board_card: str | None = None
        self._total_committed = [1, 1]
        self._street_committed = [0, 0]
        self._folded = [False, False]
        self._history: list[ObservedAction] = []
        self._street = 0
        self._raises = 0
        self._pending = {0, 1}
        self._actor = 0
        self._finished = False

    @property
    def finished(self) -> bool:
        return self._finished

    @property
    def current_player(self) -> int:
        if self.finished:
            raise HandFinishedError("The hand is already finished")
        return self._actor

    def legal_actions(self, seat: int) -> tuple[Action, ...]:
        if seat != self.current_player:
            raise OutOfTurnError(f"Seat {seat} is not the current player")
        to_call = max(self._street_committed) - self._street_committed[seat]
        actions: list[Action] = [Fold(), Call()] if to_call else [Check()]
        if self._raises < 2:
            actions.append(RaiseTo(max(self._street_committed) + (2, 4)[self._street]))
        return tuple(actions)

    def observe(self, seat: int) -> Observation:
        if seat not in (0, 1):
            raise ValueError(f"Invalid seat: {seat}")
        current_bet = max(self._street_committed)
        card = self._private_cards[seat]
        return Observation(
            game=self.game,
            hand_id=self.hand_id,
            player_id=self.players[seat],
            seat=seat,
            private_cards=(card,),
            board_cards=(self._board_card,) if self._board_card else (),
            pot=sum(self._total_committed),
            current_bet=current_bet,
            amount_to_call=current_bet - self._street_committed[seat],
            dealer_seat=0,
            small_blind=0,
            big_blind=0,
            players=tuple(
                PublicPlayerState(
                    seat=i,
                    player_id=self.players[i],
                    stack=STARTING_STACK - self._total_committed[i],
                    committed=self._total_committed[i],
                    folded=self._folded[i],
                    all_in=False,
                )
                for i in range(2)
            ),
            action_history=tuple(self._history),
            street=("preflop", "board")[self._street],
            toy_private_card=card[0],
        )

    def apply_action(self, seat: int, action: Action) -> None:
        if self.finished:
            raise HandFinishedError("The hand is already finished")
        if seat != self.current_player:
            raise OutOfTurnError(f"Seat {seat} is not the current player")
        if action not in self.legal_actions(seat):
            raise IllegalActionError(f"Illegal Leduc action: {action!r}")
        if isinstance(action, Fold):
            self._folded[seat] = True
            self._finished = True
        elif isinstance(action, RaiseTo):
            added = action.amount - self._street_committed[seat]
            self._street_committed[seat] += added
            self._total_committed[seat] += added
            self._raises += 1
            self._pending = {1 - seat}
        elif isinstance(action, Call):
            added = max(self._street_committed) - self._street_committed[seat]
            self._street_committed[seat] += added
            self._total_committed[seat] += added
            self._pending.discard(seat)
        else:
            self._pending.discard(seat)
        self._history.append(ObservedAction(seat, self.players[seat], action))
        if self._finished:
            return
        if not self._pending:
            if self._street == 1:
                self._finished = True
            else:
                self._street = 1
                self._board_card = self._deck[2]
                self._street_committed = [0, 0]
                self._raises = 0
                self._pending = {0, 1}
                self._actor = 0
        else:
            self._actor = 1 - seat

    def result(self) -> HandResult:
        if not self.finished:
            raise HandFinishedError("Cannot settle an unfinished hand")
        showdown = not any(self._folded)
        if showdown:
            assert self._board_card is not None
            scores = [
                (int(card[0] == self._board_card[0]), _RANK[card[0]])
                for card in self._private_cards
            ]
            best = max(scores)
            winners = [seat for seat, score in enumerate(scores) if score == best]
        else:
            winners = [0 if self._folded[1] else 1]
        payouts = [-amount for amount in self._total_committed]
        pot = sum(self._total_committed)
        share, remainder = divmod(pot, len(winners))
        for offset, seat in enumerate(winners):
            payouts[seat] += share + (offset < remainder)
        return HandResult(
            game=self.game,
            hand_id=self.hand_id,
            seed=self.seed,
            players=self.players,
            payouts=tuple(payouts),
            winner_ids=tuple(self.players[seat] for seat in winners),
            showdown=showdown,
            revealed_cards=self._private_cards if showdown else (None, None),
            action_history=tuple(self._history),
        )

    def audit_replay(self) -> dict[str, object]:
        if not self.finished:
            raise HandFinishedError("Audit data is available only after the hand")
        return {
            "private_cards": list(self._private_cards),
            "board": [self._board_card] if self._board_card else [],
            "undealt_cards": list(
                self._deck[3:] if self._board_card else self._deck[2:]
            ),
            "starting_stacks": [STARTING_STACK, STARTING_STACK],
            "button_seat": 0,
        }
