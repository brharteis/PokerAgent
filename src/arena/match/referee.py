"""Referee boundary between untrusted agents and authoritative game state."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Protocol

from arena.api.actions import Action, Call, Check, Fold, action_to_dict
from arena.api.observation import Observation
from arena.api.results import HandResult
from arena.games.holdem import HoldemHand
from arena.games.kuhn import KuhnHand
from arena.games.leduc import LeducHand
from arena.match.timeout import ActionTimeoutError, call_with_timeout

LOGGER = logging.getLogger(__name__)


class AgentLike(Protocol):
    def act(
        self,
        observation: Observation,
        legal_actions: tuple[Action, ...],
    ) -> Action: ...


@dataclass(slots=True)
class AgentFaults:
    timeouts: int = 0
    invalid_actions: int = 0
    crashes: int = 0

    def add(self, other: AgentFaults) -> None:
        self.timeouts += other.timeouts
        self.invalid_actions += other.invalid_actions
        self.crashes += other.crashes


@dataclass(frozen=True, slots=True)
class HandRun:
    result: HandResult
    faults: dict[str, AgentFaults]
    replay: dict[str, Any]


class PokerReferee:
    """Run one hand while treating every agent response as untrusted."""

    def __init__(self, game: str, *, action_timeout_seconds: float = 0.1) -> None:
        if game not in {"kuhn", "leduc", "holdem"}:
            raise ValueError(f"Unsupported game: {game}")
        if action_timeout_seconds <= 0:
            raise ValueError("action_timeout_seconds must be positive")
        self.game = game
        self.action_timeout_seconds = action_timeout_seconds

    def play_hand(
        self,
        agents: dict[str, AgentLike],
        players: tuple[str, ...],
        *,
        seed: int,
        hand_id: str,
    ) -> HandRun:
        if set(agents) != set(players) or len(agents) != len(players):
            raise ValueError("agents must contain exactly the seated players")

        hand: KuhnHand | LeducHand | HoldemHand
        if self.game == "kuhn":
            hand = KuhnHand(players, seed=seed, hand_id=hand_id)
        elif self.game == "leduc":
            hand = LeducHand(players, seed=seed, hand_id=hand_id)
        else:
            hand = HoldemHand(players, seed=seed, hand_id=hand_id)
        faults = {player_id: AgentFaults() for player_id in players}
        events: list[dict[str, Any]] = [
            {"type": "hand_started", "pot": hand.observe(0).pot},
            {
                "type": "cards_dealt",
                "count_per_player": len(hand.observe(0).private_cards),
            },
        ]

        self._notify_new_hand(agents, hand, players, faults, events)
        while not hand.finished:
            seat = hand.current_player
            player_id = players[seat]
            observation = hand.observe(seat)
            legal_actions = hand.legal_actions(seat)
            events.append(
                {
                    "type": "action_requested",
                    "seat": seat,
                    "player_id": player_id,
                    "legal_actions": [
                        action_to_dict(action) for action in legal_actions
                    ],
                }
            )
            action, fault_type = self._request_action(
                agents[player_id],
                observation,
                legal_actions,
                faults[player_id],
                hand,
            )
            action_event: dict[str, Any] = {
                "type": "action",
                "seat": seat,
                "player_id": player_id,
                "action": action_to_dict(action),
            }
            if fault_type is not None:
                action_event["substituted_for"] = fault_type
            events.append(action_event)
            old_street = observation.street
            hand.apply_action(seat, action)
            if not hand.finished and hand.observe(seat).street != old_street:
                events.append(
                    {
                        "type": "street_advanced",
                        "street": hand.observe(seat).street,
                        "board": list(hand.observe(seat).board_cards),
                    }
                )

        result = hand.result()
        events.append(
            {
                "type": "hand_finished",
                "payouts": list(result.payouts),
                "winners": list(result.winner_ids),
                "showdown": result.showdown,
            }
        )
        replay: dict[str, Any] = {
            "schema_version": 1,
            "game": self.game,
            "hand_id": hand_id,
            "seed": seed,
            "players": list(players),
            **hand.audit_replay(),
            "events": events,
            "payouts": list(result.payouts),
        }
        return HandRun(result=result, faults=faults, replay=replay)

    def _request_action(
        self,
        agent: AgentLike,
        observation: Observation,
        legal_actions: tuple[Action, ...],
        faults: AgentFaults,
        hand: KuhnHand | LeducHand | HoldemHand,
    ) -> tuple[Action, str | None]:
        try:
            candidate = call_with_timeout(
                lambda: agent.act(observation, legal_actions),
                self.action_timeout_seconds,
            )
        except ActionTimeoutError:
            faults.timeouts += 1
            LOGGER.warning("Agent timed out in hand %s", observation.hand_id)
            return _safe_action(legal_actions), "timeout"
        except BaseException:  # agents are untrusted; keep the match alive
            faults.crashes += 1
            LOGGER.exception("Agent crashed in hand %s", observation.hand_id)
            return _safe_action(legal_actions), "crash"

        try:
            valid = isinstance(candidate, Action) and (
                hand.is_legal_action(candidate)
                if isinstance(hand, HoldemHand)
                else candidate in legal_actions
            )
        except BaseException:
            faults.crashes += 1
            LOGGER.exception(
                "Agent action could not be validated in %s", observation.hand_id
            )
            return _safe_action(legal_actions), "crash"
        if not valid:
            faults.invalid_actions += 1
            LOGGER.warning(
                "Agent returned an invalid %s in hand %s",
                type(candidate).__name__,
                observation.hand_id,
            )
            return _safe_action(legal_actions), "invalid_action"
        return candidate, None

    def _notify_new_hand(
        self,
        agents: dict[str, AgentLike],
        hand: KuhnHand | LeducHand | HoldemHand,
        players: tuple[str, ...],
        faults: dict[str, AgentFaults],
        events: list[dict[str, Any]],
    ) -> None:
        for seat, player_id in enumerate(players):
            callback = getattr(agents[player_id], "new_hand", None)
            if callback is None:
                continue
            try:
                callback(hand.observe(seat))
            except BaseException:
                faults[player_id].crashes += 1
                events.append(
                    {
                        "type": "agent_callback_crash",
                        "callback": "new_hand",
                        "player_id": player_id,
                    }
                )
                LOGGER.exception("Agent new_hand callback crashed")


def _safe_action(legal_actions: tuple[Action, ...]) -> Action:
    """Choose a deterministic, conservative fallback: check, call, then fold."""
    for action_type in (Check, Call, Fold):
        for action in legal_actions:
            if isinstance(action, action_type):
                return action
    return legal_actions[0]


class KuhnReferee(PokerReferee):
    """Compatibility wrapper for the original Kuhn referee API."""

    def __init__(self, *, action_timeout_seconds: float = 0.1) -> None:
        super().__init__("kuhn", action_timeout_seconds=action_timeout_seconds)
