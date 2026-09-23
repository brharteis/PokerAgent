"""A deliberately trivial built-in agent for demos and validation."""

from __future__ import annotations

from arena.api.actions import Action, Call, RaiseTo
from arena.api.observation import Observation


class AlwaysRaiseAgent:
    """Raise whenever possible, otherwise call or return the first legal action."""

    def act(
        self,
        observation: Observation,
        legal_actions: tuple[Action, ...],
    ) -> Action:
        del observation
        for preferred_type in (RaiseTo, Call):
            for action in legal_actions:
                if isinstance(action, preferred_type):
                    return action
        return legal_actions[0]
