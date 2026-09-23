"""The smallest useful example of the AI Poker Arena agent contract."""

from arena import Call, RaiseTo


class AlwaysRaiseAgent:
    """Raise when allowed and call when facing a bet."""

    def act(self, observation, legal_actions):
        del observation

        for action in legal_actions:
            if isinstance(action, RaiseTo):
                return action

        for action in legal_actions:
            if isinstance(action, Call):
                return action

        return legal_actions[0]


def create_agent():
    return AlwaysRaiseAgent()
