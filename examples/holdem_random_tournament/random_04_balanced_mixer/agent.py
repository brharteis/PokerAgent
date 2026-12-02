"""Seeded random Hold'em policy for tournament smoke tests."""

import hashlib
import random

from arena import Call, Check, Fold, RaiseTo

PROFILE = {
    "name": "Balanced Mixer",
    "facing": (0.25, 0.5, 0.25),
    "open_raise": 0.35,
    "big_raise": 0.5,
}


class RandomHoldemAgent:
    def __init__(self):
        self.rng = random.Random(0)

    def new_match(self, context):
        # Stable across Python processes; built-in hash() is process-randomized.
        identity = f"{context.seed}:{context.player_id}:{PROFILE['name']}"
        digest = hashlib.sha256(identity.encode("utf-8")).digest()
        self.rng = random.Random(int.from_bytes(digest[:8], "big"))

    def act(self, observation, legal_actions):
        del observation
        if not legal_actions:
            raise ValueError("The referee supplied no legal actions")

        check = next((a for a in legal_actions if isinstance(a, Check)), None)
        call = next((a for a in legal_actions if isinstance(a, Call)), None)
        fold = next((a for a in legal_actions if isinstance(a, Fold)), None)
        raises = [a for a in legal_actions if isinstance(a, RaiseTo)]
        raise_action = None
        if raises:
            raise_action = (
                max(raises, key=lambda a: a.amount)
                if self.rng.random() < PROFILE["big_raise"]
                else min(raises, key=lambda a: a.amount)
            )

        if check is not None:
            choices = [(check, 1.0 - PROFILE["open_raise"])]
            if raise_action is not None:
                choices.append((raise_action, PROFILE["open_raise"]))
        else:
            fold_weight, call_weight, raise_weight = PROFILE["facing"]
            choices = []
            if fold is not None:
                choices.append((fold, fold_weight))
            if call is not None:
                choices.append((call, call_weight))
            if raise_action is not None:
                choices.append((raise_action, raise_weight))

        if not choices:
            return legal_actions[0]
        actions, weights = zip(*choices, strict=True)
        return self.rng.choices(actions, weights=weights, k=1)[0]


def create_agent():
    return RandomHoldemAgent()
