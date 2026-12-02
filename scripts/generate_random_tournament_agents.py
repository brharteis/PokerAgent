"""Generate nine independent, seeded Hold'em test submissions."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DESTINATION = ROOT / "examples" / "holdem_random_tournament"

# Facing-bet probabilities are (fold, call, raise). A missing raise is
# renormalized across the legal choices by the generated agent.
PROFILES = (
    ("quiet_checker", "Quiet Checker", (0.10, 0.85, 0.05), 0.05, 0.05),
    ("cautious_folder", "Cautious Folder", (0.70, 0.25, 0.05), 0.10, 0.10),
    ("careful_caller", "Careful Caller", (0.45, 0.50, 0.05), 0.15, 0.20),
    ("balanced_mixer", "Balanced Mixer", (0.25, 0.50, 0.25), 0.35, 0.50),
    ("loose_caller", "Loose Caller", (0.05, 0.80, 0.15), 0.30, 0.25),
    ("coin_flipper", "Coin Flipper", (0.33, 0.34, 0.33), 0.50, 0.50),
    ("frequent_bluffer", "Frequent Bluffer", (0.10, 0.20, 0.70), 0.70, 0.75),
    ("pot_pressure", "Pot Pressure", (0.05, 0.15, 0.80), 0.85, 0.95),
    ("swingy_raiser", "Swingy Raiser", (0.50, 0.10, 0.40), 0.60, 0.90),
)

AGENT_TEMPLATE = '''\
"""Seeded random Hold'em policy for tournament smoke tests."""

import hashlib
import random

from arena import Call, Check, Fold, RaiseTo

__PROFILE__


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
'''


def main() -> None:
    for index, (slug, name, facing, open_raise, big_raise) in enumerate(PROFILES, 1):
        folder = DESTINATION / f"random_{index:02d}_{slug}"
        folder.mkdir(parents=True, exist_ok=True)
        profile = (
            "PROFILE = {\n"
            f'    "name": {json.dumps(name)},\n'
            f'    "facing": {facing!r},\n'
            f'    "open_raise": {open_raise!r},\n'
            f'    "big_raise": {big_raise!r},\n'
            "}"
        )
        (folder / "agent.py").write_text(
            AGENT_TEMPLATE.replace("__PROFILE__", profile), encoding="utf-8"
        )
        (folder / "metadata.json").write_text(
            json.dumps(
                {
                    "team": f"Random {index:02d} - {name}",
                    "agent_name": name,
                    "version": "1.0",
                    "authors": ["AI Poker Arena"],
                    "game": "holdem",
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        (folder / "requirements.txt").write_text(
            "# No additional packages beyond AI Poker Arena.\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()
