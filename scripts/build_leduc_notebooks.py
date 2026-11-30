"""Build the two student-facing Leduc Colab notebooks without extra dependencies."""

# The long lines below are displayed as notebook prose or student code cells.
# ruff: noqa: E501

from __future__ import annotations

import json
from pathlib import Path
from textwrap import dedent

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = ROOT / "notebooks"


def markdown(source: str) -> dict[str, object]:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": dedent(source).strip() + "\n",
    }


def code(source: str) -> dict[str, object]:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": dedent(source).strip() + "\n",
    }


def write(name: str, cells: list[dict[str, object]]) -> None:
    NOTEBOOKS.mkdir(exist_ok=True)
    for index, cell in enumerate(cells):
        cell["id"] = f"cell-{index:02d}"
    notebook = {
        "cells": cells,
        "metadata": {
            "colab": {"name": name, "provenance": []},
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    (NOTEBOOKS / name).write_text(
        json.dumps(notebook, indent=1) + "\n", encoding="utf-8"
    )


SETUP = r"""
from pathlib import Path
import subprocess
import sys

if sys.version_info < (3, 12):
    raise RuntimeError("AI Poker Arena needs Python 3.12 or newer. Change the Colab runtime version.")

try:
    from arena.games.leduc import LEDUC_DECK
except ImportError:
    checkout = next(
        (path for path in (Path.cwd(), Path.cwd() / "AIPokerArena")
         if (path / "src/arena/games/leduc.py").is_file()),
        None,
    )
    if checkout is None:
        checkout = Path.cwd() / "AIPokerArena"
        subprocess.run(
            ["git", "clone", "--depth", "1", "https://github.com/grieggs/AIPokerArena.git", str(checkout)],
            check=True,
        )
    if not (checkout / "src/arena/games/leduc.py").is_file():
        raise RuntimeError("This checkout does not include Leduc yet. Use the latest AI Poker Arena revision.")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-e", str(checkout)], check=True)
    from arena.games.leduc import LEDUC_DECK

print("Arena ready. Leduc deck:", LEDUC_DECK)
"""


def notebook_one() -> list[dict[str, object]]:
    return [
        markdown(
            """
            # Leduc Lab 1: Beliefs, equity, and decisions

            [Open in Google Colab](https://colab.research.google.com/github/grieggs/AIPokerArena/blob/main/notebooks/01_leduc_beliefs_and_decisions.ipynb)

            **Question:** What should an agent do when it knows its own card, but not the opponent's?

            Leduc compresses a central Hold'em problem into six cards. We will enumerate possible hidden cards, update a simple belief from public actions, compare a call with its price, and build an agent using the same `act(observation, legal_actions)` contract as the Texas Hold'em tournament.

            **Learning goals:** card removal; Bayesian likelihoods; showdown equity; pot odds; measuring a policy against a baseline. The likelihood numbers below are *hypotheses to test*, not facts about an opponent.

            This notebook is for exploration. Submissions remain runnable `agent.py` files with `create_agent()` and `metadata.json`.
            """
        ),
        markdown(
            """
            ## 1. Set up the arena

            Run this once. In Colab it clones the public arena repository and installs it; in a local checkout with an installed arena it reuses that installation. A current repository revision is required. The notebook needs only the core arena dependency, PokerKit.
            """
        ),
        code(SETUP),
        code(
            """
            import random
            from arena import Call, Check, Fold, RaiseTo
            from arena.match.runner import run_match

            RANK_VALUE = {"J": 0, "Q": 1, "K": 2}

            def hand_strength(private_card, board_card):
                # A pair with the board beats any unpaired high card.
                return (private_card[0] == board_card[0], RANK_VALUE[private_card[0]])

            def showdown_share(hero_card, opponent_card, board_card):
                hero = hand_strength(hero_card, board_card)
                opponent = hand_strength(opponent_card, board_card)
                return 1.0 if hero > opponent else 0.5 if hero == opponent else 0.0
            """
        ),
        markdown(
            """
            ## 2. Enumerate what you cannot see

            Each rank has two physical cards. Seeing `K1` removes that exact card, not every king. When a board card is visible, remove it too. Before the board, the unknown opponent card and board card must be **different** cards.
            """
        ),
        code(
            """
            def possible_opponent_cards(hero_card, board_card=None):
                seen = {hero_card}
                if board_card is not None:
                    seen.add(board_card)
                return tuple(card for card in LEDUC_DECK if card not in seen)

            def exact_equity(hero_card, board_card=None, opponent_weights=None):
                candidates = possible_opponent_cards(hero_card, board_card)
                weights = opponent_weights or {card: 1 / len(candidates) for card in candidates}
                equity = 0.0
                for opponent_card in candidates:
                    boards = (board_card,) if board_card is not None else tuple(
                        card for card in LEDUC_DECK if card not in {hero_card, opponent_card}
                    )
                    equity += weights[opponent_card] * sum(
                        showdown_share(hero_card, opponent_card, board) for board in boards
                    ) / len(boards)
                return equity

            for hero in ("J1", "Q1", "K1"):
                print(f"{hero}: pre-board equity {exact_equity(hero):.3f}; "
                      f"equity on Q2 board {exact_equity(hero, 'Q2'):.3f}")
            """
        ),
        markdown(
            """
            **Pause and predict:** Why can a `Q` pair be strong even against an unseen `K`? What changes when the board reveals the second copy of your own rank?

            ## 3. Update a belief from public betting

            The toy model below assigns a likelihood to each opponent action conditional on its card rank. Bayes' rule is: `posterior(card) ∝ prior(card) × likelihood(action | card)`. Repeated actions multiply likelihoods. We deliberately ignore street, position, and strategic deception here; those are opportunities to improve the model.
            """
        ),
        code(
            """
            def action_likelihood(action, card):
                rank = card[0]
                if isinstance(action, RaiseTo):
                    return {"J": 0.20, "Q": 0.45, "K": 0.75}[rank]
                if isinstance(action, Call):
                    return {"J": 0.35, "Q": 0.65, "K": 0.85}[rank]
                if isinstance(action, Check):
                    return {"J": 0.80, "Q": 0.55, "K": 0.30}[rank]
                return 1.0

            def opponent_belief(hero_card, board_card=None, opponent_actions=()):
                cards = possible_opponent_cards(hero_card, board_card)
                weights = {card: 1.0 for card in cards}
                for action in opponent_actions:
                    for card in cards:
                        weights[card] *= action_likelihood(action, card)
                total = sum(weights.values())
                return {card: weight / total for card, weight in weights.items()}

            prior = opponent_belief("Q1")
            after_raise = opponent_belief("Q1", opponent_actions=(RaiseTo(2),))
            print("Card  Prior  After a raise")
            for card in prior:
                print(f"{card:>4}  {prior[card]:.3f}      {after_raise[card]:.3f}")
            print("Q1 equity after that raise:", round(exact_equity("Q1", opponent_weights=after_raise), 3))
            """
        ),
        markdown(
            """
            These likelihoods are invented teaching values. A real opponent may bluff, use position, or adapt. The model should be tested against observed behavior, with smoothing so one surprising action never creates false certainty. It also treats correlated actions as independent.

            ## 4. Is a call worth its price?

            The pot already contains the opponent's bet. If calling costs `c` chips and the current pot is `p`, the break-even showdown share is `c / (p + c)`. This is a **showdown-only** comparison: it ignores later betting, folding, and how a raise could change the opponent's behavior.
            """
        ),
        code(
            """
            def call_margin(equity, pot, amount_to_call):
                return equity * (pot + amount_to_call) - amount_to_call

            for equity in (0.20, 0.33, 0.50, 0.75):
                print(f"equity={equity:.2f}, call 2 into pot 4: "
                      f"incremental value={call_margin(equity, 4, 2):+.2f} chips")
            """
        ),
        markdown(
            """
            ## 5. Put the pieces into a legal agent

            The agent receives only the player-visible `Observation` and the legal action tuple. It never sees the engine, the deck order, or the opponent's card. A fixed seed makes its occasional exploratory bet reproducible. The thresholds are deliberately rough; students should change and evaluate them.
            """
        ),
        code(
            """
            class BeliefAgent:
                def __init__(self, seed=0):
                    self.rng = random.Random(seed)

                def act(self, observation, legal_actions):
                    hero = observation.private_cards[0]
                    board = observation.board_cards[0] if observation.board_cards else None
                    opponent_actions = tuple(
                        event.action for event in observation.action_history
                        if event.seat != observation.seat
                    )
                    belief = opponent_belief(hero, board, opponent_actions)
                    equity = exact_equity(hero, board, belief)
                    by_type = {type(action): action for action in legal_actions}

                    if observation.amount_to_call:
                        if call_margin(equity, observation.pot, observation.amount_to_call) < 0:
                            return by_type[Fold]
                        if equity > 0.78 and RaiseTo in by_type:
                            return by_type[RaiseTo]
                        return by_type[Call]

                    if RaiseTo in by_type and (equity > 0.65 or self.rng.random() < 0.05):
                        return by_type[RaiseTo]
                    return by_type[Check]

            def create_agent():
                return BeliefAgent(seed=17)

            class PressureAgent:
                def act(self, observation, legal_actions):
                    del observation
                    return next((action for action in legal_actions if isinstance(action, RaiseTo)),
                                next((action for action in legal_actions if isinstance(action, Call)),
                                     legal_actions[0]))

            result = run_match(
                {"belief": create_agent(), "pressure": PressureAgent()},
                game="leduc", hands=400, seed=2026, action_timeout_seconds=0.25,
            )
            print("Belief agent net chips / 100 hands:",
                  round(100 * result.payout_for("belief") / result.hands, 2))
            print("Faults (timeouts, invalid actions, crashes):",
                  result.timeouts, result.invalid_actions, result.crashes)
            assert sum(result.total_payouts) == 0
            assert not any(result.timeouts + result.invalid_actions + result.crashes)
            """
        ),
        markdown(
            """
            ## Transfer to Texas Hold'em

            - **Card removal becomes blockers.** Your hole cards and the board remove exact cards from possible opponent holdings.
            - **Beliefs become ranges.** Weight two-card combinations, not just one rank. Public actions, position, stack size, and bet size can update those weights.
            - **Equity becomes expensive.** Exact enumeration grows quickly; sampling becomes useful. The next notebook explores Monte Carlo estimates.
            - **Call value becomes a decision tree.** Later streets, fold equity, side pots, and multiple opponents matter. A high equity estimate alone does not prove a raise is good.

            **Try it:** Change the likelihood table and bet thresholds. Run several *new* match seeds and compare average chips per 100, not a single lucky match. Move the helper functions and agent into a submission directory's `agent.py` when you want to enter a tournament; the notebook itself is not a submission.
            """
        ),
    ]


def notebook_two() -> list[dict[str, object]]:
    return [
        markdown(
            """
            # Leduc Lab 2: Monte Carlo estimates and self-play

            [Open in Google Colab](https://colab.research.google.com/github/grieggs/AIPokerArena/blob/main/notebooks/02_leduc_monte_carlo_self_play.ipynb)

            **Question:** How can an agent learn from many complete hands when it cannot know the hidden cards during play?

            First we estimate showdown equity by sampling possible cards. Then we train a small, tabular policy from its own terminal chip results. This is a deliberately simple Monte Carlo control example, **not CFR or an optimal Leduc solution**. It introduces ideas students can adapt to Hold'em: sampling, state abstraction, exploration, self-play, and evaluation against fixed opponents.

            The strategy code uses only public observations, legal actions, and the player's result callback. The referee keeps the authoritative deck and settlement.
            """
        ),
        markdown(
            """
            ## 1. Set up the arena

            Run this cell once. It uses a local installation when available; otherwise Colab clones and installs the public arena repository. A current repository revision and Python 3.12 or newer are required.
            """
        ),
        code(SETUP),
        code(
            """
            import math
            import random
            from collections import defaultdict

            from arena import Call, Check, Fold, RaiseTo
            from arena.match.runner import run_match

            RANK_VALUE = {"J": 0, "Q": 1, "K": 2}

            def showdown_share(hero, opponent, board):
                hero_strength = (hero[0] == board[0], RANK_VALUE[hero[0]])
                opponent_strength = (opponent[0] == board[0], RANK_VALUE[opponent[0]])
                return 1.0 if hero_strength > opponent_strength else 0.5 if hero_strength == opponent_strength else 0.0

            def legal_hidden_cards(hero, board=None):
                known = {hero} | ({board} if board else set())
                return tuple(card for card in LEDUC_DECK if card not in known)
            """
        ),
        markdown(
            """
            ## 2. Sample possible futures

            A rollout samples an opponent card from the remaining deck. Before the board is dealt, it also samples a *different* remaining board card. The mean showdown share estimates equity under a uniform opponent range. The standard error shows sampling noise; it says nothing about model error or future betting.
            """
        ),
        code(
            """
            def sample_equity(hero, board=None, *, samples=1000, seed=0):
                if samples < 2:
                    raise ValueError("Use at least two samples for a standard error")
                rng = random.Random(seed)
                opponents = legal_hidden_cards(hero, board)
                outcomes = []
                for _ in range(samples):
                    opponent = rng.choice(opponents)
                    future_board = board if board is not None else rng.choice(
                        tuple(card for card in opponents if card != opponent)
                    )
                    outcomes.append(showdown_share(hero, opponent, future_board))
                mean = sum(outcomes) / samples
                variance = sum((outcome - mean) ** 2 for outcome in outcomes) / (samples - 1)
                return mean, math.sqrt(variance / samples)

            def exact_equity(hero, board=None):
                opponents = legal_hidden_cards(hero, board)
                outcomes = []
                for opponent in opponents:
                    boards = (board,) if board is not None else tuple(
                        card for card in opponents if card != opponent
                    )
                    outcomes.extend(showdown_share(hero, opponent, future_board)
                                    for future_board in boards)
                return sum(outcomes) / len(outcomes)

            hero, board = "Q1", None
            print("Exact equity:", round(exact_equity(hero, board), 3))
            for count in (20, 200, 2000):
                estimate, error = sample_equity(hero, board, samples=count, seed=17)
                print(f"{count:>4} samples: {estimate:.3f} ± {1.96 * error:.3f} (approx. 95% sampling interval)")
            """
        ),
        markdown(
            """
            **Check your reasoning:** The samples are independent draws *with replacement* from possible deals. The board is never the same physical card as either private card. In Hold'em, a rollout also needs to remove all known hole and board cards, sample opponent two-card combinations, and sample remaining public cards without replacement **within each rollout**.

            ## 3. Learn action values from complete hands

            We compress each observation into `(private rank, street, board rank, facing bet, seat)`. This throws away much of the betting history. For each state and legal action type, we keep the average final chip result observed after choosing it. With probability `epsilon`, we explore a random legal action; otherwise we choose the best observed value. Every update comes from a *sampled* hand, hence Monte Carlo control.

            This is a baseline for experimentation, not a convergence guarantee in a changing self-play game. A single terminal reward is credited to every decision in the hand, which is a simple and noisy credit assignment.
            """
        ),
        code(
            """
            def information_state(observation):
                return (
                    observation.private_cards[0][0],
                    observation.street,
                    observation.board_cards[0][0] if observation.board_cards else "?",
                    observation.amount_to_call > 0,
                    observation.seat,
                )

            class MonteCarloAgent:
                def __init__(self, seed=0, *, epsilon=0.15, learning=True):
                    self.rng = random.Random(seed)
                    self.epsilon = epsilon
                    self.learning = learning
                    self.values = defaultdict(float)
                    self.visits = defaultdict(int)
                    self.trajectory = []
                    self.player_id = None

                def new_hand(self, observation):
                    self.trajectory = []
                    self.player_id = observation.player_id

                def act(self, observation, legal_actions):
                    state = information_state(observation)
                    if self.rng.random() < self.epsilon:
                        action = self.rng.choice(legal_actions)
                    else:
                        best = max(self.values[(state, type(action).__name__)]
                                   for action in legal_actions)
                        choices = [action for action in legal_actions
                                   if self.values[(state, type(action).__name__)] == best]
                        action = self.rng.choice(choices)
                    if self.learning:
                        self.trajectory.append((state, type(action).__name__))
                    return action

                def hand_finished(self, result):
                    if not self.learning:
                        return
                    reward = result.payout_for(self.player_id)
                    for key in self.trajectory:
                        self.visits[key] += 1
                        self.values[key] += (reward - self.values[key]) / self.visits[key]

            class PressureAgent:
                def act(self, observation, legal_actions):
                    del observation
                    return next((action for action in legal_actions if isinstance(action, RaiseTo)),
                                next((action for action in legal_actions if isinstance(action, Call)),
                                     legal_actions[0]))
            """
        ),
        markdown(
            """
            ## 4. Train by self-play

            Two independent learners play repeated hands. The arena rotates seats and draws every hand from a recorded seed. The learners have separate value tables, so neither can inspect the other's policy. We retain their tables across the three training blocks.
            """
        ),
        code(
            """
            learners = {
                "learner_a": MonteCarloAgent(seed=11),
                "learner_b": MonteCarloAgent(seed=29),
            }
            for block in range(3):
                result = run_match(
                    learners, game="leduc", hands=800, seed=100 + block,
                    action_timeout_seconds=0.25,
                )
                print(f"block {block + 1}: learner_a {result.payout_for('learner_a'):+d} chips; "
                      f"visited choices {len(learners['learner_a'].visits)}")
                assert sum(result.total_payouts) == 0
                assert not any(result.timeouts + result.invalid_actions + result.crashes)

            trained = MonteCarloAgent(seed=41, epsilon=0.0, learning=False)
            trained.values.update(learners["learner_a"].values)
            print("Learned state-action values:", len(trained.values))
            """
        ),
        markdown(
            """
            ## 5. Evaluate on fresh hands

            Training payoffs against another learner are not an independent test. We now freeze the value table and compare against a fixed pressure policy on new seeds. The untrained agent uses the same action selection code but starts with all values at zero. A positive result in one small evaluation is not proof of a generally strong strategy.
            """
        ),
        code(
            """
            def evaluate(agent, seed):
                result = run_match(
                    {"candidate": agent, "pressure": PressureAgent()},
                    game="leduc", hands=800, seed=seed, action_timeout_seconds=0.25,
                )
                assert not any(result.timeouts + result.invalid_actions + result.crashes)
                return 100 * result.payout_for("candidate") / result.hands

            untrained = MonteCarloAgent(seed=41, epsilon=0.0, learning=False)
            for seed in (901, 902, 903):
                print(f"seed {seed}: untrained {evaluate(untrained, seed):+6.2f}, "
                      f"self-play trained {evaluate(trained, seed):+6.2f} chips / 100")

            popular = sorted(learners["learner_a"].visits,
                             key=learners["learner_a"].visits.get, reverse=True)[:8]
            print("\\nSome well-visited decisions (state, action, visits, average net chips):")
            for key in popular:
                print(key, learners["learner_a"].visits[key],
                      round(learners["learner_a"].values[key], 2))
            """
        ),
        markdown(
            """
            ## 6. Save the learned policy

            A trained table must be carried into a submission explicitly. The small JSON file below contains only `(information state, action type, learned value)` rows; it contains no private cards from other players or replay data. Place it beside `agent.py`, copy the agent class, `information_state`, and `load_policy` helpers into that file, and use this factory:

            ```python
            def create_agent():
                return load_policy(Path(__file__).with_name("leduc_policy.json"))
            ```

            Training belongs outside tournament execution.
            """
        ),
        code(
            """
            import json
            from pathlib import Path

            policy_path = Path("leduc_policy.json")
            rows = [
                {"state": list(state), "action": action, "value": value}
                for (state, action), value in trained.values.items()
            ]
            policy_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")

            def load_policy(path, *, seed=17):
                agent = MonteCarloAgent(seed=seed, epsilon=0.0, learning=False)
                for row in json.loads(Path(path).read_text(encoding="utf-8")):
                    agent.values[(tuple(row["state"]), row["action"])] = float(row["value"])
                return agent

            reloaded = load_policy(policy_path)
            assert dict(reloaded.values) == dict(trained.values)
            print(f"Saved {len(rows)} state-action values to {policy_path.resolve()}")
            """
        ),
        markdown(
            """
            ## Transfer to Texas Hold'em

            - **Sampling scales better than full enumeration.** Use public cards and your own hole cards to build legal rollouts. A useful range model samples opponent holdings unevenly according to public action history.
            - **State abstraction matters.** Hold'em adds more streets, stacks, bet sizes, positions, and opponents. Group similar situations deliberately and check what information the grouping loses.
            - **Self-play can overfit itself.** Evaluate on fixed baselines and earlier checkpoints, with fresh seeds and rotated seats. Report uncertainty and faults as well as bb/100.
            - **Terminal reward is sparse.** Compare the tabular Monte Carlo update here with TD learning, policy gradients, and CFR. These methods optimize different targets and need different diagnostics.

            **Experiments:** Change `epsilon`; add public bet history to `information_state`; train against a mix of self-play and fixed opponents; run more evaluation seeds. Predict the direction of the effect *before* running it. In a submission, `create_agent()` should load the saved policy table from its own directory. A notebook is a lab, not the submission format.
            """
        ),
    ]


def main() -> None:
    write("01_leduc_beliefs_and_decisions.ipynb", notebook_one())
    write("02_leduc_monte_carlo_self_play.ipynb", notebook_two())


if __name__ == "__main__":
    main()
