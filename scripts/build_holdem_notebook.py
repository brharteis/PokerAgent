"""Build the student-facing Texas Hold'em walkthrough notebook."""

# Long lines are notebook prose and student code cells.
# ruff: noqa: E501

from __future__ import annotations

import json
from pathlib import Path
from textwrap import dedent

ROOT = Path(__file__).resolve().parents[1]
NAME = "03_build_a_holdem_agent.ipynb"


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


SETUP = r"""
from pathlib import Path
import subprocess
import sys

if sys.version_info < (3, 12):
    raise RuntimeError("AI Poker Arena needs Python 3.12 or newer. Change the Colab runtime version.")

try:
    from arena.games.holdem import HoldemHand
except ImportError:
    checkout = next(
        (path for path in (Path.cwd(), Path.cwd() / "AIPokerArena")
         if (path / "src/arena/games/holdem.py").is_file()),
        None,
    )
    if checkout is None:
        checkout = Path.cwd() / "AIPokerArena"
        subprocess.run(
            ["git", "clone", "--depth", "1", "https://github.com/grieggs/AIPokerArena.git", str(checkout)],
            check=True,
        )
    if not (checkout / "src/arena/games/holdem.py").is_file():
        raise RuntimeError("This checkout does not include Hold'em yet. Use the latest AI Poker Arena revision.")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-e", str(checkout)], check=True)
    from arena.games.holdem import HoldemHand

print("Arena ready. Hold'em referee available:", HoldemHand.game)
del HoldemHand  # Agent code below uses only public observations and actions.
"""


def cells() -> list[dict[str, object]]:
    return [
        markdown(
            """
            # Build a Texas Hold'em agent, one decision at a time

            [Open in Google Colab](https://colab.research.google.com/github/grieggs/AIPokerArena/blob/main/notebooks/03_build_a_holdem_agent.ipynb)

            **Goal:** turn public poker information into a legal, testable `act(observation, legal_actions)` policy. We will inspect real observations, map the possible decision states, write a deliberately simple agent, and evaluate it at rotating 2-, 6-, and 9-player tables.

            You do **not** need PokerKit or referee internals to write an agent. The referee deals cards, enforces betting, and settles side pots. Your agent sees its own cards, the public board and betting state, and a tuple of legal actions. It cannot see opponent hole cards, the deck, future board cards, or the RNG.

            This lab is a starting point, not a winning strategy or a hand evaluator. A submission is still an `agent.py` directory with `create_agent()` and valid `metadata.json`, not a notebook.
            """
        ),
        markdown(
            """
            ## 1. Set up the arena

            Run this cell first. Colab clones and installs the current public arena when needed. A local installation is reused. The repository revision must include the Hold'em engine, and Python 3.12 or newer is required.
            """
        ),
        code(SETUP),
        markdown(
            """
            ## 2. Know what a decision looks like

            The same `Observation` type is used on every street. Its `street` and `board_cards` fields tell you where the hand is:

            | Street | Public board cards | Questions for the agent |
            |:--|--:|:--|
            | `preflop` | 0 | Which starting hands and positions are worth entering? What are the blinds and stack sizes? |
            | `flop` | 3 | Did your hand connect? What draws and opponent ranges remain plausible? |
            | `turn` | 4 | How did the new card change value, draws, and the price of continuing? |
            | `river` | 5 | With no future card, what hands might call or fold to your bet? |

            A hand can end early when everyone else folds. An all-in runout can pass through later streets **without asking an all-in player to act**. Showdown and settlement arrive through `hand_finished(result)`, not a fifth street in `act()`.

            At any decision, first ask whether `amount_to_call` is zero. If so, `Check` is available and `RaiseTo` may be available. If it is positive, `Fold` and `Call` are available and a raise may also be available. A raise may be unavailable because of stack or betting rules. An opening bet uses `RaiseTo`, not a separate `Bet` action.
            """
        ),
        code(
            """
            from collections import Counter

            from arena import Call, Check, Fold, RaiseTo
            from arena.match.runner import run_match

            def safe_default(legal_actions):
                for action_type in (Check, Call, Fold):
                    for action in legal_actions:
                        if isinstance(action, action_type):
                            return action
                raise ValueError("No usable legal action")

            class ObservationRecorder:
                def __init__(self):
                    self.decisions = []

                def act(self, observation, legal_actions):
                    self.decisions.append((observation, legal_actions))
                    return safe_default(legal_actions)

            class OneBetPerStreet:
                def new_hand(self, observation):
                    self.last_bet_street = None

                def act(self, observation, legal_actions):
                    if (observation.street != "preflop"
                            and observation.street != self.last_bet_street
                            and observation.amount_to_call == 0):
                        raise_choice = next((action for action in legal_actions
                                             if isinstance(action, RaiseTo)), None)
                        if raise_choice is not None:
                            self.last_bet_street = observation.street
                            return raise_choice
                    return safe_default(legal_actions)

            record_a, record_b = ObservationRecorder(), ObservationRecorder()
            sample_match = run_match(
                {"reader_a": record_a, "street_bettor": OneBetPerStreet(), "reader_b": record_b},
                game="holdem", hands=12, seed=37, action_timeout_seconds=0.5,
            )
            decisions = record_a.decisions + record_b.decisions
            assert sum(sample_match.total_payouts) == 0
            assert not any(sample_match.timeouts + sample_match.invalid_actions + sample_match.crashes)
            print("Recorded public decisions:", len(decisions))
            """
        ),
        markdown(
            """
            The recorder above is an **agent**, so its snapshots contain only information passed through the normal student API. We never inspect the referee's engine state or instructor replay. The table below counts the combinations that appeared in this small sample; it is not a list of every possible no-limit state.
            """
        ),
        code(
            """
            def decision_state(observation, legal_actions):
                return (
                    observation.street,
                    "facing bet" if observation.amount_to_call else "free check",
                    "raise offered" if any(isinstance(a, RaiseTo) for a in legal_actions)
                    else "no raise",
                )

            for state, count in sorted(Counter(decision_state(o, a) for o, a in decisions).items()):
                print(f"{state}: {count} decisions")

            class Jammer:
                def act(self, observation, legal_actions):
                    del observation
                    raises = [a for a in legal_actions if isinstance(a, RaiseTo)]
                    return raises[-1] if raises else safe_default(legal_actions)

            jam_reader = ObservationRecorder()
            jam_result = run_match(
                {"jammer": Jammer(), "reader": jam_reader},
                game="holdem", hands=4, seed=39, action_timeout_seconds=0.5,
            )
            no_raise_observation, no_raise_actions = next(
                (o, actions) for o, actions in jam_reader.decisions
                if o.amount_to_call > 0 and not any(isinstance(a, RaiseTo) for a in actions)
            )
            print("Facing an all-in:", no_raise_observation.street,
                  [type(a).__name__ for a in no_raise_actions])
            print("Public all-in flags:",
                  [(p.player_id, p.all_in) for p in no_raise_observation.players])
            assert not any(jam_result.timeouts + jam_result.invalid_actions + jam_result.crashes)

            for street in ("preflop", "flop", "turn", "river"):
                observation, legal_actions = next(
                    (o, actions) for o, actions in decisions if o.street == street
                )
                print(f"{street:8} seat={observation.seat} hole={observation.private_cards} "
                      f"board={observation.board_cards} pot={observation.pot} "
                      f"to_call={observation.amount_to_call} "
                      f"legal={[type(a).__name__ for a in legal_actions]}")

            river_view = next(o for o, _ in decisions if o.street == "river")
            print("Public seats:", [(p.seat, p.stack, p.folded, p.all_in)
                                    for p in river_view.players])
            print("Recent public actions:",
                  [(a.seat, type(a.action).__name__) for a in river_view.action_history[-5:]])

            assert {o.street for o, _ in decisions} == {"preflop", "flop", "turn", "river"}
            expected_board_count = {"preflop": 0, "flop": 3, "turn": 4, "river": 5}
            assert all(len(o.board_cards) == expected_board_count[o.street] for o, _ in decisions)
            assert any(o.amount_to_call for o, _ in decisions)
            """
        ),
        markdown(
            """
            **Notice:** `private_cards` has only *your* two hole cards, such as `("As", "Kh")`. `board_cards` is public. `players` contains each seat's public stack, chips committed **across the hand**, folded flag, and all-in flag. `action_history` records public actions and seats. It does not reveal hidden holdings. `dealer_seat` tells you where the button is; use it along with active seats and action history when reasoning about position. Do not assume the button always acts last after folds or all-ins.

            ## 3. Understand legal raise sizes

            `RaiseTo(amount)` means the **total bet on the current street**, not the extra chips you add now. The observation gives `min_raise_to` and `max_raise_to` when a raise is legal. The action tuple offers some convenient sizes: minimum, half pot, pot, and all-in when legal. Your agent can also choose an integer amount within the legal range. The referee validates every action, so check the range rather than guessing.

            `players[seat].committed` is cumulative for the whole hand. To estimate your contribution on the **current street**, use `current_bet - amount_to_call` while you are acting.
            """
        ),
        code(
            """
            example, offered = next(
                (o, actions) for o, actions in decisions
                if o.min_raise_to is not None and o.max_raise_to is not None
                and o.min_raise_to < o.max_raise_to
            )
            hero_street_bet = example.current_bet - example.amount_to_call
            custom_total = (example.min_raise_to + example.max_raise_to) // 2
            print("Street:", example.street)
            print("Current bet:", example.current_bet)
            print("Your current-street contribution:", hero_street_bet)
            print("Allowed raise-to range:", example.min_raise_to, "through", example.max_raise_to)
            print("Offered raise-to sizes:", [a.amount for a in offered if isinstance(a, RaiseTo)])
            print("Illustrative custom raise-to:", custom_total)
            print("New chips for that raise:", custom_total - hero_street_bet)
            assert example.min_raise_to <= custom_total <= example.max_raise_to
            """
        ),
        markdown(
            """
            ## 4. Ask the right questions before choosing

            | Public information | Why it matters | Common mistake |
            |:--|:--|:--|
            | Hole cards and board | Made hands, draws, and cards opponents cannot hold | Treating a board pair as a private advantage |
            | `street` | Number of future cards and chances to bet | Using preflop rules unchanged on the river |
            | `amount_to_call` and `pot` | Price of continuing | Calling because equity sounds high without comparing price |
            | Stack, blinds, and table size | Risk, effective stack, and side pots | Treating 10 chips the same with 20-chip and 200-chip stacks |
            | Button, seats, and history | Position and opponent behavior | Assuming all opponents use the same range |
            | Raise range | Legal bet sizing and all-ins | Returning a size outside the allowed range |

            **Simple pot-odds illustration:** If the pot already holds 30 chips and a full call costs 10, a showdown share above `10 / (30 + 10) = 25%` breaks even *if there is no later betting and all chips in the pot are eligible to you*. Future streets, multiple opponents, and side pots change the calculation. When your stack cannot cover the full call, `Call()` may put you all-in; the simple threshold below should not be used for that case.
            """
        ),
        code(
            """
            def simple_heads_up_call_threshold(observation):
                if observation.amount_to_call == 0:
                    return None
                hero = observation.players[observation.seat]
                active = [player for player in observation.players if not player.folded]
                if len(active) != 2 or hero.stack < observation.amount_to_call:
                    return None  # Multiway or partial all-in needs a richer model.
                cost = observation.amount_to_call
                return cost / (observation.pot + cost)

            print("Illustration: 10 / (30 + 10) =", 10 / (30 + 10))
            heads_up_reader = ObservationRecorder()
            run_match(
                {"reader": heads_up_reader, "bettor": OneBetPerStreet()},
                game="holdem", hands=4, seed=43, action_timeout_seconds=0.5,
            )
            print("Thresholds from heads-up decisions (None means no call needed):")
            for observation, _ in heads_up_reader.decisions[:8]:
                print(observation.street, observation.amount_to_call,
                      simple_heads_up_call_threshold(observation))

            def public_stack_context(observation):
                hero = observation.players[observation.seat]
                opponents = [p for p in observation.players
                             if p.seat != observation.seat and not p.folded]
                return {
                    "hero_stack_bb": hero.stack / observation.big_blind,
                    "active_opponents": len(opponents),
                    "effective_stacks_bb": tuple(
                        min(hero.stack, p.stack) / observation.big_blind for p in opponents
                    ),
                }

            print("One public stack snapshot:", public_stack_context(decisions[0][0]))
            """
        ),
        markdown(
            """
            ## 5. Build a small feature extractor

            A first policy needs a compact description of the situation. The function below uses only visible cards and public state. It notices pocket pairs, a hole-card rank matching the board, an ace in hand, how many opponents remain, and how many opponent raises have appeared. `observation.players` can contain 2, 6, or 9 seats in the class tournament, so derive opponent counts from the observation instead of assuming a fixed table. It is **not** a complete hand evaluator: it misses flushes, straights, kickers, board-only hands, and ties. Those omissions are deliberate starting points for improvement.
            """
        ),
        code(
            """
            def public_features(observation):
                hole_ranks = tuple(card[0] for card in observation.private_cards)
                board_ranks = tuple(card[0] for card in observation.board_cards)
                return {
                    "pocket_pair": hole_ranks[0] == hole_ranks[1],
                    "hole_matches_board": any(rank in board_ranks for rank in hole_ranks),
                    "has_ace": "A" in hole_ranks,
                    "active_opponents": sum(
                        not player.folded and player.seat != observation.seat
                        for player in observation.players
                    ),
                    "opponent_raises": sum(
                        isinstance(event.action, RaiseTo) and event.seat != observation.seat
                        for event in observation.action_history
                    ),
                }

            for street in ("preflop", "flop", "turn", "river"):
                observation = next(o for o, _ in decisions if o.street == street)
                print(street, observation.private_cards, observation.board_cards,
                      public_features(observation))
            """
        ),
        markdown(
            """
            ## 6. Write the agent

            This policy bets or raises with a pocket pair or a hole card matching the board, calls with an ace or when the price is very small relative to the current pot, and otherwise checks or folds. These are *heuristics*, not an equity estimate. In particular, a board pair can make the shared board strong for everyone, and calling cheaply can still lose in a multiway pot.

            The code selects an **offered** `RaiseTo`, so it does not need custom sizing yet. It handles every legal action shape and does not assume every street has a raise available. Students can replace each rule after measuring its effect.
            """
        ),
        code(
            """
            class NotebookHoldemAgent:
                def act(self, observation, legal_actions):
                    if not legal_actions:
                        raise ValueError("The referee supplied no legal actions")
                    features = public_features(observation)
                    strong_signal = features["pocket_pair"] or features["hole_matches_board"]
                    raise_choices = [a for a in legal_actions if isinstance(a, RaiseTo)]

                    if strong_signal and raise_choices:
                        return min(raise_choices, key=lambda action: action.amount)

                    if observation.amount_to_call == 0:
                        return next(a for a in legal_actions if isinstance(a, Check))

                    cheap_call = observation.amount_to_call <= max(1, observation.pot // 10)
                    if features["has_ace"] or cheap_call:
                        return next(a for a in legal_actions if isinstance(a, Call))
                    return next(a for a in legal_actions if isinstance(a, Fold))

            def create_agent():
                return NotebookHoldemAgent()

            for observation, legal_actions in decisions[:10]:
                chosen = create_agent().act(observation, legal_actions)
                assert chosen in legal_actions
            print("First 10 sampled decisions returned offered legal actions.")
            """
        ),
        markdown(
            """
            ## 7. Evaluate at a rotating table

            A few hands tell you whether the code runs, not whether it is strong. The arena rotates seats and uses deterministic hand seeds. The class tournament uses exact **2-, 6-, and 9-player tables** when enough teams enter, and reports an overall score plus bb/100 for each size. This notebook checks that one agent works at all three sizes. It uses 1/2 blinds, so one big blind is two chips. Compare several fresh seeds and opponents, and inspect timeouts, invalid actions, and crashes. A large apparent win rate over a tiny sample can be variance.
            """
        ),
        code(
            """
            for table_size in (2, 6, 9):
                chips, hands = 0, 0
                for seed in (101, 102, 103):
                    agents = {"student": create_agent(), "bettor": OneBetPerStreet()}
                    agents.update({f"passive_{seat}": ObservationRecorder()
                                   for seat in range(table_size - 2)})
                    result = run_match(
                        agents, game="holdem", hands=18, seed=seed,
                        action_timeout_seconds=0.5,
                    )
                    chips += result.payout_for("student")
                    hands += result.hands
                    faults = tuple(sum(values) for values in
                                   (result.timeouts, result.invalid_actions, result.crashes))
                    assert sum(result.total_payouts) == 0
                    assert faults == (0, 0, 0)
                print(f"{table_size} players: {100 * chips / (hands * 2):+.1f} bb/100 "
                      f"over {hands} hands; no faults")
            """
        ),
        markdown(
            """
            ## 8. Turn the lab into a submission

            1. Copy `public_features`, `NotebookHoldemAgent`, and `create_agent` into the course-provided Texas Hold'em starter directory (`templates/holdem/`), keeping imports from `arena`. Rename the class if you like.
            2. Set `team`, `agent_name`, `game: "holdem"`, `version`, and `authors` in `metadata.json`. Keep every JSON file valid. Add runtime dependencies to `requirements.txt` if needed.
            3. Run `python validate_submission.py templates/holdem` if your instructor shared the template repository, or `arena test your_submission --game holdem` with the arena installed. Resolve every reported fault.
            4. Run larger seeded matches and tournaments against several opponents, rotating seats. Check 2-, 6-, and 9-player bb/100 separately as well as the overall score and faults. The `--hands` tournament option is a target *per team per table size* and may be rounded up to balance exposure. Keep instructor replay files separate from agent code; they contain hidden cards after the hand.

            For the class format, put at least nine submissions under `submissions/` and run `uv run python scripts/run_tournament.py submissions/ --game holdem --table-sizes 2 6 9 --hands 1000 --rounds 6 --seed 42`. See the [tournament rules](https://github.com/grieggs/AIPokerArena/blob/main/docs/tournament_rules.md) for scheduling, scoring, and fault handling.

            **Next experiments:** distinguish board-only pairs from private pairs; model opponents from action history; account for position and effective stacks; use a real hand evaluator; estimate equity against plausible ranges; compare bet sizes; benchmark under the action deadline. Change one idea at a time and measure it on fresh seeds.

            The earlier Leduc labs on [opponent beliefs](https://colab.research.google.com/github/grieggs/AIPokerArena/blob/main/notebooks/01_leduc_beliefs_and_decisions.ipynb) and [Monte Carlo self-play](https://colab.research.google.com/github/grieggs/AIPokerArena/blob/main/notebooks/02_leduc_monte_carlo_self_play.ipynb) offer two ways to extend this policy. Replace Leduc's six-card assumptions with Hold'em card combinations and table-aware reasoning.
            """
        ),
    ]


def main() -> None:
    notebook_cells = cells()
    for index, cell in enumerate(notebook_cells):
        cell["id"] = f"cell-{index:02d}"
    notebook = {
        "cells": notebook_cells,
        "metadata": {
            "colab": {"name": NAME, "provenance": []},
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
    output = ROOT / "notebooks" / NAME
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(notebook, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
