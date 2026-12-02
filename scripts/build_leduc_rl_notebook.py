"""Build the small PyTorch policy-gradient Leduc notebook for Colab TPU."""

# Long lines are intentional notebook prose and student code cells.
# ruff: noqa: E501

from __future__ import annotations

import json
from pathlib import Path
from textwrap import dedent

ROOT = Path(__file__).resolve().parents[1]
NAME = "04_leduc_pytorch_tpu_rl.ipynb"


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

try:
    import torch
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "torch"], check=True)
    import torch

print("Arena ready; Leduc deck:", LEDUC_DECK)
print("PyTorch version:", torch.__version__)
"""


def cells() -> list[dict[str, object]]:
    return [
        markdown(
            """
            # Leduc Lab 3: train a poker policy with PyTorch on a Colab TPU

            [Open in Google Colab](https://colab.research.google.com/github/grieggs/AIPokerArena/blob/main/notebooks/04_leduc_pytorch_tpu_rl.ipynb)

            **What you will build:** a small neural policy that chooses legal Leduc actions. It learns from its own completed hands using **REINFORCE**, a Monte Carlo policy-gradient algorithm. The poker referee remains authoritative; the model receives only the same public `Observation` that a submitted agent receives.

            **What you will learn:** the agent–environment loop, observations versus hidden state, policy probabilities and action masks, rewards and episodes, exploration, the policy-gradient loss, variance reduction with a baseline, batch training on a TPU, evaluation on fresh seeds, and saving a model for a submission.

            The entire lab uses roughly 1,500 training hands and a network with fewer than 1,000 parameters. That is deliberately small for a free Colab session. TPU access in free Colab is **not guaranteed**; the notebook runs on CPU if no TPU is available. On a game this small, the TPU may be slower than CPU because data transfer and compilation overhead dominate. The TPU path is here to teach how to batch model updates correctly.
            """
        ),
        markdown(
            """
            ## 1. Choose a runtime and install the arena

            In Colab, choose **Runtime → Change runtime type → Hardware accelerator → TPU** when one is offered. Use the current TPU runtime. Colab's current TPU images include PyTorch and TorchTPU; this notebook checks the device rather than assuming it exists. If TPU allocation is unavailable, leave the runtime on CPU and run every cell the same way. No paid plan or GPU is needed.

            The setup cell clones the public arena repository if it is not already installed. It installs PyTorch only when missing. After arena changes are published, the GitHub Colab link above opens this notebook directly.
            """
        ),
        code(SETUP),
        code(
            """
            # TorchTPU registers PyTorch's "tpu" device on current Colab TPU runtimes.
            # This probe performs a real tensor operation; merely selecting TPU is not proof of use.
            try:
                import torch_tpu
                probe = (torch.ones(1, device="tpu") + 1).cpu().item()
                assert probe == 2.0
                device = torch.device("tpu")
                print("Training device: TPU via TorchTPU")
            except Exception as error:
                device = torch.device("cpu")
                print("Training device: CPU (TPU unavailable:", type(error).__name__, ")")

            torch.manual_seed(7)
            torch.set_num_threads(1)  # The CPU game loop is tiny; avoid thread overhead.
            """
        ),
        markdown(
            """
            ## 2. What makes this reinforcement learning?

            In supervised learning, each example includes a target action supplied by a teacher. Here no teacher labels the best move. An **episode** is one complete Leduc hand. At each decision the agent sees its observation `s`, samples an action `a` from its policy `π(a | s)`, and the referee eventually returns a **reward**: net chips won or lost in that hand. The policy changes to make rewarded choices more likely and costly choices less likely.

            ```text
            public observation → policy probabilities → legal action → referee
                     ↑                                     |
                     └──── terminal net-chip reward ─────┘
            ```

            Leduc has hidden opponent cards and an undealt card. The model never receives them. A hand result can reveal cards at showdown, but this lab's learning update uses **only the player's net-chip reward**. The next training batch uses a newly updated policy, so this is **on-policy** learning. We train against two fixed, simple opponents rather than two simultaneously changing learners to make the first experiment easier to interpret.
            """
        ),
        markdown(
            """
            ## 3. Turn a public observation into numbers

            A neural network needs a fixed-size vector. We use one-hot entries for the private rank, public board rank or “not dealt,” street, and seat, followed by scaled public numbers: pot, call amount, history length, and opponent raise count. Every input is derived from `Observation`; no engine object or replay data is used. This encoding **throws information away** (such as the exact sequence of bets and physical suit), which makes learning small but limits strategy quality.

            The policy has four output positions: `Fold`, `Check`, `Call`, and `RaiseTo`. Leduc offers at most one `RaiseTo` amount in each decision. A **legal-action mask** blocks impossible outputs: for example, `Check` is unavailable when facing a bet. The agent always maps the chosen output back to an actual action object supplied by the referee.
            """
        ),
        code(
            """
            import random
            from collections import Counter

            import torch.nn as nn
            import torch.nn.functional as F

            from arena import Call, Check, Fold, RaiseTo
            from arena.match.runner import run_match

            RANKS = ("J", "Q", "K")
            ACTION_TYPES = (Fold, Check, Call, RaiseTo)

            def encode_observation(observation):
                private_rank = observation.private_cards[0][0]
                board_rank = observation.board_cards[0][0] if observation.board_cards else "?"
                opponent_raises = sum(
                    isinstance(event.action, RaiseTo) and event.seat != observation.seat
                    for event in observation.action_history
                )
                return [
                    *(float(private_rank == rank) for rank in RANKS),
                    *(float(board_rank == rank) for rank in (*RANKS, "?")),
                    float(observation.street == "preflop"),
                    float(observation.street == "board"),
                    float(observation.seat == 0),
                    float(observation.seat == 1),
                    observation.pot / 20.0,
                    observation.amount_to_call / 8.0,
                    len(observation.action_history) / 8.0,
                    opponent_raises / 4.0,
                ]

            def legal_mask(legal_actions):
                return [any(isinstance(action, kind) for action in legal_actions)
                        for kind in ACTION_TYPES]

            def action_from_index(index, legal_actions):
                return next(action for action in legal_actions
                            if isinstance(action, ACTION_TYPES[index]))
            """
        ),
        markdown(
            "The next cell exercises the encoder with a **real public observation** supplied through the agent interface."
        ),
        code(
            """
            class ObservationProbe:
                def __init__(self):
                    self.first = None

                def act(self, observation, legal_actions):
                    if self.first is None:
                        self.first = (observation, legal_actions)
                    return next((action for action in legal_actions
                                 if isinstance(action, (Check, Call))), legal_actions[0])

            probe = ObservationProbe()
            run_match({"probe": probe, "baseline": ObservationProbe()},
                      game="leduc", hands=2, seed=19, action_timeout_seconds=0.25)
            sample_observation, sample_actions = probe.first
            sample_vector = encode_observation(sample_observation)
            sample_mask = legal_mask(sample_actions)
            print("Public observation:", sample_observation.private_cards,
                  sample_observation.board_cards, sample_observation.street,
                  "pot", sample_observation.pot, "to call", sample_observation.amount_to_call)
            print("Feature vector (length", len(sample_vector), "):", sample_vector)
            print("Action mask:", dict(zip((kind.__name__ for kind in ACTION_TYPES), sample_mask)))
            assert len(sample_vector) == 15 and any(sample_mask)
            assert not (sample_mask[1] and sample_mask[2])  # Check and call are exclusive.
            """
        ),
        markdown(
            """
            ## 4. Define a deliberately small policy network

            The network maps 15 input numbers to four **logits** (unbounded scores), using one hidden layer of 32 units. Softmax turns masked logits into action probabilities that sum to one over the legal actions. The network is small enough that this is an algorithm lesson, not a compute benchmark.

            **Exploration** matters: during training we sample from these probabilities, so even a weakly preferred action can be tried. During evaluation we choose the highest-probability legal action to remove sampling noise from the policy itself. Different hands still have different cards and opponents.
            """
        ),
        code(
            """
            class PolicyNet(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.layers = nn.Sequential(nn.Linear(15, 32), nn.Tanh(), nn.Linear(32, 4))

                def forward(self, features):
                    return self.layers(features)

            model = PolicyNet().to(device)
            parameter_count = sum(parameter.numel() for parameter in model.parameters())
            print("Trainable parameters:", parameter_count)
            assert parameter_count < 1000
            """
        ),
        markdown(
            """
            ## 5. Collect complete hands with the student-facing API

            Running one Python poker decision at a time on a TPU would spend most of its time moving tiny tensors and waiting for compilation. Instead, the **rollout agent** keeps a CPU copy of the current network for individual decisions. After a batch of complete hands, we transfer the recorded observations, legal masks, actions, and rewards together to the TPU for one vectorized gradient update. That update is the part that uses the TPU.

            A hand can contain more than one decision. We attach its final net-chip reward to each of that hand's decisions. This is Monte Carlo credit assignment: simple and unbiased for the full trajectory under the sampled policy, but noisy for any individual action. We never update the policy midway through a collection batch.
            """
        ),
        code(
            """
            class PolicyAgent:
                def __init__(self, cpu_policy, *, seed=0, explore=True, collect=False):
                    self.policy = cpu_policy.eval()
                    self.rng = random.Random(seed)
                    self.explore = explore
                    self.collect = collect
                    self.trajectory = []
                    self.samples = []
                    self.player_id = None
                    self.action_counts = Counter()

                def new_hand(self, observation):
                    self.player_id = observation.player_id
                    self.trajectory = []

                def act(self, observation, legal_actions):
                    features = encode_observation(observation)
                    mask = legal_mask(legal_actions)
                    with torch.no_grad():
                        logits = self.policy(torch.tensor([features], dtype=torch.float32))[0]
                        logits = logits.masked_fill(~torch.tensor(mask), -1e9)
                        if self.explore:
                            weights = torch.softmax(logits, dim=0).tolist()
                            index = self.rng.choices(range(4), weights=weights, k=1)[0]
                        else:
                            index = int(torch.argmax(logits).item())
                    self.action_counts[ACTION_TYPES[index].__name__] += 1
                    if self.collect:
                        self.trajectory.append((features, mask, index))
                    return action_from_index(index, legal_actions)

                def hand_finished(self, result):
                    if self.collect:
                        reward = result.payout_for(self.player_id)
                        self.samples.extend((features, mask, index, reward)
                                            for features, mask, index in self.trajectory)

            class PressureAgent:
                def act(self, observation, legal_actions):
                    del observation
                    return next((action for action in legal_actions if isinstance(action, RaiseTo)),
                                next((action for action in legal_actions if isinstance(action, (Check, Call))),
                                     legal_actions[0]))

            class PassiveAgent:
                def act(self, observation, legal_actions):
                    del observation
                    return next(action for action in legal_actions
                                if isinstance(action, (Check, Call)))

            def cpu_copy(source_model):
                copy = PolicyNet()
                copy.load_state_dict({name: value.detach().cpu().clone()
                                      for name, value in source_model.state_dict().items()})
                return copy.eval()
            """
        ),
        markdown(
            """
            ## 6. Understand the policy-gradient update

            REINFORCE increases `log π(a | s)` for actions followed by a better-than-usual reward, and decreases it for worse-than-usual rewards. For each collected decision, define `advantage = reward − batch_mean_reward`. The mean is a **baseline**: it reduces variance without telling the agent what action to choose. We divide by the batch reward standard deviation to keep the gradient scale manageable.

            The loss we **minimize** is:

            ```text
            loss = − mean[ advantage × log π(chosen action | observation) ]
                   − 0.01 × mean[policy entropy]
            ```

            The entropy term discourages the policy from becoming certain too early. A legal mask is applied before `log_softmax`, so illegal actions receive essentially zero probability. The recorded action index and advantage are treated as data; gradients flow only through the *current network's* log probabilities. This is a policy-gradient update, not a supervised label or a Q-learning target.

            **Limits of this lesson:** hands in one batch are correlated with the same opponent, the batch mean is only a rough baseline, and the network can overfit the two simple opponents. A positive result on a few seeds is not proof of strong play.
            """
        ),
        code(
            """
            from statistics import mean, pstdev

            def update_from_samples(train_model, optimizer, samples, training_device):
                features = torch.tensor([row[0] for row in samples], dtype=torch.float32,
                                        device=training_device)
                masks = torch.tensor([row[1] for row in samples], dtype=torch.bool,
                                     device=training_device)
                chosen = torch.tensor([row[2] for row in samples], dtype=torch.long,
                                      device=training_device)
                rewards = [row[3] for row in samples]
                center, spread = mean(rewards), max(pstdev(rewards), 1e-6)
                advantages = torch.tensor([(reward - center) / spread for reward in rewards],
                                          dtype=torch.float32, device=training_device)

                train_model.train()
                logits = train_model(features).masked_fill(~masks, -1e9)
                log_probabilities = F.log_softmax(logits, dim=1)
                selected_log_prob = log_probabilities.gather(1, chosen[:, None]).squeeze(1)
                probabilities = torch.softmax(logits, dim=1)
                entropy = -(probabilities * log_probabilities).sum(dim=1).mean()
                loss = -(advantages * selected_log_prob).mean() - 0.01 * entropy
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()  # This computation happens on TPU when device.type == "tpu".
                return float(loss.detach().cpu()), float(entropy.detach().cpu()), center
            """
        ),
        markdown(
            """
            ## 7. Train a bounded number of batches

            Default work: **12 batches × 128 hands = 1,536 training hands** and 12 gradient updates. Every hand uses a recorded seed, and the arena alternates seats. We alternate a pressure baseline with a passive baseline to reduce dependence on one opponent. The code prints the number of decisions and the mean reward in each batch. Mean reward will bounce around: policy-gradient training is noisy.

            Change `UPDATES` or `HANDS_PER_BATCH` only after the small run completes. If you are on a CPU fallback, these same values are intentionally manageable. The first TPU update may take longer because the backend compiles kernels.
            """
        ),
        code(
            """
            UPDATES = 12
            HANDS_PER_BATCH = 128
            optimizer = torch.optim.Adam(model.parameters(), lr=0.02)
            starting_weights = {name: value.detach().cpu().clone()
                                for name, value in model.state_dict().items()}
            training_log = []

            for update in range(UPDATES):
                rollout_agent = PolicyAgent(cpu_copy(model), seed=100 + update,
                                            explore=True, collect=True)
                opponent = PressureAgent() if update % 2 == 0 else PassiveAgent()
                opponent_name = "pressure" if update % 2 == 0 else "passive"
                match = run_match(
                    {"learner": rollout_agent, opponent_name: opponent},
                    game="leduc", hands=HANDS_PER_BATCH, seed=500 + update,
                    action_timeout_seconds=0.25,
                )
                assert not any(match.timeouts + match.invalid_actions + match.crashes)
                assert sum(match.total_payouts) == 0
                loss, entropy, average_reward = update_from_samples(
                    model, optimizer, rollout_agent.samples, device
                )
                training_log.append((update + 1, opponent_name, len(rollout_agent.samples),
                                     average_reward, loss, entropy))
                print(f"update {update + 1:2d}/{UPDATES} vs {opponent_name:8s}: "
                      f"{len(rollout_agent.samples):3d} decisions, "
                      f"mean reward {average_reward:+.2f}, loss {loss:+.3f}")

            changed = any(not torch.equal(starting_weights[name], value.detach().cpu())
                          for name, value in model.state_dict().items())
            assert changed, "The policy parameters did not update"
            print("Training finished; model weights changed:", changed)
            """
        ),
        markdown(
            """
            ## 8. Evaluate on fresh hands

            Training reward is **not** an independent score. We freeze the trained network and compare it with the untrained network on new seeds against each fixed baseline. Evaluation uses greedy actions and records net chips per 100 hands plus timeouts, invalid actions, and crashes. The sample is deliberately small; the point is to practice an honest evaluation loop. For a class result, use many more hands and rotate opponent composition.
            """
        ),
        code(
            """
            def evaluate(policy, opponent_factory, seed):
                agent = PolicyAgent(cpu_copy(policy), seed=seed, explore=False, collect=False)
                match = run_match(
                    {"candidate": agent, "opponent": opponent_factory()},
                    game="leduc", hands=300, seed=seed, action_timeout_seconds=0.25,
                )
                faults = tuple(sum(values) for values in
                               (match.timeouts, match.invalid_actions, match.crashes))
                return 100 * match.payout_for("candidate") / match.hands, faults, agent.action_counts

            initial_model = PolicyNet()
            initial_model.load_state_dict(starting_weights)
            for name, opponent_factory in (("pressure", PressureAgent), ("passive", PassiveAgent)):
                for seed in (901, 902):
                    before, before_faults, _ = evaluate(initial_model, opponent_factory, seed)
                    after, after_faults, actions = evaluate(model, opponent_factory, seed)
                    print(f"{name:8s}, seed {seed}: untrained {before:+6.1f}; "
                          f"trained {after:+6.1f} chips/100; actions {dict(actions)}")
                    assert before_faults == after_faults == (0, 0, 0)
            """
        ),
        markdown(
            """
            ## 9. Save and reload the learned model

            A notebook is a training lab, not a tournament submission. Save the **CPU state dictionary** so the agent can run on an ordinary CPU during evaluation; the submission must not require a TPU. The checkpoint records the feature and action order, because changing either order without retraining would silently change policy behavior. Put this file beside `agent.py`, copy the encoder, model, and `PolicyAgent` code into that file, and implement a zero-argument factory like this:

            ```python
            def create_agent():
                return load_trained_agent(Path(__file__).with_name("leduc_policy.pt"))
            ```

            Also copy `legal_mask`, `action_from_index`, and `load_trained_agent` into `agent.py`; import `Path` there. Add `torch` to the submission's `requirements.txt`.

            Loading your own checkpoint with `weights_only=True` avoids loading arbitrary Python objects. The agent may use its own model file; it must not inspect other teams' files or instructor replays.
            """
        ),
        code(
            """
            checkpoint_path = Path("leduc_policy.pt")
            torch.save(
                {
                    "model_state": {name: value.detach().cpu()
                                    for name, value in model.state_dict().items()},
                    "feature_version": 1,
                    "action_order": [kind.__name__ for kind in ACTION_TYPES],
                },
                checkpoint_path,
            )

            def load_trained_agent(path, *, seed=17):
                checkpoint = torch.load(path, map_location="cpu", weights_only=True)
                if checkpoint["feature_version"] != 1:
                    raise ValueError("Feature encoding changed; retrain the model")
                if checkpoint["action_order"] != [kind.__name__ for kind in ACTION_TYPES]:
                    raise ValueError("Action order changed; retrain the model")
                cpu_model = PolicyNet()
                cpu_model.load_state_dict(checkpoint["model_state"])
                return PolicyAgent(cpu_model, seed=seed, explore=False, collect=False)

            reloaded = load_trained_agent(checkpoint_path)
            replay_check = run_match(
                {"learned": reloaded, "baseline": PassiveAgent()},
                game="leduc", hands=10, seed=77, action_timeout_seconds=0.25,
            )
            assert not any(replay_check.timeouts + replay_check.invalid_actions + replay_check.crashes)
            print("Saved and reloaded", checkpoint_path.resolve(),
                  "(", checkpoint_path.stat().st_size, "bytes )")
            """
        ),
        markdown(
            """
            ## 10. Understand what to improve next

            **The learning loop is real, but the strategy is intentionally limited.** The state encoder ignores suit identity, exact betting sequence, and opponent-specific behavior. The network learns only against two simple baselines. REINFORCE has high variance because one final reward must guide several actions. Try a value-function baseline, more opponents, repeated evaluation seeds, or a larger training set; make one change at a time and compare fresh-seed results. For imperfect-information games, compare this method with counterfactual regret minimization (CFR) rather than assuming one algorithm is universally best.

            **Transfer to Texas Hold'em:** keep the public observation boundary and legal-action mask. Expand the encoder for two hole cards, up to five board cards, stack and position, bet sizes, and a variable number of opponents. The class tournament uses 2-, 6-, and 9-player tables; an encoder or policy trained only for heads-up play must be checked separately at each size. The action space must handle arbitrary legal raise amounts. Training data and model size grow dramatically, so this tiny Leduc policy cannot simply be relabeled as a Hold'em agent.

            **Submit an agent, not this notebook:** move the inference code into `agent.py`, load `leduc_policy.pt` with a path relative to that file, and keep `create_agent()` as the documented factory. In the submission template, set `game` to `leduc`, add `torch` to `requirements.txt`, and run `python validate_submission.py templates/leduc` (or `arena test your_submission --game leduc`). The tournament scorer measures chips per 100 hands and faults; show both when reporting results.

            **Runtime sources:** [PyTorch TorchTPU setup](https://docs.pytorch.org/get-started/additional-platforms/), [Colab TPU resource limits](https://research.google.com/colaboratory/faq.html), and [Colab TPU package announcement](https://github.com/googlecolab/colabtools/issues/6147). TPU hardware and software availability can change, which is why the notebook tests the device and falls back to CPU.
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
            "accelerator": "TPU",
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
