# AI Poker Arena

AI Poker Arena is a teaching environment where students submit poker agents
through one stable, poker-shaped API. It supports deterministic **Kuhn**,
**Leduc**, and **no-limit Texas Hold'em** matches.

## What is included

- Immutable student-facing observations and action value objects
- Authoritative Kuhn and Leduc state machines and a PokerKit Hold'em adapter
- No hidden-state references in student observations
- A referee that validates every action and survives invalid actions, crashes, and
  action timeouts
- Deterministic hand seeds, seat rotation, zero-sum settlement, and JSONL replay
- A `create_agent()` submission loader and validator
- One deliberately trivial `AlwaysRaiseAgent` demonstration
- Heads-up play, round-robin and table tournaments, submission test, and replay CLI commands
- A dependency-free localhost browser GUI for human-vs-agent Kuhn play
- Tests for game rules, accounting, side pots, ties, determinism, seat balance,
  and hidden information

This first version deliberately runs student code in-process for easy debugging.
That is suitable for development, **not for adversarial tournament security**. A
subprocess/Docker runner is the next trust-boundary milestone.

## Kuhn poker rules

Kuhn poker has a three-card deck: `J`, `Q`, and `K`. Two players each ante one chip
and receive one private card. One card remains undealt. There is one betting round
with a fixed one-chip bet:

1. Player 0 checks or bets.
2. After a check, player 1 checks or bets.
3. A player facing a bet folds or calls.
4. At showdown, the higher card wins.

A check/check showdown is worth one net chip; a called bet is worth two. A player
winning after a fold earns one net chip.

## Leduc and Hold'em rules

Leduc uses six cards: two copies each of `J`, `Q`, and `K`. Each player antes one
chip and receives one private card. After the first betting round, one public
card is dealt. Betting is fixed limit: raises are two chips before the board and
four chips after it, with at most two raises per round. A pair with the board
beats a high card. Its rules follow [OpenSpiel's two-player Leduc game](https://github.com/google-deepmind/open_spiel/blob/master/open_spiel/games/leduc_poker/leduc_poker.h).

Hold'em uses [PokerKit](https://pokerkit.readthedocs.io/en/stable/reference.html)
for betting, hand evaluation, all-ins, side pots, and split
pots. It seats two to nine agents, starts each hand with 200 chips per player,
posts 1/2 blinds with no ante, and rotates seats every hand. The current public
action tuple offers fold, check/call, and legal concrete raise suggestions:
minimum, half pot, pot, and all-in, deduplicated. Half pot is rounded up from
half of the pot after calling. `Observation.min_raise_to` and `max_raise_to`
also let an agent construct any legal integer `RaiseTo(amount)` within the range;
PokerKit validates it. All agents keep the same `act(observation, legal_actions)`
method.

## Setup

Python 3.12 or newer is required. With `uv`:

```bash
uv sync --extra dev
uv run pytest
```

Or with a conventional virtual environment:

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[dev]'
pytest
```

## Write an agent

A submission is a directory containing `agent.py`, dependency information, and
metadata:

```text
my_submission/
├── agent.py
├── requirements.txt
└── metadata.json
```

The included example has no extra dependencies. Students can copy it as a clean
starting point:

```bash
cp -R examples/always_raise submissions/my_team
```

`agent.py` exports a factory. Subclassing is optional:

```python
from arena import Call, RaiseTo


class AlwaysRaiseAgent:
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
```

The essential contract is:

```python
agent.act(observation, legal_actions) -> Action
```

Return one of the supplied legal action values. `Observation` is immutable and
contains the acting player's private card plus public state—never the opponent's
card, undealt card, deck, RNG, or game object.

See [`examples/always_raise/agent.py`](examples/always_raise/agent.py) for the
complete example. It intentionally does not inspect cards or demonstrate poker
strategy; it only shows the submission factory, observation/action signature, and
how to select a legal action.

## Teaching notebooks

Four runnable [Google Colab notebooks](notebooks/) introduce poker agent design:

- [Beliefs, equity, and decisions](notebooks/01_leduc_beliefs_and_decisions.ipynb)
  covers card removal, Bayesian action likelihoods, pot odds, and a legal agent.
- [Monte Carlo estimates and self-play](notebooks/02_leduc_monte_carlo_self_play.ipynb)
  covers sampled equity, tabular Monte Carlo control, self-play, and evaluation
  on fresh seeds.
- [Build a Texas Hold'em agent](notebooks/03_build_a_holdem_agent.ipynb)
  walks through public observations, decision states, raise sizes, position,
  stacks, pot odds, a legal agent, and rotating-table evaluation.
- [Train a Leduc policy with PyTorch](notebooks/04_leduc_pytorch_tpu_rl.ipynb)
  explains policy-gradient reinforcement learning, legal-action masks, batch
  training on a Colab TPU, CPU fallback, evaluation, and model export. The default
  run uses 1,536 training hands and a 644-parameter network.

Open a notebook in Colab using its first-cell link, then run its cells in order.
Each notebook installs the current arena from the public repository when needed.
Publish local arena changes before using those GitHub links in Colab.
For local Jupyter use, install the arena first. Notebooks are teaching labs;
submissions remain `agent.py` directories. Regenerate the notebook JSON with
`python scripts/build_leduc_notebooks.py` and
`python scripts/build_holdem_notebook.py`. Regenerate the reinforcement learning
lab with `python scripts/build_leduc_rl_notebook.py`.

## Commands

Validate a submission over repeated hands:

```bash
uv run arena test ./examples/always_raise
```

Play the example against the same trivial built-in agent and save an instructor
replay:

```bash
uv run arena play ./examples/always_raise always-raise \
  --game kuhn --hands 1000 --seed 42 \
  --replay data/replays/example.jsonl
```

Inspect it:

```bash
uv run arena replay data/replays/example.jsonl
```

Play against a submission in the browser (the server binds only to localhost):

```bash
uv run arena play-human ./examples/always_raise --game kuhn --seed 42
```

Run every immediate child submission directory against every other one:

```bash
uv run arena tournament ./submissions --game kuhn --hands 10000 --seed 42
```

`--hands` on the tournament command means hands per pair. Every heads-up match
alternates seats. Results report net chips per 100 hands plus timeout, invalid
action, and crash counts.

Use the same `act(observation, legal_actions)` interface for the other games:

```bash
uv run arena play ./submissions/team_a ./submissions/team_b \
  --game leduc --hands 1000 --seed 42
uv run arena tournament ./submissions --game holdem \
  --table-sizes 2 6 9 --hands 1000 --rounds 6 --seed 42
uv run arena test ./submissions/team_a --game leduc
uv run arena test ./submissions/team_a --game holdem
```

Leduc tournaments play every pair. Hold'em tournaments use exact 2, 6, and
9-seat tables when enough teams enter; `--table-sizes` selects a subset.
`--hands` is a target per team per table size, rounded up as needed for equal
exposure and complete seat rotation. Hold'em scores are reported in big blinds
per 100 hands, with one big blind equal to two chips. See the
[Texas Hold'em tournament rules](docs/tournament_rules.md) for scheduling,
scoring, fault handling, and audit details.

For a ready-made nine-team test field, use the
[seeded random Hold'em submissions](examples/holdem_random_tournament/README.md).

### Detailed tournament dashboard from submission folders

Put at least two complete submission folders in one directory. Each folder needs
`agent.py` with `create_agent()` and a `metadata.json`. The scoreboard uses `team` from metadata; the dashboard and
reports also show `agent_name`, `version`, and `authors`. The full metadata object
is retained in `report.json`. Direct `.py` files remain supported; their file
stems are used as team and agent names.

```text
submissions/
├── team_a/
│   ├── agent.py
│   └── metadata.json
└── team_b/
    ├── agent.py
    └── metadata.json
```

Run the standalone runner:

```bash
uv run python scripts/run_tournament.py ./submissions \
  --hands 10000 --seed 42 --output ./data/tournaments/class-run
uv run python scripts/run_tournament.py ./submissions \
  --game leduc --hands 10000 --seed 42
uv run python scripts/run_tournament.py ./submissions \
  --game holdem --table-sizes 2 6 9 --hands 1000 --rounds 6 --seed 42
```

The output directory must be new or empty. Open `dashboard.html` in a browser for
the scoreboard, bankroll trend, agent profiles, seat results, head-to-head results,
and match log. The same directory contains `report.md`, `report.json`,
`scoreboard.csv`, and complete instructor JSONL replays. A default timestamped
directory under `data/tournaments/` is used when `--output` is omitted.

Agent files run in-process, so use trusted student files in this development
workflow. Replays contain hidden cards and should stay instructor-only. Kuhn
and Leduc use net chips per 100 hands; Hold'em uses bb/100. The reported
standard error is descriptive and may be optimistic because hands within a
matchup can be related. The browser-based human-vs-agent GUI currently supports
Kuhn only.

Submission and replay JSON errors report the exact file path, line, and column
where available. Submission loading also checks other `.json` files inside each
submission directory, including model files. The runner checks every submission
before starting matches, so
malformed or missing `metadata.json` files stop the run before results are written.

## Reproducibility and replay visibility

A master match seed deterministically generates a seed for every hand. Replays
record seats, full dealt cards, undealt and burn cards where applicable, legal
actions, accepted actions,
fallbacks, and payouts. Consequently replay files are **instructor/debug
artifacts** and should not be exposed to agents during a live match. Agent-facing
`HandResult` reveals cards only at showdown.

Given the same arena version, match seed, and deterministic policies, the same
actions and outcomes are produced. Student agents that use randomness should keep
their own seeded random-number generator.

## Project map

```text
src/arena/api/          stable student-facing types
src/arena/games/        authoritative game state
src/arena/match/        referee, runner, timeouts, replay
src/arena/tournament/   round-robin scheduling and standings
src/arena/gui/          sanitized controller, view models, and local web UI
src/arena/submissions.py
examples/               student-readable examples
notebooks/              Colab teaching labs for Leduc and Hold'em
tests/                  rules, security, and invariant tests
```

The recommended next milestone is subprocess isolation using newline-delimited
JSON.
