# Nine random Hold'em test agents

This directory contains nine independent submissions for exercising the full
Texas Hold'em tournament. Each `agent.py` uses the same public agent API as a
student submission. Its `metadata.json` provides a distinct team name, and it
has no extra package requirements. You can copy any one directory by itself.

The agents deliberately use different probabilities. When facing a bet,
`PROFILE["facing"]` gives fold, call, and raise weights. With a free check,
`PROFILE["open_raise"]` is the chance to raise. After choosing a raise,
`PROFILE["big_raise"]` is the chance to choose the largest offered raise;
otherwise the smallest offered raise is used. If a raise is illegal, the
remaining action weights are renormalized. These are test policies, not strong
poker strategies.

| Agent | Fold / call / raise facing a bet | Raise after a free check | Large raise when raising |
| :--- | :--- | ---: | ---: |
| Quiet Checker | 10% / 85% / 5% | 5% | 5% |
| Cautious Folder | 70% / 25% / 5% | 10% | 10% |
| Careful Caller | 45% / 50% / 5% | 15% | 20% |
| Balanced Mixer | 25% / 50% / 25% | 35% | 50% |
| Loose Caller | 5% / 80% / 15% | 30% | 25% |
| Coin Flipper | 33% / 34% / 33% | 50% | 50% |
| Frequent Bluffer | 10% / 20% / 70% | 70% | 75% |
| Pot Pressure | 5% / 15% / 80% | 85% | 95% |
| Swingy Raiser | 50% / 10% / 40% | 60% | 90% |

Each agent seeds its own random generator from the recorded match seed and team
identity. With the same arena revision, dependencies, seed, and settings, the
test tournament is reproducible.

From the repository root:

```bash
uv run python scripts/run_tournament.py examples/holdem_random_tournament \
  --game holdem --table-sizes 2 6 9 --hands 12 --rounds 1 --seed 42
```

The runner prints the new timestamped dashboard path under `data/tournaments/`.
Open it for the scoreboard and per-table-size results. Use `--output` to choose
your own new or empty directory.
Raise `--hands` and `--rounds` for a more stable comparison. The short command
above checks the pipeline but produces noisy performance estimates.

The submission files are generated from
`scripts/generate_random_tournament_agents.py`; edit the profiles there and
regenerate when you want a different mix of probabilities.
