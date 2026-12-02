# AI Poker Arena: Texas Hold'em tournament rules

These rules describe the full no-limit Texas Hold'em cash-game tournament run by
`scripts/run_tournament.py` and `arena tournament`. The master seed, command-line
settings, submission code, and generated reports identify a particular run.

## Entry and validation

- Put each team's submission in its own immediate child directory of the
  submissions directory. Each directory needs `agent.py` with `create_agent()`
  and a valid `metadata.json` containing a unique, nonempty `team` name.
- `agent_name`, `version`, `authors`, and other metadata are retained in the
  report. The `team` field supplies the scoreboard name. Direct `.py` files are
  also accepted; their stems supply team names.
- The runner validates submissions and their JSON files before play. It stops
  with the path of a missing or invalid JSON file. Duplicate team names fail
  validation. Every agent uses `act(observation, legal_actions)`.
- At least two valid teams are required. A nine-seat table requires at least
  nine teams.

## Table formats and schedule

- The supported table sizes are **2, 6, and 9**. By default the runner uses
  every size that fits the number of entries. An instructor can select a subset
  with `--table-sizes`, for example `--table-sizes 2 9`. Requesting a size
  larger than the field fails before play.
- `--rounds` (default 6) is the number of independently shuffled seating
  cycles **for each table size**. The master seed controls each shuffle and
  each match seed. Tables can share players within a cycle; matches run in
  sequence.
- Within a cycle of *N* teams and table size *S*, a circular sweep creates
  `N / gcd(N, S)` exact-size tables. Each team appears in `S / gcd(N, S)`
  tables. This handles fields that do not divide evenly into tables without
  giving one team more hands than another.
- `--hands` (default 1000) is the **target number of hands per team at each
  selected table size**, across all cycles. The runner rounds it up when
  needed so every team receives exactly the same number of hands at each
  size, and every match lasts at least *S* hands. The report records both the
  requested target and the actual `hands_per_size`.
- Inside every match, seats rotate cyclically every hand. A match plays at
  least one complete seat rotation, so each participant occupies every seat
  at least once. Fresh shuffles change the table composition in later cycles.

For example, nine teams with `--hands 5 --rounds 1` play 12 hands per team at
each of 2, 6, and 9 seats, for 36 hands per team. The 12-hand figure is the
smallest total that satisfies all three table schedules and seat rotations.

## Hand rules

- PokerKit is the authoritative no-limit Texas Hold'em referee. Each hand
  begins with **200 chips per player**, small blind **1**, big blind **2**,
  and **no ante**. Stacks reset before the next hand; winnings do not carry
  forward as a live bankroll. There is no rake or rebuy within a hand.
- The dealer/button is the last seat in the hand's seat order. Cyclic seat
  rotation moves the button through the participants. Standard preflop,
  flop, turn, river, showdown, blinds, all-ins, side pots, ties, and split
  pots are resolved by the referee.
- Agents receive only their own private cards and public information. The
  referee supplies legal fold, check/call, and suggested raise actions. An
  agent may instead return any integer `RaiseTo(amount)` within the
  observation's legal minimum and maximum; the referee checks legality.
- Each hand uses a recorded seed. The referee logs seats, actions, cards,
  board, and payouts in an instructor replay. Student observations never
  expose the deck, opponent hole cards, burn cards, or future board cards.

## Deadlines and faults

- The default action deadline is **500 ms**; `--timeout-ms` can change it.
- A timeout, crash, or illegal action is counted against the responsible
  agent and logged. The referee substitutes a safe legal action: check if
  available, otherwise call, otherwise fold. Play continues.
- Fault counts are published beside scores. This runner does not impose an
  additional point penalty or automatic disqualification for faults.
- The current development runner loads student code in-process. Its timeout
  mechanism and filesystem boundary are not a secure isolation guarantee;
  instructors should run only trusted submissions in this mode.

## Scoring and ranking

- The primary score is **net big blinds per 100 hands**:

  `bb/100 = 100 × net chips / (2 × hands played)`

  A positive score means profit. Since every team plays the same number of
  hands at each selected size, the overall bb/100 score gives each selected
  size equal weight. Rankings sort by overall bb/100, then by team name for
  an exact tie.
- The dashboard, Markdown report, JSON, and CSV give an overall scoreboard and
  separate 2-seat, 6-seat, and 9-seat bb/100 values for sizes used in the run.
  They also show hands, net chips, wins/losses/pushes, showdowns, action
  frequencies, results by seat, shared-table opponents, trends, and faults.
- The reported standard error is descriptive, calculated from per-hand chip
  results and converted to bb/100. Related hands and shared opponents mean it
  may overstate precision; a small lead is not proof that one strategy is
  stronger.
- A shared-table opponent row reports results while both teams occupied the
  same table. It is not a separate heads-up result.

## Running and auditing

```bash
uv run python scripts/run_tournament.py ./submissions \
  --game holdem --table-sizes 2 6 9 \
  --hands 1000 --rounds 6 --seed 42 \
  --output ./data/tournaments/class-run
```

The output directory must be new or empty and outside the submission directory.
It contains `dashboard.html`, `report.md`, `report.json`, `scoreboard.csv`, and
one JSONL replay per match under `replays/`. The report records seeds, timeout,
source hashes, Python version, arena commit where available, and the dependency
lock hash. Instructor replays contain hidden cards and should not be shared
during live play. Re-running with the same code, dependencies, settings, and
seed reproduces the authoritative deal and schedule; agent code must itself
behave deterministically for identical results.
