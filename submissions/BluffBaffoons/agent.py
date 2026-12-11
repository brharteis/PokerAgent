"""BluffBaffoons: a simple rule-based Texas Hold'em agent.

Strategy in one paragraph:
- Preflop, score the two hole cards with a simplified Chen formula. Raise strong
  hands, call cheaply with playable hands, and fold the rest.
- Postflop, grade the made hand (ignoring board-only strength; a board pair
  plus one of ours counts as one pair). Bet strong hands for value, call by
  pot odds, and cap how much of our stack one pair or a draw may risk.
- Only bluff now and then when nobody has bet.

"""

from __future__ import annotations

import random
from collections import Counter

from arena import Action, Call, Check, Fold, MatchContext, Observation, RaiseTo

RANKS = "23456789TJQKA"

# Made-hand categories, weakest to strongest.
HIGH_CARD, PAIR, TWO_PAIR, TRIPS, STRAIGHT, FLUSH, FULL_HOUSE, QUADS = range(8)

# Small chance of betting with nothing when everyone has checked to us.
BLUFF_FREQUENCY = 0.10

# Most of our starting stack each hand type may have in the pot after calling.
TWO_PAIR_CAP = 1.0
TOP_PAIR_CAP = 1.0
WEAK_PAIR_CAP = 0.35
DRAW_CAP = 0.5

# Heads-up, raise (instead of limp) unopened hands with a Chen score of 7+.
HEADS_UP_OPEN_RAISE = False


# --------------------------------------------------------------------------
# Card helpers
# --------------------------------------------------------------------------


def rank_value(card: str) -> int:
    """'As' -> 14, 'Td' -> 10, '2c' -> 2."""
    return RANKS.index(card[0]) + 2


def suit(card: str) -> str:
    return card[1]


def chen_score(hole: tuple[str, ...]) -> float:
    """Simplified Chen formula: roughly -1 (72 offsuit) to 20 (AA)."""
    high, low = sorted((rank_value(c) for c in hole), reverse=True)
    points = {14: 10.0, 13: 8.0, 12: 7.0, 11: 6.0}
    score = points.get(high, high / 2)

    if high == low:  # pocket pair
        return max(score * 2, 5.0)
    if suit(hole[0]) == suit(hole[1]):
        score += 2
    gap = high - low - 1
    score -= {0: 0, 1: 1, 2: 2, 3: 4}.get(gap, 5)
    if gap <= 1 and high < 12:  # small connectors can make straights
        score += 1
    return score


def has_straight(values: set[int]) -> bool:
    if 14 in values:
        values = values | {1}  # ace can be low: A-2-3-4-5
    return any(all(v + i in values for i in range(5)) for v in range(1, 11))


def hand_category(cards: list[str]) -> int:
    """Return the best made-hand category found in ``cards``."""
    if not cards:
        return HIGH_CARD
    rank_counts = sorted(Counter(rank_value(c) for c in cards).values(), reverse=True)
    flush = max(Counter(suit(c) for c in cards).values()) >= 5
    straight = has_straight({rank_value(c) for c in cards})

    if rank_counts[0] == 4:
        return QUADS
    if rank_counts[0] == 3 and len(rank_counts) > 1 and rank_counts[1] >= 2:
        return FULL_HOUSE
    if flush:
        return FLUSH
    if straight:
        return STRAIGHT
    if rank_counts[0] == 3:
        return TRIPS
    if rank_counts[0] == 2 and len(rank_counts) > 1 and rank_counts[1] == 2:
        return TWO_PAIR
    if rank_counts[0] == 2:
        return PAIR
    return HIGH_CARD


def postflop_strength(hole: tuple[str, ...], board: tuple[str, ...]) -> float:
    """Score our made hand, ignoring strength that sits entirely on the board.

    Returns the category number, with 0.5 added for a top pair or overpair.
    """
    mine = hand_category(list(hole) + list(board))
    board_only = hand_category(list(board))
    if mine <= board_only:
        return HIGH_CARD  # we are just "playing the board"

    # "Two pair" made from a board pair is really one pair: everyone shares
    # the board pair. Only count two pair when both hole cards pair the board.
    if mine == TWO_PAIR:
        board_ranks = {rank_value(c) for c in board}
        hole_ranks = [rank_value(c) for c in hole]
        both_hole_cards_used = (
            hole_ranks[0] != hole_ranks[1]
            and all(r in board_ranks for r in hole_ranks)
        )
        if not both_hole_cards_used:
            mine = PAIR

    if mine == PAIR:
        top_board = max(rank_value(c) for c in board)
        hole_values = [rank_value(c) for c in hole]
        board_values = {rank_value(c) for c in board}
        pocket_overpair = hole_values[0] == hole_values[1] > top_board
        top_pair = top_board in hole_values and top_board in board_values
        if pocket_overpair or top_pair:
            return PAIR + 0.5
    return float(mine)


def draw_equity(hole: tuple[str, ...], board: tuple[str, ...]) -> float:
    """Rough chance to complete a flush or open-ended straight draw."""
    if len(board) >= 5:
        return 0.0  # no cards to come on the river
    cards = list(hole) + list(board)
    cards_to_come = 5 - len(board)

    suit_counts = Counter(suit(c) for c in cards)
    flush_draw = any(
        count == 4 and any(suit(c) == s for c in hole)
        for s, count in suit_counts.items()
    )

    values = {rank_value(c) for c in cards}
    if 14 in values:
        values.add(1)
    open_ended = any(
        all(v + i in values for i in range(4)) and 2 <= v <= 10 for v in values
    )

    # Rule of 2 and 4: about 2% per out per card to come.
    outs = (9 if flush_draw else 0) + (8 if open_ended else 0)
    outs = min(outs, 15)  # flush and straight outs overlap
    return min(outs * 2 * cards_to_come, 60) / 100


# --------------------------------------------------------------------------
# Action helpers
# --------------------------------------------------------------------------


def find(legal: tuple[Action, ...], kind: type) -> Action | None:
    for action in legal:
        if isinstance(action, kind):
            return action
    return None


def check_or_fold(legal: tuple[Action, ...]) -> Action:
    return find(legal, Check) or find(legal, Fold) or legal[0]


def check_or_call(legal: tuple[Action, ...]) -> Action:
    return find(legal, Check) or find(legal, Call) or legal[0]


def raise_by_pot(
    obs: Observation, legal: tuple[Action, ...], pot_fraction: float
) -> Action:
    """Raise to about ``pot_fraction`` of the pot after calling.

    ``RaiseTo`` is the TOTAL we want committed on this street, so start from
    what we have already put in this street, add the call, then add the raise.
    """
    if obs.min_raise_to is None or obs.max_raise_to is None:
        return check_or_call(legal)  # raising is not allowed right now
    already_in = obs.current_bet - obs.amount_to_call
    pot_after_call = obs.pot + obs.amount_to_call
    target = already_in + obs.amount_to_call + int(pot_fraction * pot_after_call)
    target = max(obs.min_raise_to, min(target, obs.max_raise_to))
    return RaiseTo(target)


def within_commitment(obs: Observation, cap_fraction: float) -> bool:
    """True if, after calling, we have at most ``cap_fraction`` of our
    starting stack in this hand. Stops one-pair hands from calling off the
    whole stack one "good price" bet at a time."""
    me = obs.players[obs.seat]
    starting = me.stack + me.committed
    after_call = me.committed + min(obs.amount_to_call, me.stack)
    return after_call <= cap_fraction * starting


def pot_odds(obs: Observation) -> float:
    """Share of the final pot we must put in to call."""
    if obs.amount_to_call == 0:
        return 0.0
    return obs.amount_to_call / (obs.pot + obs.amount_to_call)


# --------------------------------------------------------------------------
# The agent
# --------------------------------------------------------------------------


class BluffBaffoonsAgent:
    def __init__(self) -> None:
        # Keep our own seeded RNG so matches stay reproducible.
        self.rng = random.Random(0)

    def new_match(self, context: MatchContext) -> None:
        self.rng = random.Random(context.seed)

    def act(self, observation: Observation, legal_actions: tuple[Action, ...]) -> Action:
        if observation.street == "preflop":
            return self.preflop(observation, legal_actions)
        return self.postflop(observation, legal_actions)

    def preflop(self, obs: Observation, legal: tuple[Action, ...]) -> Action:
        score = chen_score(obs.private_cards)
        table_size = len(obs.players)
        my_stack = obs.players[obs.seat].stack

        # Play tighter at bigger tables: more opponents means stronger hands out.
        premium = 10 if table_size > 2 else 9
        playable = 7 if table_size > 2 else 5

        if score >= premium:
            # Raise, but with merely good premiums don't shove into a huge bet.
            if score >= 12 or obs.amount_to_call <= my_stack // 4:
                return raise_by_pot(obs, legal, 1.0)
            return check_or_call(legal)

        # Heads-up, open-raise decent hands instead of limping when nobody
        # has raised yet.
        if (
            HEADS_UP_OPEN_RAISE
            and table_size == 2
            and score >= 7
            and obs.amount_to_call <= obs.big_blind
        ):
            return raise_by_pot(obs, legal, 1.0)

        if score >= playable and obs.amount_to_call <= 6 * obs.big_blind:
            return check_or_call(legal)

        return check_or_fold(legal)

    def postflop(self, obs: Observation, legal: tuple[Action, ...]) -> Action:
        strength = postflop_strength(obs.private_cards, obs.board_cards)
        facing_bet = obs.amount_to_call > 0

        # Monsters (trips or better): build the pot.
        if strength >= TRIPS:
            return raise_by_pot(obs, legal, 1.0)

        # Two pair: bet when checked to, raise small bets, otherwise call
        # (up to TWO_PAIR_CAP of our stack).
        if strength >= TWO_PAIR:
            if not facing_bet:
                return raise_by_pot(obs, legal, 0.66)
            if not within_commitment(obs, TWO_PAIR_CAP):
                return check_or_fold(legal)
            if pot_odds(obs) < 0.25:
                return raise_by_pot(obs, legal, 0.66)
            return check_or_call(legal)

        # Top pair / overpair: bet for value, call reasonable bets
        # (up to TOP_PAIR_CAP of our stack).
        if strength >= PAIR + 0.5:
            if not facing_bet:
                return raise_by_pot(obs, legal, 0.5)
            if pot_odds(obs) <= 0.35 and within_commitment(obs, TOP_PAIR_CAP):
                return check_or_call(legal)
            return check_or_fold(legal)

        # Weaker pair: check, and call only small bets (up to WEAK_PAIR_CAP).
        if strength >= PAIR:
            if pot_odds(obs) <= 0.25 and within_commitment(obs, WEAK_PAIR_CAP):
                return check_or_call(legal)
            return check_or_fold(legal)

        # Drawing hands: call when the price is right, sometimes semi-bluff.
        equity = draw_equity(obs.private_cards, obs.board_cards)
        if equity > 0:
            if not facing_bet and self.rng.random() < 0.3:
                return raise_by_pot(obs, legal, 0.5)
            if pot_odds(obs) <= equity and within_commitment(obs, DRAW_CAP):
                return check_or_call(legal)
            return check_or_fold(legal)

        # Nothing: occasionally bluff when checked to against few opponents.
        opponents_left = sum(
            not p.folded for p in obs.players if p.seat != obs.seat
        )
        if (
            not facing_bet
            and opponents_left <= 2
            and self.rng.random() < BLUFF_FREQUENCY
        ):
            return raise_by_pot(obs, legal, 0.5)
        return check_or_fold(legal)


def create_agent() -> BluffBaffoonsAgent:
    return BluffBaffoonsAgent()
