from collections import defaultdict

import pandas as pd

from src.core.config import ODDS, STAKE


def run_martingale(
    df: pd.DataFrame,
    bet_mask: pd.Series,
    group_by: str | None = None,
    max_doublings: int | None = None,
    odds: float = ODDS,
    stake: float = STAKE,
) -> pd.DataFrame:
    """
    Bet on the rows where bet_mask is True, and double the stake after each loss.

    df: one row per possible bet, with a "scored" column (1 if the bet is won). The bets are
        placed in the order of the rows, which the caller chooses: nothing is sorted here.
    group_by: column whose values each have their own count of losses, such as "player_id".
        None: one count for all the bets.
    max_doublings: number of doublings after which the stake stops growing. None: no limit.
        0: fixed stake.

    Returns a copy of df with three more columns: stake, gain and consecutive_losses (the
    count before the bet). A row without a bet has a stake and a gain of 0.
    """

    # The rows are read by position below: a mask in another order would bet on the wrong matches
    if not bet_mask.index.equals(df.index):
        raise ValueError("bet_mask and df must have the same index, in the same order")

    groups = df[group_by] if group_by else ["all"] * len(df)
    losses = defaultdict(int) # consecutive losses so far in each group
    stakes, gains, losses_before = [], [], []

    for group, is_bet, is_won in zip(groups, bet_mask, df["scored"] == 1):
        losses_before.append(losses[group])

        if not is_bet:
            stakes.append(0)
            gains.append(0)
            continue

        doublings = losses[group] if max_doublings is None else min(losses[group], max_doublings)
        current_stake = stake * 2 ** doublings
        stakes.append(current_stake)

        if is_won:
            gains.append(odds * current_stake - current_stake)
            losses[group] = 0
        else:
            gains.append(-current_stake)
            losses[group] += 1

    df = df.assign(stake=stakes, gain=gains, consecutive_losses=losses_before)

    # Whole gains are kept as integers: strategy_6_results.csv shows 80, not 80.0
    if (df["gain"] % 1 == 0).all():
        df["gain"] = df["gain"].astype(int)

    return df


def aggregate_daily(df: pd.DataFrame) -> pd.DataFrame:
    """
    Gain of each day, and cumulative gain at the end of it.
    """

    return df.groupby("date").agg(
        daily_gain=("gain", "sum"),
        daily_cumulative_gain=("cumulative_gain", "last")
    )
