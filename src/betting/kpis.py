import numpy as np
import pandas as pd

from src.core.config import ODDS, STAKE
from src.core.stats import bootstrap_sums

# Order of the columns of strategy_6_results.csv
ML_KPIS = [
    "nb_bets", "prop_winning_bets", "final_gain", "max_cumulative_gain", "max_cumulative_loss",
    "max_consecutive_losses", "nb_three_or_more_consecutive_losses",
    "max_gain_day", "max_loss_day", "roi", "strat_score",
]


def check_one_row_per_match(df: pd.DataFrame) -> None:
    """
    Every KPI counts one bet per row. Raise if a player has several rows for the same match, as in
    a table with one row per goal: a bet won with two goals would count twice.
    """

    nb_duplicates = df.duplicated(["player_id", "match_id"]).sum()

    if nb_duplicates > 0:
        raise ValueError(f"Expected one row per player and match, found {nb_duplicates} more")


def compute_common_kpis(df: pd.DataFrame, df_days: pd.DataFrame) -> dict:
    """
    KPIs shared by all the strategies: everything but the score, whose formula differs.
    """

    check_one_row_per_match(df)

    nb_bets = (df["stake"] > 0).sum()
    total_stake = df["stake"].sum()
    final_gain = df["cumulative_gain"].iloc[-1]
    lowest_cumulative_gain = df["cumulative_gain"].min()

    return {
        "nb_bets": nb_bets,
        "prop_winning_bets": (df["gain"] > 0).sum() / nb_bets if nb_bets > 0 else 0,
        "final_gain": final_gain,
        "max_cumulative_gain": df["cumulative_gain"].max(),
        "max_cumulative_loss": min(lowest_cumulative_gain, 0),  # 0 if the gain never goes below 0
        "max_gain_day": df_days["daily_gain"].max(),
        "max_loss_day": df_days["daily_gain"].min(),
        "roi": final_gain / total_stake if total_stake > 0 else 0,
    }


def compute_kpis(df: pd.DataFrame, df_days: pd.DataFrame) -> dict:
    """
    KPIs of strategies 1 to 5.
    """

    kpis = compute_common_kpis(df, df_days)

    # Strat score : max cumulative gain * prop winning bets / max loss day
    loss_score = -kpis["max_loss_day"] if kpis["max_loss_day"] < 0 else 1
    kpis["strat_score"] = kpis["max_cumulative_gain"] * kpis["prop_winning_bets"] / loss_score

    return kpis


def compute_kpis_for_ml_strat(df: pd.DataFrame, df_days: pd.DataFrame) -> dict:
    """
    KPIs of strategy 6: we also care about the consecutive losses, which make the stake grow.
    """

    kpis = compute_common_kpis(df, df_days)
    kpis["max_consecutive_losses"] = df["consecutive_losses"].max()
    kpis["nb_three_or_more_consecutive_losses"] = (df["consecutive_losses"] >= 3).sum()

    # Strat score : max cumulative gain * prop winning bets / max consecutive losses
    loss_score = kpis["max_consecutive_losses"] if kpis["max_consecutive_losses"] > 0 else 1
    kpis["strat_score"] = kpis["max_cumulative_gain"] * kpis["prop_winning_bets"] / loss_score

    return {name: kpis[name] for name in ML_KPIS}


def select_bets(df: pd.DataFrame) -> pd.DataFrame:
    """
    One row per bet, in the order of the bets: the matches without a bet are left out.
    """

    check_one_row_per_match(df)

    return df[df["stake"] > 0]


def final_gain_at_odds(df: pd.DataFrame, odds: float) -> float:
    """
    Final gain of the same bets at other odds. No need to run the strategy again: neither the
    bets nor the stakes depend on the odds.
    """

    bets = select_bets(df)
    won_stakes = bets.loc[bets["gain"] > 0, "stake"].sum()

    return odds * won_stakes - bets["stake"].sum()


def required_bankroll(bets: pd.DataFrame) -> float:
    """
    Smallest capital that pays every stake, even for someone who starts at the worst moment.

    The worst moment is when the cumulative gain is at its highest: the earlier gains are not
    there to help, and the capital must cover all that is lost since, plus the next stake.
    With one martingale for all the bets, n losses in a row cost 1 + 2 + 4 + ... and the next
    stake is 2^n: the bankroll is 2^(n+1) - 1.
    """

    gain_before = bets["gain"].cumsum() - bets["gain"]
    lost_since_the_top = gain_before.cummax() - gain_before

    return (lost_since_the_top + bets["stake"]).max()


def risk_kpis(df: pd.DataFrame, odds: float = ODDS) -> dict:
    """
    Price and capital of a strategy, to read next to its gain.
    odds: those the strategy was run with.

    - break_even_odds: 1 / win rate. Below, each bet loses money on average, whatever the stakes.
    - bankroll and return_on_bankroll: see required_bankroll. Unlike the roi, which divides by the
      sum of the stakes, they compare a martingale and a fixed stake with the same capital.
    - fixed_stake_*: what the same bets give with a fixed stake, its 95% interval, and the
      probability of no gain. At odds of 2.0, a martingale without limit wins about one stake per
      winning bet, even if the bets are badly chosen: its own gain does not tell if they are good.
    """

    bets = select_bets(df)
    is_won = bets["gain"] > 0
    nb_bets, nb_wins = len(bets), is_won.sum()
    final_gain = bets["gain"].sum()
    bankroll = required_bankroll(bets)

    fixed_stake_gains = np.where(is_won, odds - 1, -1) * STAKE
    possible_gains = bootstrap_sums(fixed_stake_gains)
    gain_low, gain_high = np.percentile(possible_gains, [2.5, 97.5])

    return {
        "nb_bets": nb_bets,
        "prop_winning_bets": nb_wins / nb_bets if nb_bets > 0 else np.nan,
        "break_even_odds": nb_bets / nb_wins if nb_wins > 0 else np.nan,
        "final_gain": final_gain,
        "max_consecutive_losses": df["consecutive_losses"].max(),
        "max_stake": df["stake"].max(),
        "bankroll": bankroll,
        "return_on_bankroll": final_gain / bankroll,
        "fixed_stake_gain": fixed_stake_gains.sum(),
        "fixed_stake_gain_low": gain_low,
        "fixed_stake_gain_high": gain_high,
        "fixed_stake_prob_no_gain": (possible_gains <= 0).mean(),
    }
