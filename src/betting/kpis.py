import pandas as pd

# Order of the columns of strategy_6_results.csv
ML_KPIS = [
    "nb_bets", "prop_winning_bets", "final_gain", "max_cumulative_gain", "max_cumulative_loss",
    "max_consecutive_losses", "nb_three_or_more_consecutive_losses",
    "max_gain_day", "max_loss_day", "roi", "strat_score",
]


def compute_common_kpis(df: pd.DataFrame, df_days: pd.DataFrame) -> dict:
    """
    KPIs shared by all the strategies: everything but the score, whose formula differs.
    """

    nb_bets = (df["stake"] > 0).sum()
    total_stake = df["stake"].sum()
    final_gain = df["cumulative_gain"].iloc[-1]
    lowest_cumulative_gain = df["cumulative_gain"].min()

    return {
        "nb_bets": nb_bets,
        "prop_winning_bets": (df["gain"] > 0).sum() / nb_bets if nb_bets > 0 else 0,
        "final_gain": final_gain,
        "max_cumulative_gain": df["cumulative_gain"].max(),
        "max_cumulative_loss": lowest_cumulative_gain if lowest_cumulative_gain <= 0 else 1,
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
