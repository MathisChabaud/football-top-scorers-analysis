"""The KPIs published in results/, on three bets and one match without a bet."""

import pandas as pd
import pytest

from src.betting.kpis import compute_kpis, compute_kpis_for_ml_strat


@pytest.fixture
def df_bets():
    return pd.DataFrame({
        "stake": [1, 2, 0, 4],
        "gain": [-1, -2, 0, 4],
        "cumulative_gain": [-1, -3, -3, 1],
        "consecutive_losses": [0, 1, 2, 2],
    })


@pytest.fixture
def df_days():
    return pd.DataFrame({"daily_gain": [-3, 4]})


COMMON = {
    "nb_bets": 3,  # the row with a stake of 0 is not a bet
    "prop_winning_bets": 1 / 3,
    "final_gain": 1,
    "max_cumulative_gain": 1,
    "max_cumulative_loss": -3,
    "max_gain_day": 4,
    "max_loss_day": -3,
    "roi": 1 / 7,  # 1 won for 7 staked
}


def test_kpis_of_strategies_1_to_5(df_bets, df_days):
    kpis = compute_kpis(df_bets, df_days)

    assert kpis == pytest.approx({**COMMON, "strat_score": 1 / 9})  # 1 x 1/3, divided by the worst day


def test_kpis_of_strategy_6(df_bets, df_days):
    kpis = compute_kpis_for_ml_strat(df_bets, df_days)

    assert kpis == pytest.approx({
        **COMMON,
        "max_consecutive_losses": 2,
        "nb_three_or_more_consecutive_losses": 0,
        "strat_score": 1 / 6,  # 1 x 1/3, divided by the longest losing run
    })


def test_order_of_the_published_columns(df_bets, df_days):
    assert list(compute_kpis(df_bets, df_days)) == [
        "nb_bets", "prop_winning_bets", "final_gain", "max_cumulative_gain", "max_cumulative_loss",
        "max_gain_day", "max_loss_day", "roi", "strat_score",
    ]
    assert list(compute_kpis_for_ml_strat(df_bets, df_days)) == [
        "nb_bets", "prop_winning_bets", "final_gain", "max_cumulative_gain", "max_cumulative_loss",
        "max_consecutive_losses", "nb_three_or_more_consecutive_losses",
        "max_gain_day", "max_loss_day", "roi", "strat_score",
    ]


def test_three_losses_in_a_row_are_counted(df_bets, df_days):
    df_bets["consecutive_losses"] = [2, 3, 4, 0]

    assert compute_kpis_for_ml_strat(df_bets, df_days)["nb_three_or_more_consecutive_losses"] == 2


@pytest.mark.parametrize("compute", [compute_kpis, compute_kpis_for_ml_strat])
def test_no_bet_gives_zeros_instead_of_a_division_by_zero(compute):
    df_bets = pd.DataFrame(0, index=range(3), columns=["stake", "gain", "cumulative_gain", "consecutive_losses"])
    kpis = compute(df_bets, pd.DataFrame({"daily_gain": [0]}))

    assert set(kpis.values()) == {0}
