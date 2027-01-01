"""The KPIs published in results/, on three bets and one match without a bet."""

import pandas as pd
import pytest

from src.betting.kpis import (
    compute_kpis, compute_kpis_for_ml_strat, final_gain_at_odds, required_bankroll, risk_kpis, select_bets,
)


@pytest.fixture
def df_bets():
    return pd.DataFrame({
        "player_id": 1,
        "match_id": [101, 102, 103, 104],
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
def test_a_gain_that_never_goes_below_zero_is_not_a_loss(df_bets, df_days, compute):
    df_bets["cumulative_gain"] = [3, 1, 1, 5]

    assert compute(df_bets, df_days)["max_cumulative_loss"] == 0


@pytest.mark.parametrize("compute", [compute_kpis, compute_kpis_for_ml_strat])
def test_no_bet_gives_zeros_instead_of_a_division_by_zero(compute):
    df_bets = pd.DataFrame({
        "player_id": 1, "match_id": [101, 102, 103],
        "stake": 0, "gain": 0, "cumulative_gain": 0, "consecutive_losses": 0,
    })
    kpis = compute(df_bets, pd.DataFrame({"daily_gain": [0]}))

    assert set(kpis.values()) == {0}


@pytest.fixture
def df_martingale():
    """
    A martingale at odds of 3.0: two losses, a win, a match without a bet, then a loss.
    """

    return pd.DataFrame([
        (2, 101, 1, -1, 0),
        (2, 102, 2, -2, 1),
        (2, 103, 4, 8, 2),
        (2, 104, 0, 0, 0),
        (1, 103, 1, -1, 0),  # same match, another player: another bet, and it stays the last one
    ], columns=["player_id", "match_id", "stake", "gain", "consecutive_losses"])


def test_matches_without_a_bet_are_left_out(df_martingale):
    bets = select_bets(df_martingale)

    assert bets["stake"].tolist() == [1, 2, 4, 1]
    assert bets["gain"].tolist() == [-1, -2, 8, -1]


@pytest.mark.parametrize("compute", [
    compute_kpis,
    compute_kpis_for_ml_strat,
    lambda df, df_days: risk_kpis(df),
    lambda df, df_days: final_gain_at_odds(df, odds=2.0),
], ids=["strategies_1_to_5", "strategy_6", "risk", "odds"])
def test_one_row_per_goal_is_refused(df_bets, df_days, compute):
    """A match with two goals, on two rows: its bet would count twice."""

    compute(df_bets, df_days)

    with pytest.raises(ValueError, match="one row per player and match, found 1 more"):
        compute(pd.concat([df_bets, df_bets.tail(1)]), df_days)


def test_risk_kpis(df_martingale):
    kpis = risk_kpis(df_martingale, odds=3.0)

    assert kpis == pytest.approx({
        "nb_bets": 4,
        "prop_winning_bets": 1 / 4,
        "break_even_odds": 4,
        "final_gain": 4,
        "max_consecutive_losses": 2,
        "max_stake": 4,
        "bankroll": 7,  # 1 and 2 lost, then a stake of 4
        "return_on_bankroll": 4 / 7,
        "fixed_stake_gain": -1,  # a win brings 2, three losses cost 3
        # Out of 4 draws, 0 to 3 wins cover 95% of the cases: from -4 to 3 x 2 - 1
        "fixed_stake_gain_low": -4,
        "fixed_stake_gain_high": 5,
        "fixed_stake_prob_no_gain": 0.738,  # at most one win out of 4: 0.75^4 + 4 x 0.25 x 0.75^3
    }, abs=0.02)


def test_getting_the_stakes_back_is_not_a_gain():
    """One win and one loss at 2.0. Out of two draws: a total of -2, 0, 0 or 2."""

    df = pd.DataFrame({
        "player_id": 1, "match_id": [101, 102], "stake": 1, "gain": [1, -1], "consecutive_losses": 0,
    })

    assert risk_kpis(df)["fixed_stake_prob_no_gain"] == pytest.approx(3 / 4, abs=0.02)


def test_earlier_gains_do_not_lower_the_bankroll():
    """Five wins, then three losses in a row: 1 + 2 + 4 + 8 = 2^4 - 1, and not 5 less."""

    bets = pd.DataFrame({"stake": [1, 1, 1, 1, 1, 1, 2, 4, 8], "gain": [1, 1, 1, 1, 1, -1, -2, -4, 8]})

    assert required_bankroll(bets) == 15


@pytest.mark.parametrize("odds, gain", [(3.0, 4), (2.0, 0), (1.5, -2)])
def test_gain_of_the_same_bets_at_other_odds(df_martingale, odds, gain):
    assert final_gain_at_odds(df_martingale, odds) == gain  # 4 won out of 8 staked


def test_without_a_win_no_odds_are_enough(df_martingale):
    kpis = risk_kpis(df_martingale[df_martingale["gain"] < 0])

    assert (kpis["nb_bets"], kpis["prop_winning_bets"], kpis["fixed_stake_prob_no_gain"]) == (3, 0, 1)
    assert pd.isna(kpis["break_even_odds"])


def test_without_a_bet_the_risk_is_unknown(df_martingale):
    kpis = risk_kpis(df_martingale[df_martingale["stake"] == 0])

    assert (kpis["nb_bets"], kpis["final_gain"], kpis["fixed_stake_gain"]) == (0, 0, 0)
    for name in ["prop_winning_bets", "break_even_odds", "bankroll", "return_on_bankroll"]:
        assert pd.isna(kpis[name])
