"""
The martingale engine, on six bets simple enough to follow with a pencil.

    row     A   B   C   D   E   F
    player  1   2   1   2   1   2
    scored  no  no  no  yes yes no
"""

import pandas as pd
import pytest

from src.betting.engine import aggregate_daily, run_martingale


@pytest.fixture
def df_bets():
    # The index is not in order, like that of the real tables once filtered and sorted
    return pd.DataFrame({
        "date": ["2024-08-10", "2024-08-10", "2024-08-17", "2024-08-17", "2024-08-24", "2024-08-24"],
        "player_id": [1, 2, 1, 2, 1, 2],
        "scored": [0, 0, 0, 1, 1, 0],
    }, index=[7, 3, 9, 1, 8, 2])


@pytest.fixture
def all_rows(df_bets):
    return pd.Series(True, index=df_bets.index)


def test_stake_doubles_after_each_loss_and_restarts_after_a_win(df_bets, all_rows):
    df = run_martingale(df_bets, all_rows, odds=2.0, stake=1)

    assert df["stake"].tolist() == [1, 2, 4, 8, 1, 1]
    assert df["gain"].tolist() == [-1, -2, -4, 8, 1, -1]
    assert df["consecutive_losses"].tolist() == [0, 1, 2, 3, 0, 0]


def test_each_player_can_have_their_own_count_of_losses(df_bets, all_rows):
    df = run_martingale(df_bets, all_rows, group_by="player_id", odds=2.0, stake=1)

    assert df["stake"].tolist() == [1, 1, 2, 2, 4, 1]
    assert df["gain"].tolist() == [-1, -1, -2, 2, 4, -1]
    assert df["consecutive_losses"].tolist() == [0, 0, 1, 1, 2, 0]


def test_a_row_without_a_bet_changes_nothing(df_bets, all_rows):
    all_rows[9] = False  # row C, a loss: it must not be counted

    df = run_martingale(df_bets, all_rows, odds=2.0, stake=1)

    assert df["stake"].tolist() == [1, 2, 0, 4, 1, 1]
    assert df["gain"].tolist() == [-1, -2, 0, 4, 1, -1]
    assert df["consecutive_losses"].tolist() == [0, 1, 2, 2, 0, 0]


@pytest.mark.parametrize("max_doublings, stakes", [
    (0, [1, 1, 1, 1, 1, 1]),  # fixed stake
    (2, [1, 2, 4, 4, 1, 1]),  # never more than 4 times the first stake
])
def test_the_stake_can_be_limited(df_bets, all_rows, max_doublings, stakes):
    df = run_martingale(df_bets, all_rows, max_doublings=max_doublings, odds=2.0, stake=1)

    assert df["stake"].tolist() == stakes
    assert df["consecutive_losses"].tolist() == [0, 1, 2, 3, 0, 0]  # the losses are still counted


def test_odds_and_stake_are_parameters(df_bets, all_rows):
    df = run_martingale(df_bets, all_rows, max_doublings=0, odds=1.85, stake=10)

    assert df["gain"].tolist() == pytest.approx([-10, -10, -10, 8.5, 8.5, -10])


def test_whole_gains_are_integers(df_bets, all_rows):
    """Otherwise strategy_6_results.csv would show 80.0 instead of 80."""

    assert run_martingale(df_bets, all_rows, odds=2.0, stake=1)["gain"].dtype == int
    assert run_martingale(df_bets, all_rows, odds=1.85, stake=1)["gain"].dtype == float


def test_a_mask_in_another_order_is_refused(df_bets, all_rows):
    with pytest.raises(ValueError, match="same index"):
        run_martingale(df_bets, all_rows.sort_index())


def test_the_input_is_left_unchanged(df_bets, all_rows):
    before = df_bets.copy()
    run_martingale(df_bets, all_rows)

    pd.testing.assert_frame_equal(df_bets, before)


def test_gains_are_added_up_by_day(df_bets):
    df_bets["gain"] = [-1, -2, -4, 8, 1, -1]
    df_bets["cumulative_gain"] = [-1, -3, -7, 1, 2, 1]

    df_days = aggregate_daily(df_bets)

    assert df_days.index.tolist() == ["2024-08-10", "2024-08-17", "2024-08-24"]
    assert df_days["daily_gain"].tolist() == [-3, 4, 0]
    assert df_days["daily_cumulative_gain"].tolist() == [-3, 1, 1]
