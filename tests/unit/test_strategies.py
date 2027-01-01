"""
What each strategy adds to the engine: which matches it bets on, and with which stake.

The odds are 3.0 and not the 2.0 of config.py, to check that every strategy uses the ones it
receives: a win brings twice the stake.
"""

import pandas as pd
import pytest

from src.betting import strategies
from src.betting.strategies import (
    select_bets_on_delay, split_strategy_6_window,
    strategy_1, strategy_2, strategy_3, strategy_4, strategy_5, strategy_6,
)


@pytest.mark.parametrize("strategy, stakes, gains", [
    (strategy_1, [1, 1, 1, 1, 1, 1, 0, 1], [2, 2, -1, 2, 2, -1, 0, -1]),
    (strategy_3, [1, 1, 1, 2, 1, 1, 0, 2], [2, 2, -1, 4, 2, -1, 0, -2]),  # one count of losses
    (strategy_4, [1, 1, 1, 1, 2, 1, 0, 1], [2, 2, -1, 2, 4, -1, 0, -1]),  # one count per player
])
def test_strategies_on_every_starting_player(df_matches, df_delay_score, strategy, stakes, gains):
    df, _ = strategy(df_matches, df_delay_score, odds=3.0)

    # Player 2 is not reliable. In match 104, player 1 comes off the bench: no bet
    assert df["id"].tolist() == [101, 301, 102, 302, 103, 303, 104, 105]
    assert df["stake"].tolist() == stakes
    assert df["gain"].tolist() == gains


@pytest.mark.parametrize("bet_after_avg_delay, delay_prop, expected", [
    (True, 1.0, [False, True, True, False, False]),
    (False, 1.0, [True, True, False, False, False]),  # not the opposite of the line above
    (True, 2.0, [False, False, True, False, False]),
])
def test_when_to_bet_on_a_delay(bet_after_avg_delay, delay_prop, expected):
    df = pd.DataFrame([
        ("FW", 60),
        ("FW", 100),  # exactly the average delay: both rules bet
        ("FW", 200),
        ("FW", None),  # no goal yet, so the wait is unknown: neither bets
        ("Sub", 200),  # never bet on a substitute
    ], columns=["position", "minutes_since_last_goal_before_match"])
    df["avg_delay"] = 100

    assert select_bets_on_delay(df, bet_after_avg_delay, delay_prop).tolist() == expected


@pytest.mark.parametrize("strategy, stakes, gains", [
    (strategy_2, [1, 1, 1], [-1, 2, -1]),
    (strategy_5, [1, 2, 1], [-1, 4, -1]),  # the stake of player 1 has doubled after the loss
])
def test_two_goals_in_a_match_win_a_single_bet(strategy, stakes, gains):
    df_matches_goals = pd.DataFrame([
        (102, "2024-08-24", 1, 2),  # one line per goal
        (102, "2024-08-24", 1, 2),
        (101, "2024-08-17", 1, 0),
        (102, "2024-08-24", 3, 0),  # same match, another player: another bet
        (201, "2024-08-10", 2, 1),  # player 2 is not reliable
    ], columns=["match_id", "date", "player_id", "goals"])
    df_matches_goals["position"] = "FW"
    df_matches_goals["minutes_since_last_goal_before_match"] = 150
    df_delay_score = pd.DataFrame({"player_id": [1, 2, 3], "avg_delay": 100, "reliability_score": [0.9, 0.5, 0.9]})

    df, df_days = strategy(df_matches_goals, df_delay_score, odds=3.0)

    assert df[["match_id", "player_id"]].values.tolist() == [[101, 1], [102, 1], [102, 3]]
    assert df["stake"].tolist() == stakes
    assert df["gain"].tolist() == gains
    assert df_days["daily_cumulative_gain"].tolist() == [-1, sum(gains)]


def test_window_of_strategy_6_is_the_last_matches_of_the_reliable_players():
    df_features = pd.DataFrame({
        "date": [f"2024-08-{day:02d}" for day in range(1, 11)],
        "reliability_score": [0.9, 0.5] * 5,  # the second player is not reliable
        "scored": [1, 0] * 5,
    })

    X_train, X_test, y_train, y_test = split_strategy_6_window(df_features)

    assert X_train["date"].tolist() == ["2024-08-01", "2024-08-03", "2024-08-05", "2024-08-07"]
    assert X_test["date"].tolist() == ["2024-08-09"]
    assert y_train.tolist() == [1, 1, 1, 1] and y_test.tolist() == [1]


def test_strategy_6_bets_on_the_starters_chosen_by_the_model(monkeypatch):
    df_features = pd.DataFrame({
        "match_id": range(20),
        "date": [f"2024-08-{day:02d}" for day in range(1, 21)],
        "player_id": 1,
        "reliability_score": 0.9,
        # The last four matches are the test set
        "starting": [1] * 16 + [1, 1, 0, 1],
        "scored": [1] * 16 + [0, 1, 1, 1],
    })
    columns_of_the_model = []

    def fake_train_and_predict(X_train, y_train, X_test, model_name, params):
        columns_of_the_model.extend(X_train.columns)
        return None, [0.55, 0.4, 0.9, 0.8]

    monkeypatch.setattr(strategies, "train_and_predict", fake_train_and_predict)
    df, _ = strategy_6(df_features, "xgboost", params={}, threshold=0.55, odds=3.0)

    # Bet lost, probability too low, not a starter, bet won with a doubled stake
    assert df["stake"].tolist() == [1, 0, 0, 2]
    assert df["gain"].tolist() == [-1, 0, 0, 4]
    assert columns_of_the_model == ["reliability_score", "starting"]  # neither the ids nor the date
