import pandas as pd
import pytest

from src.betting import backtest
from src.betting.strategies import strategy_1, strategy_4, strategy_5
from src.core.stats import wilson_interval


@pytest.fixture
def runs_1_5(df_matches, df_matches_goals, df_delay_score, monkeypatch):
    """Strategies 1 to 5 on every hand-made match: the test starts before the first one."""

    monkeypatch.setattr(backtest, "TEST_START", "2024-08-01")

    return backtest.run_strategies_1_5(df_matches, df_matches_goals, df_delay_score)


def test_lines_of_strategies_1_to_5(runs_1_5):
    df_results = backtest.create_results_dataset(runs_1_5)

    assert df_results["strategy"].tolist() == [
        "strategy_1", "strategy_2_1", "strategy_2_2", "strategy_3", "strategy_4",
        "strategy_5_1", "strategy_5_2", "strategy_5_3",
    ]


def test_strategies_1_to_5_bet_from_the_first_day_of_the_test(
    df_matches, df_matches_goals, df_delay_score, monkeypatch
):
    monkeypatch.setattr(backtest, "TEST_START", "2024-08-24")  # the day of match 103
    runs = backtest.run_strategies_1_5(df_matches, df_matches_goals, df_delay_score)

    def bets(name):
        df, _ = runs[name]
        return df.loc[df["stake"] > 0, ["match_id", "player_id", "stake"]].values.tolist()

    # Match 102 would have been a lost bet on player 1. It is before the test: the stake starts at 1
    assert bets("strategy_4") == [[103, 1, 1], [303, 3, 1], [105, 1, 1]]
    # The wait does go back further: 150 minutes before match 103, when player 1 usually waits 100
    assert bets("strategy_5_1") == [[103, 1, 1]]


def test_lines_of_strategy_6(monkeypatch):
    calls = []

    def fake_strategy_6(df_features_with_ids, model_name, params, threshold):
        calls.append((model_name, params, threshold))
        df = pd.DataFrame({
            "player_id": [1], "match_id": [101],
            "stake": [1], "gain": [1], "cumulative_gain": [1], "consecutive_losses": [0],
        })
        return df, pd.DataFrame({"daily_gain": [1]})

    monkeypatch.setattr(backtest, "strategy_6", fake_strategy_6)
    params_lr, params_xgb = {"C": 1}, {"max_depth": 3}

    runs = backtest.run_strategy_6(pd.DataFrame(), {"logistic_regression": params_lr, "xgboost": params_xgb})
    df_results = backtest.create_results_dataset_for_ml_strat(runs)

    assert dict(zip(df_results["strategy"], calls, strict=True)) == {
        "strategy_6_noML": ("logistic_regression", params_lr, 0),
        "strategy_6_lr_0.5": ("logistic_regression", params_lr, 0.5),
        "strategy_6_lr_0.53": ("logistic_regression", params_lr, 0.53),
        "strategy_6_lr_0.55": ("logistic_regression", params_lr, 0.55),
        "strategy_6_lr_0.6": ("logistic_regression", params_lr, 0.6),
        "strategy_6_lr_0.65": ("logistic_regression", params_lr, 0.65),
        "strategy_6_xgb_0.5": ("xgboost", params_xgb, 0.5),
        "strategy_6_xgb_0.53": ("xgboost", params_xgb, 0.53),
        "strategy_6_xgb_0.55": ("xgboost", params_xgb, 0.55),
        "strategy_6_xgb_0.6": ("xgboost", params_xgb, 0.6),
        "strategy_6_xgb_0.65": ("xgboost", params_xgb, 0.65),
    }


def test_risk_has_one_line_per_strategy_and_ignores_the_way_to_stake(runs_1_5):
    df_risk = backtest.create_risk_dataset(runs_1_5).set_index("strategy")

    assert df_risk.index.tolist() == list(runs_1_5)
    # Strategies 1, 3 and 4 place the same bets: only the stakes, and the capital, differ
    same_bets = df_risk.loc[["strategy_1", "strategy_3", "strategy_4"]]
    for name in ["nb_bets", "break_even_odds", "fixed_stake_gain", "fixed_stake_gain_low", "fixed_stake_gain_high"]:
        assert same_bets[name].nunique() == 1
    assert same_bets["max_stake"].tolist() == [1, 2, 2]


def test_gain_at_each_odds_is_the_one_of_a_new_run(runs_1_5, df_matches, df_matches_goals, df_delay_score):
    """The file deduces it from the run at 2.0. Here the strategies are really run again."""

    df_odds = backtest.create_odds_sensitivity_dataset(runs_1_5)

    assert df_odds["strategy"].unique().tolist() == list(runs_1_5)
    assert df_odds["break_even_win_rate"].tolist() == pytest.approx((1 / df_odds["odds"]).tolist())

    gains = df_odds.set_index(["strategy", "odds"])["final_gain"]
    matches = df_matches.rename(columns={"id": "match_id"})
    for odds in [1.7, 1.75, 1.8, 1.85, 1.9, 1.95, 2.0]:
        for name, strategy, table in [
            ("strategy_1", strategy_1, matches),
            ("strategy_4", strategy_4, matches),
            ("strategy_5_1", strategy_5, df_matches_goals),
        ]:
            df, _ = strategy(table, df_delay_score, odds=odds)
            assert gains[name, odds] == pytest.approx(df["gain"].sum())


@pytest.fixture
def df_rule():
    return pd.DataFrame({"starting": [1, 1, 1, 0, 1], "scored": [1, 1, 0, 1, 0]})


def test_a_rule_is_judged_on_all_rows_and_bets_on_starters_only(df_rule):
    result = backtest.evaluate_rule(df_rule, pd.Series([1, 1, 1, 1, 0]))

    assert (result["nb_rows"], result["accuracy"]) == (5, 4 / 5)
    assert (result["accuracy_low"], result["accuracy_high"]) == wilson_interval(4, 5)
    # The fourth row is a substitute: predicted right, but no bet. Two wins and a loss, always 1 staked
    assert (result["nb_bets"], result["prop_winning_bets"]) == (3, 2 / 3)
    assert (result["prop_winning_bets_low"], result["prop_winning_bets_high"]) == wilson_interval(2, 3)
    assert result["final_gain"] == 1


def test_the_stake_of_a_rule_does_not_grow_after_a_loss():
    df = pd.DataFrame({"starting": 1, "scored": [0, 0, 1]})

    assert backtest.evaluate_rule(df, pd.Series([1, 1, 1]))["final_gain"] == -1  # 2 with a martingale


def test_a_rule_that_never_bets_has_no_win_rate(df_rule):
    result = backtest.evaluate_rule(df_rule, pd.Series([0, 0, 0, 0, 0]))

    assert (result["accuracy"], result["nb_bets"], result["final_gain"]) == (2 / 5, 0, 0)
    for name in ["prop_winning_bets", "prop_winning_bets_low", "prop_winning_bets_high"]:
        assert pd.isna(result[name])


def test_lines_of_the_baselines(monkeypatch):
    """Sixteen matches to train, four to test. The models are replaced by chosen probabilities."""

    monkeypatch.setattr("src.ml.split.TEST_START", "2024-08-17")

    df_features = pd.DataFrame({
        "match_id": range(20),
        "date": [f"2024-08-{day:02d}" for day in range(1, 21)],
        "player_id": [1, 2] * 8 + [1, 1, 2, 1],
        "reliability_score": 0.9,
        "starting": [1] * 16 + [1, 1, 1, 0],
        # In training, player 1 scores in 4 matches out of 8 and player 2 in 1 out of 8
        "scored": [1, 0] * 4 + [0, 1] + [0, 0] * 3 + [0, 1, 1, 1],
    })
    probabilities = {"logistic_regression": [0.5, 0.49, 0.9, 0.8], "xgboost": [0.4, 0.9, 0.9, 0.1]}
    params = {"logistic_regression": {"C": 1}, "xgboost": {"max_depth": 3}}
    calls = []

    def fake_train_and_predict(X_train, y_train, X_test, model_name, model_params):
        assert list(X_train.columns) == list(X_test.columns) == ["reliability_score", "starting"]
        assert (len(X_train), model_params) == (16, params[model_name])
        return None, pd.Series(probabilities[model_name]).to_numpy()

    def fake_predict_out_of_fold(X, y, player_ids, model_name, model_params, unseen_players):
        assert list(X.columns) == ["reliability_score", "starting"]
        assert (y.tolist(), player_ids.tolist()) == (df_features["scored"].tolist(), df_features["player_id"].tolist())
        calls.append((model_name, model_params, unseen_players))
        # Known players: never a goal. Unknown players: always one
        return pd.Series(0.9 if unseen_players else 0.1, index=X.index)

    monkeypatch.setattr(backtest, "train_and_predict", fake_train_and_predict)
    monkeypatch.setattr(backtest, "predict_out_of_fold", fake_predict_out_of_fold)

    df_baselines = backtest.create_baselines_dataset(df_features, params)

    columns = ["evaluated_on", "rule", "nb_rows", "accuracy", "nb_bets", "final_gain"]
    assert df_baselines[columns].values.tolist() == [
        ["test_period", "all_starters", 4, 2 / 4, 3, 1],
        ["test_period", "majority_class", 4, 1 / 4, 0, 0],
        ["test_period", "player_rate", 4, 2 / 4, 2, 0],  # a rate of exactly 0.5 is enough to bet
        ["test_period", "logistic_regression", 4, 2 / 4, 2, 0],
        ["test_period", "xgboost", 4, 3 / 4, 2, 2],
        ["5_folds", "all_starters", 20, 7 / 20, 19, -5],
        ["5_folds", "logistic_regression_seen_players", 20, 12 / 20, 0, 0],
        ["5_folds", "logistic_regression_unseen_players", 20, 8 / 20, 19, -5],
        ["5_folds", "xgboost_seen_players", 20, 12 / 20, 0, 0],
        ["5_folds", "xgboost_unseen_players", 20, 8 / 20, 19, -5],
    ]
    assert calls == [
        ("logistic_regression", {"C": 1}, False),
        ("logistic_regression", {"C": 1}, True),
        ("xgboost", {"max_depth": 3}, False),
        ("xgboost", {"max_depth": 3}, True),
    ]
