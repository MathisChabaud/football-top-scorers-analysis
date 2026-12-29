"""Each line of the two published CSVs must carry the name of the configuration that produced it."""

import pandas as pd

from src.betting import backtest


def test_lines_of_strategies_1_to_5(df_matches, df_matches_goals, df_delay_score):
    df_results = backtest.create_results_dataset(df_matches, df_matches_goals, df_delay_score)

    assert df_results["strategy"].tolist() == [
        "strategy_1", "strategy_2_1", "strategy_2_2", "strategy_3", "strategy_4",
        "strategy_5_1", "strategy_5_2", "strategy_5_3",
    ]


def test_lines_of_strategy_6(monkeypatch):
    calls = []

    def fake_strategy_6(df_features_with_ids, model_name, params, threshold):
        calls.append((model_name, params, threshold))
        df = pd.DataFrame({"stake": [1], "gain": [1], "cumulative_gain": [1], "consecutive_losses": [0]})
        return df, pd.DataFrame({"daily_gain": [1]})

    monkeypatch.setattr(backtest, "strategy_6", fake_strategy_6)
    params_lr, params_xgb = {"C": 1}, {"max_depth": 3}

    df_results = backtest.create_results_dataset_for_ml_strat(
        pd.DataFrame(), {"logistic_regression": params_lr, "xgboost": params_xgb}
    )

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
