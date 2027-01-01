import numpy as np
import pandas as pd

from src.betting.engine import run_martingale
from src.betting.kpis import compute_kpis, compute_kpis_for_ml_strat, final_gain_at_odds, risk_kpis
from src.betting.strategies import strategy_1, strategy_2, strategy_3, strategy_4, strategy_5, strategy_6
from src.core.config import ID_COLUMNS, ODDS_GRID, TEST_START
from src.core.stats import wilson_interval
from src.ml.baselines import predict_majority_class, predict_out_of_fold, predict_player_rate
from src.ml.models import train_and_predict
from src.ml.split import filter_players_by_reliability, split_evaluation_window

# What strategy_1_5_results.csv compares, line by line: (strategy, table it reads, parameters to try).
# A line with parameters is named after its rank, such as strategy_5_3: add new parameters at the
# end of their list, so that the published names keep their meaning.
STRATEGIES_1_5 = [
    (strategy_1, "matches", [{}]),
    (strategy_2, "matches_goals", [
        {"bet_after_avg_delay": True, "delay_prop": 1.0},
        {"bet_after_avg_delay": False, "delay_prop": 1.0},
    ]),
    (strategy_3, "matches", [{}]),
    (strategy_4, "matches", [{}]),
    (strategy_5, "matches_goals", [
        {"bet_after_avg_delay": True, "delay_prop": 1.0},
        {"bet_after_avg_delay": False, "delay_prop": 1.0},
        {"bet_after_avg_delay": False, "delay_prop": 1.5},
    ]),
]

# Models tried by strategy 6 -> name in strategy_6_results.csv
STRATEGY_6_MODELS = {"logistic_regression": "lr", "xgboost": "xgb"}

STRATEGY_6_THRESHOLDS = [0.5, 0.53, 0.55, 0.6, 0.65]

# What strategy_6_results.csv compares, line by line. The first one is the reference without a
# model: every probability is above 0, so it bets on all the starting players
STRATEGY_6_CONFIGS = [{"model_name": "logistic_regression", "threshold": 0}] + [
    {"model_name": model_name, "threshold": threshold}
    for model_name in STRATEGY_6_MODELS
    for threshold in STRATEGY_6_THRESHOLDS
]

# Probability from which a rule of baselines.csv predicts a goal: the break-even point of a bet
# at odds of 2.0. Only one on purpose: the best of several would be chosen on the test set.
BASELINES_THRESHOLD = 0.5

# Strategies that were run: {name of the line in results/: (its bets, its gains by day)}
StrategyRuns = dict[str, tuple[pd.DataFrame, pd.DataFrame]]


def name_strategy_6(model_name: str, threshold: float) -> str:
    if threshold == 0:
        return "strategy_6_noML"

    return f"strategy_6_{STRATEGY_6_MODELS[model_name]}_{threshold}"


def run_strategies_1_5(
    df_matches: pd.DataFrame, df_matches_goals: pd.DataFrame, df_delay_score: pd.DataFrame
) -> StrategyRuns:
    """
    Run the different strategies and parameters choices (no ML), on the matches played from
    TEST_START on, like strategy 6.

    df_delay_score: one row per player, from compute_delay_stats. It chooses the players and gives
        their average delay, so it must stop before TEST_START: otherwise the bets would be placed
        on players already known to have scored.
    """

    tables = {"matches": df_matches.rename(columns={"id": "match_id"}), "matches_goals": df_matches_goals}
    # Nobody has lost a bet yet on that day. The wait before each match was computed earlier, over
    # all the previous matches: it is not cut
    tables = {name: df[df["date"] >= TEST_START] for name, df in tables.items()}

    runs = {}
    for strategy, table, params_to_try in STRATEGIES_1_5:
        for rank, params in enumerate(params_to_try, start=1):
            name = f"{strategy.__name__}_{rank}" if params else strategy.__name__
            runs[name] = strategy(tables[table], df_delay_score, **params)

    return runs


def run_strategy_6(df_features_with_ids: pd.DataFrame, best_params: dict) -> StrategyRuns:
    """
    Run the different parameters choices for strategy 6 (ML).

    best_params: dict, {model name: hyperparameters}, with every model of STRATEGY_6_MODELS.
    """

    return {
        name_strategy_6(**config): strategy_6(
            df_features_with_ids, params=best_params[config["model_name"]], **config
        )
        for config in STRATEGY_6_CONFIGS
    }


def create_results_dataset(runs: StrategyRuns) -> pd.DataFrame:
    """
    Create a dataset with the results of strategies 1 to 5, one line per run.
    """

    return pd.DataFrame([{"strategy": name, **compute_kpis(df, df_days)} for name, (df, df_days) in runs.items()])


def create_results_dataset_for_ml_strat(runs: StrategyRuns) -> pd.DataFrame:
    """
    Create a dataset with the results of strategy 6 (ML), one line per run.
    """

    return pd.DataFrame([
        {"strategy": name, **compute_kpis_for_ml_strat(df, df_days)} for name, (df, df_days) in runs.items()
    ])


def create_risk_dataset(runs: StrategyRuns) -> pd.DataFrame:
    """
    Create a dataset with the price and the capital that each strategy needs, one line per run.
    """

    return pd.DataFrame([{"strategy": name, **risk_kpis(df)} for name, (df, _) in runs.items()])


def create_odds_sensitivity_dataset(runs: StrategyRuns) -> pd.DataFrame:
    """
    Create a dataset with the final gain of each strategy at each odds of ODDS_GRID, one line per
    run and odds.

    break_even_win_rate: share of winning bets from which a bet at these odds makes money on
    average. For a model, this is the precision it must reach.
    """

    return pd.DataFrame([
        {
            "strategy": name,
            "odds": odds,
            "break_even_win_rate": 1 / odds,
            "final_gain": round(final_gain_at_odds(df, odds), 2),  # 2.8 and not 2.8000000000000114
        }
        for name, (df, _) in runs.items()
        for odds in ODDS_GRID
    ])


def evaluate_rule(df: pd.DataFrame, y_pred: pd.Series | np.ndarray) -> dict:
    """
    Judge a rule that predicts, for each row of df, if the player scores (1) or not (0):
    - accuracy: share of right predictions, on all the rows;
    - bets: fixed stake on the starting players for whom it predicts 1.

    Both rates come with their 95% interval. A rule that never bets has no rate (NaN), rather
    than a rate of 0.
    """

    nb_rows = len(df)
    nb_right = (df["scored"] == y_pred).sum()
    accuracy_low, accuracy_high = wilson_interval(nb_right, nb_rows)

    bets = run_martingale(df, (df["starting"] == 1) & (y_pred == 1), max_doublings=0)
    nb_bets = (bets["stake"] > 0).sum()
    nb_wins = (bets["gain"] > 0).sum()
    win_rate_low, win_rate_high = wilson_interval(nb_wins, nb_bets)

    return {
        "nb_rows": nb_rows,
        "accuracy": nb_right / nb_rows,
        "accuracy_low": accuracy_low,
        "accuracy_high": accuracy_high,
        "nb_bets": nb_bets,
        "prop_winning_bets": nb_wins / nb_bets if nb_bets > 0 else np.nan,
        "prop_winning_bets_low": win_rate_low,
        "prop_winning_bets_high": win_rate_high,
        "final_gain": bets["gain"].sum(),
    }


def create_baselines_dataset(df_features_with_ids: pd.DataFrame, best_params: dict) -> pd.DataFrame:
    """
    Compare the models of strategy 6 with rules that need no model, on two sets of matches:
    - test_period: those strategy 6 bets on, after the matches used for training;
    - 5_folds: all those of the reliable players. The models have seen other matches of the same
      players in training (seen_players) or none (unseen_players).

    best_params: dict, {model name: hyperparameters}, with every model of STRATEGY_6_MODELS.
    """

    X_train, X_test, y_train, y_test = split_evaluation_window(df_features_with_ids)

    predictions = {
        "all_starters": X_test["starting"],
        "majority_class": predict_majority_class(y_train, X_test),
        "player_rate": predict_player_rate(X_train, y_train, X_test) >= BASELINES_THRESHOLD,
    }
    for model_name in STRATEGY_6_MODELS:
        _, y_proba = train_and_predict(
            X_train.drop(columns=ID_COLUMNS), y_train, X_test.drop(columns=ID_COLUMNS),
            model_name, best_params[model_name],
        )
        predictions[model_name] = y_proba >= BASELINES_THRESHOLD

    df_test = X_test.assign(scored=y_test)
    results = [
        {"evaluated_on": "test_period", "rule": rule, **evaluate_rule(df_test, y_pred)}
        for rule, y_pred in predictions.items()
    ]

    df_reliable = filter_players_by_reliability(df_features_with_ids)
    X = df_reliable.drop(columns=[*ID_COLUMNS, "scored"])

    predictions = {"all_starters": df_reliable["starting"]}
    for model_name in STRATEGY_6_MODELS:
        for players, unseen_players in [("seen_players", False), ("unseen_players", True)]:
            y_proba = predict_out_of_fold(
                X, df_reliable["scored"], df_reliable["player_id"],
                model_name, best_params[model_name], unseen_players,
            )
            predictions[f"{model_name}_{players}"] = y_proba >= BASELINES_THRESHOLD

    results += [
        {"evaluated_on": "5_folds", "rule": rule, **evaluate_rule(df_reliable, y_pred)}
        for rule, y_pred in predictions.items()
    ]

    return pd.DataFrame(results)
