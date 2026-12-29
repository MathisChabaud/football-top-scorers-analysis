import pandas as pd

from src.betting.kpis import compute_kpis, compute_kpis_for_ml_strat
from src.betting.strategies import strategy_1, strategy_2, strategy_3, strategy_4, strategy_5, strategy_6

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


def name_strategy_6(model_name: str, threshold: float) -> str:
    if threshold == 0:
        return "strategy_6_noML"

    return f"strategy_6_{STRATEGY_6_MODELS[model_name]}_{threshold}"


def create_results_dataset(
    df_matches: pd.DataFrame, df_matches_goals: pd.DataFrame, df_delay_score: pd.DataFrame
) -> pd.DataFrame:
    """
    Create a dataset with the results of the different strategies and parameters choices (no ML).
    """

    tables = {"matches": df_matches.rename(columns={"id": "match_id"}), "matches_goals": df_matches_goals}

    results = []
    for strategy, table, params_to_try in STRATEGIES_1_5:
        for rank, params in enumerate(params_to_try, start=1):
            df, df_days = strategy(tables[table], df_delay_score, **params)
            name = f"{strategy.__name__}_{rank}" if params else strategy.__name__
            results.append({"strategy": name, **compute_kpis(df, df_days)})

    return pd.DataFrame(results)


def create_results_dataset_for_ml_strat(df_features_with_ids: pd.DataFrame, best_params: dict) -> pd.DataFrame:
    """
    Create a dataset with the results of the different parameters choices for strategy 6 (ML).

    best_params: dict, {model name: hyperparameters}, with every model of STRATEGY_6_MODELS.
    """

    results = []
    for config in STRATEGY_6_CONFIGS:
        df, df_days = strategy_6(df_features_with_ids, params=best_params[config["model_name"]], **config)
        results.append({"strategy": name_strategy_6(**config), **compute_kpis_for_ml_strat(df, df_days)})

    return pd.DataFrame(results)
