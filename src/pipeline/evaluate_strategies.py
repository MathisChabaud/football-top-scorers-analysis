import pandas as pd

from src.betting.strategies import create_results_dataset, create_results_dataset_for_ml_strat
from src.core.config import (
    PROCESSED_DATA_DIR, RAW_DATA_DIR, RESULTS_DIR,
    MATCHES_FILE, MATCHES_GOALS_FILE, DELAY_SCORE_FILE, STRATEGY_1_5_FILE, STRATEGY_6_FILE,
    TEAM_ID_MAPPING_JSON, TEAM_METRICS_JSON,
)
from src.core.io import load_best_params, load_dict_json
from src.processing.features import create_features_dataset, prepare_data_for_ml


def evaluate_strategies():
    """
    Backtest strategies 1 to 6.
    Writes strategy_1_5_results.csv and strategy_6_results.csv to RESULTS_DIR.
    """

    # Loaded first, to fail before any backtest if they are missing
    best_params = load_best_params(["logistic_regression", "xgboost"])

    df_matches = pd.read_csv(f"{RAW_DATA_DIR}/{MATCHES_FILE}")
    df_matches_goals = pd.read_csv(f"{PROCESSED_DATA_DIR}/{MATCHES_GOALS_FILE}")
    df_delay_score = pd.read_csv(f"{PROCESSED_DATA_DIR}/{DELAY_SCORE_FILE}")
    team_mapping = load_dict_json(TEAM_ID_MAPPING_JSON)
    team_metrics = load_dict_json(TEAM_METRICS_JSON)

    df_results = create_results_dataset(df_matches, df_matches_goals, df_delay_score)
    df_results.to_csv(f"{RESULTS_DIR}/{STRATEGY_1_5_FILE}", index=False)

    # clean_features_dataset.csv has no ids, and strategy 6 needs the match dates
    df_features = create_features_dataset(df_matches_goals, df_delay_score, team_mapping, team_metrics)
    df_features_with_ids = prepare_data_for_ml(df_features, skip_ids=False)

    df_results_ml = create_results_dataset_for_ml_strat(df_features_with_ids, best_params)
    df_results_ml.to_csv(f"{RESULTS_DIR}/{STRATEGY_6_FILE}", index=False)
