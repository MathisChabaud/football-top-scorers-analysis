from pathlib import Path

import pandas as pd

from src.betting.backtest import (
    STRATEGY_6_MODELS, create_baselines_dataset, create_odds_sensitivity_dataset, create_results_dataset,
    create_results_dataset_for_ml_strat, create_risk_dataset, run_strategies_1_5, run_strategy_6,
)
from src.core.config import (
    DICTS_DIR, PROCESSED_DATA_DIR, RAW_DATA_DIR, RESULTS_DIR,
    MATCHES_FILE, MATCHES_GOALS_FILE, DELAY_SCORE_FILE, STRATEGY_1_5_FILE, STRATEGY_6_FILE, BASELINES_FILE,
    STRATEGY_RISK_FILE, ODDS_SENSITIVITY_FILE, BEST_PARAMS_JSON, TEAM_ID_MAPPING_JSON, TEAM_METRICS_JSON,
)
from src.core.io import load_best_params, load_dict_json
from src.pipeline.provenance import save_run, start_run
from src.processing.features import create_features_dataset, prepare_data_for_ml


def evaluate_strategies(processed_dir: Path = PROCESSED_DATA_DIR, results_dir: Path = RESULTS_DIR) -> None:
    """
    Backtest strategies 1 to 6 on the datasets of processed_dir, measure the price and the
    capital they need, and compare the models of strategy 6 with simple baselines.
    Writes strategy_1_5_results.csv, strategy_6_results.csv, strategy_risk.csv,
    odds_sensitivity.csv and baselines.csv to results_dir, and their provenance. The tuned
    hyperparameters always come from RESULTS_DIR.
    """

    # Loaded first, to fail before any backtest if they are missing
    best_params = load_best_params(list(STRATEGY_6_MODELS))

    # The hyperparameters, and every file read below
    run = start_run([
        RESULTS_DIR / f"{BEST_PARAMS_JSON}.json",
        RAW_DATA_DIR / MATCHES_FILE,
        processed_dir / MATCHES_GOALS_FILE,
        processed_dir / DELAY_SCORE_FILE,
        DICTS_DIR / f"{TEAM_ID_MAPPING_JSON}.json",
        DICTS_DIR / f"{TEAM_METRICS_JSON}.json",
    ])

    df_matches = pd.read_csv(f"{RAW_DATA_DIR}/{MATCHES_FILE}")
    df_matches_goals = pd.read_csv(f"{processed_dir}/{MATCHES_GOALS_FILE}")
    df_delay_score = pd.read_csv(f"{processed_dir}/{DELAY_SCORE_FILE}")
    team_mapping = load_dict_json(TEAM_ID_MAPPING_JSON)
    team_metrics = load_dict_json(TEAM_METRICS_JSON)

    runs = run_strategies_1_5(df_matches, df_matches_goals, df_delay_score)
    df_results = create_results_dataset(runs)
    df_results.to_csv(f"{results_dir}/{STRATEGY_1_5_FILE}", index=False)

    # clean_features_dataset.csv has no ids, and strategy 6 needs the match dates
    df_features = create_features_dataset(df_matches_goals, df_delay_score, team_mapping, team_metrics)
    df_features_with_ids = prepare_data_for_ml(df_features, skip_ids=False)

    runs_ml = run_strategy_6(df_features_with_ids, best_params)
    df_results_ml = create_results_dataset_for_ml_strat(runs_ml)
    df_results_ml.to_csv(f"{results_dir}/{STRATEGY_6_FILE}", index=False)

    all_runs = {**runs, **runs_ml}
    create_risk_dataset(all_runs).to_csv(f"{results_dir}/{STRATEGY_RISK_FILE}", index=False)
    create_odds_sensitivity_dataset(all_runs).to_csv(f"{results_dir}/{ODDS_SENSITIVITY_FILE}", index=False)

    df_baselines = create_baselines_dataset(df_features_with_ids, best_params)
    df_baselines.to_csv(f"{results_dir}/{BASELINES_FILE}", index=False)

    outputs = [STRATEGY_1_5_FILE, STRATEGY_6_FILE, STRATEGY_RISK_FILE, ODDS_SENSITIVITY_FILE, BASELINES_FILE]
    save_run("evaluate_strategies", run, [results_dir / name for name in outputs], results_dir)
