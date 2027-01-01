import pandas as pd

from src.core.config import (
    PROCESSED_DATA_DIR, RESULTS_DIR, TEST_START,
    CLEAN_FEATURES_FILE, MATCHES_GOALS_FILE, BEST_PARAMS_JSON, MODEL_RESULTS_JSON,
)
from src.core.io import save_dict_json
from src.ml.evaluation import models_evaluation
from src.pipeline.provenance import save_run, start_run
from src.processing.delay import compute_delay_stats
from src.processing.features import add_delay_features


def evaluate_models():
    """
    Tune and evaluate the three models on the clean features dataset.
    Writes best_ml_params.json and model_evaluation_results.json to RESULTS_DIR, and their
    provenance.
    """

    run = start_run([PROCESSED_DATA_DIR / CLEAN_FEATURES_FILE, PROCESSED_DATA_DIR / MATCHES_GOALS_FILE])

    df_features = pd.read_csv(f"{PROCESSED_DATA_DIR}/{CLEAN_FEATURES_FILE}")
    df_matches_goals = pd.read_csv(f"{PROCESSED_DATA_DIR}/{MATCHES_GOALS_FILE}")

    # Who is reliable, and how long they usually wait, is decided on the eve of the test
    delay_stats = compute_delay_stats(df_matches_goals, up_to_date=TEST_START)
    df_features = add_delay_features(df_features, delay_stats)

    results, best_params = models_evaluation(df_features)

    save_dict_json(best_params, BEST_PARAMS_JSON, directory=RESULTS_DIR)
    save_dict_json(results, MODEL_RESULTS_JSON, directory=RESULTS_DIR)

    outputs = [RESULTS_DIR / f"{name}.json" for name in (BEST_PARAMS_JSON, MODEL_RESULTS_JSON)]
    save_run("evaluate_models", run, outputs, RESULTS_DIR)
