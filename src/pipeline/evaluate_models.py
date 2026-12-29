import pandas as pd

from src.core.config import PROCESSED_DATA_DIR, RESULTS_DIR
from src.core.io import save_dict_json
from src.ml.evaluation import models_evaluation


def evaluate_models():
    """
    Tune and evaluate the three models on the clean features dataset.
    Writes best_ml_params.json and model_evaluation_results.json to RESULTS_DIR.
    """

    df_features = pd.read_csv(f"{PROCESSED_DATA_DIR}/clean_features_dataset.csv")

    results, best_params = models_evaluation(df_features)

    save_dict_json(best_params, "best_ml_params", directory=RESULTS_DIR)
    save_dict_json(results, "model_evaluation_results", directory=RESULTS_DIR)
