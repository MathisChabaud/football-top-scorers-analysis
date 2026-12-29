import pandas as pd

from src.core.config import PROCESSED_DATA_DIR, CLEAN_FEATURES_FILE
from src.core.io import load_best_params
from src.core.logger import get_logger
from src.ml.evaluation import filter_players_by_reliability
from src.ml.models import train_and_predict
from src.processing.inference import load_and_prepare_new_data

logger = get_logger(__name__)


def predict_next_match(player_id, model_name):
    """
    Predict whether a player will score in their next match, and log the result.
    Needs the network: the next match is read from Understat.
    """

    # Loaded first, to fail before any training or HTTP call if they are missing
    params = load_best_params([model_name])[model_name]

    df_features = pd.read_csv(f"{PROCESSED_DATA_DIR}/{CLEAN_FEATURES_FILE}")
    df_train = filter_players_by_reliability(df_features)
    X_train, y_train = df_train.drop(columns=["scored"]), df_train["scored"]
    new_X = load_and_prepare_new_data(player_id=player_id)

    y_pred, y_proba = train_and_predict(X_train, y_train, new_X, model_name, params)

    logger.info("Prediction: %s", y_pred)
    logger.info("Probability: %s", y_proba)
