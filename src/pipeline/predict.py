import pandas as pd

from src.core.config import (
    ID_COLUMNS, PROCESSED_DATA_DIR,
    CLEAN_FEATURES_FILE, MATCHES_GOALS_FILE, DELAY_SCORE_FILE, TEAM_ID_MAPPING_JSON, TEAM_METRICS_JSON,
)
from src.core.io import load_best_params, load_dict_json
from src.core.logger import get_logger
from src.ml.models import train_and_predict
from src.ml.split import filter_players_by_reliability
from src.processing.features import add_delay_features
from src.processing.inference import load_new_data, prepare_new_data_for_prediction
from src.scraping.understat import get_team_matches

logger = get_logger(__name__)


def predict_next_match(player_id, model_name, starting):
    """
    Predict whether a player will score in their next match, and log the result.
    Needs the network: the next match is read from Understat. Writes nothing.

    starting: bool, whether the player is in the announced starting lineup of that match.
    """

    # Loaded first, to fail before any training or HTTP call if they are missing
    params = load_best_params([model_name])[model_name]

    # Statistics over every match played so far: here, the match to predict is not one of them
    df_delay_score = pd.read_csv(f"{PROCESSED_DATA_DIR}/{DELAY_SCORE_FILE}")

    df_features = add_delay_features(pd.read_csv(f"{PROCESSED_DATA_DIR}/{CLEAN_FEATURES_FILE}"), df_delay_score)
    df_train = filter_players_by_reliability(df_features)
    X_train, y_train = df_train.drop(columns=[*ID_COLUMNS, "scored"]), df_train["scored"]

    df_matches_goals = pd.read_csv(f"{PROCESSED_DATA_DIR}/{MATCHES_GOALS_FILE}")
    team_mapping = load_dict_json(TEAM_ID_MAPPING_JSON)
    team_metrics = load_dict_json(TEAM_METRICS_JSON)

    new_data = load_new_data(
        player_id, starting, df_matches_goals, team_mapping, team_metrics, match_provider=get_team_matches,
    )
    new_X = prepare_new_data_for_prediction(add_delay_features(new_data, df_delay_score))

    y_pred, y_proba = train_and_predict(X_train, y_train, new_X, model_name, params)

    logger.info("Prediction: %s", y_pred)
    logger.info("Probability: %s", y_proba)
