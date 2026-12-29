import pandas as pd
import numpy as np
from src.scraping.understat import get_team_matches
from src.processing.features import create_features_dataset
from src.core.config import (
    PROCESSED_DATA_DIR, LAST_3_SEASONS, MIN_PER_GOAL_FALLBACK,
    MATCHES_GOALS_FILE, DELAY_SCORE_FILE, TEAM_ID_MAPPING_JSON, TEAM_METRICS_JSON,
)
from src.core.io import load_dict_json
from src.core.logger import get_logger

logger = get_logger(__name__)


def load_new_data(player_id):
    """
    Prepare and load features for the next match of a given player.
    """

    # load all necessary data
    df_matches_goals = pd.read_csv(f"{PROCESSED_DATA_DIR}/{MATCHES_GOALS_FILE}")
    df_delay_score = pd.read_csv(f"{PROCESSED_DATA_DIR}/{DELAY_SCORE_FILE}")
    team_mapping = load_dict_json(TEAM_ID_MAPPING_JSON)
    team_metrics = load_dict_json(TEAM_METRICS_JSON)
    df_features = create_features_dataset(df_matches_goals, df_delay_score, team_mapping, team_metrics)

    # Player data
    player_matches = df_matches_goals[df_matches_goals["player_id"] == player_id].sort_values("date").copy()
    last_player_row = player_matches.iloc[-1]
    player_team = last_player_row["player_team"]

    # Next match
    team_matches = get_team_matches(player_team, LAST_3_SEASONS[0])
    
    try:
        next_match = team_matches[team_matches["isResult"] == False].sort_values("datetime").iloc[0]
    except IndexError:
        logger.warning("No upcoming match found for player %d", player_id)
        return None
    
    is_home = next_match["side"] == "h"
    player_team_id = (next_match["h"]["id"] if is_home else next_match["a"]["id"])
    opponent = next_match["a"] if is_home else next_match["h"]
    opponent_name = opponent["title"]
    opponent_id = opponent["id"]

    # Last completed matches

    def get_last_match(team_name, before_date):
        matches = get_team_matches(team_name, LAST_3_SEASONS[0])
        match_id = (matches[matches["datetime"] < before_date].iloc[-1]["id"])
        return matches[matches["id"] == match_id].iloc[0]

    last_team_match = get_last_match(player_team, next_match["datetime"])

    last_opponent_match = get_last_match(opponent_name, next_match["datetime"])

    # Metrics helpers

    def get_metrics(match_id, team_id):
        key = f"{match_id}_{team_id}"
        return team_metrics.get(key, {})

    team_metrics_before = get_metrics(last_team_match["id"], player_team_id)

    opponent_metrics_before = get_metrics(last_opponent_match["id"], opponent_id)

    # Utility helpers

    def points_from_result(result):
        return 3 if result == "w" else 1 if result == "d" else 0

    def side_key(side):
        return "h" if side == "h" else "a"

    def opponent_side_key(side):
        return "a" if side == "h" else "h"

    # Last 3 matches stats
    last_3 = player_matches.groupby("match_id").last().sort_values("date").tail(3)

    # Base row
    new_data = df_features[df_features["player_id"] == player_id].sort_values("date").iloc[-1:].copy()
    
    # Update features
    new_data["match_id"] = next_match["id"]
    new_data["date"] = next_match["datetime"]
    new_data["h_a"] = next_match["side"]
    new_data["minutes_since_last_goal_before_match"] = player_matches["minutes_since_last_goal"].iloc[-1]
    new_data["delay_score"] = df_delay_score.loc[df_delay_score["player_id"] == player_id, "delay_score"].iloc[0]
    new_data["time_last_3_matches"] = float(last_3["time"].sum())
    new_data["goals_last_3_matches"] = float(last_3["goals"].sum())
    new_data["xG_last_3_matches"] = last_3["xG"].sum()

    side = side_key(last_team_match["side"])
    new_data["total_team_matches_before_match"] = team_metrics_before.get("total_matches_before_match", 0) + 1
    new_data["team_pts_before_match"] = team_metrics_before.get("pts_before_match", 0) + points_from_result(last_team_match["result"])
    new_data["total_team_goals_scored_before_match"] = team_metrics_before.get("total_goals_scored_before_match", 0) + int(last_team_match["goals"][side])
    new_data["total_team_xg_before_match"] = team_metrics_before.get("total_xg_before_match", 0) + float(last_team_match["xG"][side])

    opp_side = opponent_side_key(last_opponent_match["side"])
    new_data["total_opponent_matches_before_match"] = opponent_metrics_before.get("total_matches_before_match", 0) + 1
    new_data["opponent_pts_before_match"] = opponent_metrics_before.get("pts_before_match", 0) + points_from_result(last_opponent_match["result"])
    new_data["total_opponent_goals_conceded_before_match"] = opponent_metrics_before.get("total_goals_conceded_before_match", 0) + int(last_opponent_match["goals"][opp_side])
    new_data["total_opponent_xga_before_match"] = opponent_metrics_before.get("total_xga_before_match", 0) + float(last_opponent_match["xG"][opp_side])
    

    conceded_clean_sheet = int(last_opponent_match["goals"][opp_side]) == 0
    prev_matches = opponent_metrics_before.get("total_matches_before_match", 0)
    prev_rate = opponent_metrics_before.get("clean_sheet_rate_before_match", 0)
    new_data["opponent_clean_sheet_rate_before_match"] = (prev_rate * prev_matches + conceded_clean_sheet) / new_data["total_opponent_matches_before_match"]

    # Final cleanup
    new_data = new_data.drop(columns=["scored"])

    return new_data


def prepare_new_data_for_prediction(new_data, skip_ids=True, save_features=False):
    """
    Prepare the new data for prediction by applying the same feature engineering steps as for the training data.
    """

    # same feature engineering as for training data
    new_data['starting'] = np.where(new_data['position'] == 'Sub', 0, 1)
    new_data['h_a'] = np.where(new_data['h_a']=='h', 1, 0)
    new_data[['league_Bundesliga', 'league_EPL', 'league_La_Liga', 'league_Ligue_1', 'league_Serie_A']] = 0.0
    new_data[f"league_{new_data['league'].values[0]}"] = 1.0
    new_data = new_data.drop(columns=['position','league'])

    # ratios
    new_data['ratio_min_goals_last_3_matches'] = np.where(
        new_data['goals_last_3_matches'] > 0,
        new_data['time_last_3_matches'] / new_data['goals_last_3_matches'],
        MIN_PER_GOAL_FALLBACK
    )

    new_data['ratio_min_xg_last_3_matches'] = np.where(
        new_data['xG_last_3_matches'] > 0,
        new_data['time_last_3_matches'] / new_data['xG_last_3_matches'],
        MIN_PER_GOAL_FALLBACK
    )

    new_data['ratio_pts_match'] = np.where(
        new_data['total_team_matches_before_match'] > 0,
        new_data['team_pts_before_match'] / new_data['total_team_matches_before_match'],
        0
    )

    new_data['ratio_pts_match_opponent'] = np.where(
        new_data['total_opponent_matches_before_match'] > 0,
        new_data['opponent_pts_before_match'] / new_data['total_opponent_matches_before_match'],
        0
    )

    new_data['ratio_goals_scored'] = np.where(
        new_data['total_team_matches_before_match'] > 0,
        new_data['total_team_goals_scored_before_match'] / new_data['total_team_matches_before_match'],
        0
    )

    new_data['ratio_xG'] = np.where(
        new_data['total_team_matches_before_match'] > 0,
        new_data['total_team_xg_before_match'] / new_data['total_team_matches_before_match'],
        0
    )

    new_data['ratio_goals_conceded_opponent'] = np.where(
        new_data['total_opponent_matches_before_match'] > 0,
        new_data['total_opponent_goals_conceded_before_match'] / new_data['total_opponent_matches_before_match'],
        0
    )

    new_data['ratio_xga_opponent'] = np.where(
        new_data['total_opponent_matches_before_match'] > 0,
        new_data['total_opponent_xga_before_match'] / new_data['total_opponent_matches_before_match'],
        0
    )

    if save_features:
        new_data.to_csv(f"{PROCESSED_DATA_DIR}/new_data.csv", index=False)

    if skip_ids:
        new_data = new_data.drop(columns=['match_id', 'date', 'player_id'])

    return new_data


def load_and_prepare_new_data(player_id):
    """
    Load and prepare the new data for prediction for a given player ID.
    """

    new_data = load_new_data(player_id)
    prepared_data = prepare_new_data_for_prediction(new_data, skip_ids=True, save_features=True)

    return prepared_data
