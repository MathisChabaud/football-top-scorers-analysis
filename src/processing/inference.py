from src.processing.features import create_features_dataset, prepare_data_for_ml
from src.core.config import LAST_3_SEASONS


def load_new_data(player_id, starting, df_matches_goals, df_delay_score, team_mapping, team_metrics, match_provider):
    """
    Prepare the features for the next match of a given player, as a single row.
    Raise a ValueError if the player's team has no upcoming match.

    starting: bool, read from the announced lineup. False means a substitute who comes on: the
    training data has no row for a player who stays on the bench.
    team_mapping, team_metrics: the same dicts as in create_features_dataset.
    match_provider: function (team name, season) -> DataFrame, one row per match of the team.
    The real one is get_team_matches, in src/scraping/understat.py; the tests give a fake one.
    """

    df_features = create_features_dataset(df_matches_goals, df_delay_score, team_mapping, team_metrics)

    # Player data
    player_matches = df_matches_goals[df_matches_goals["player_id"] == player_id].sort_values("date").copy()
    last_player_row = player_matches.iloc[-1]
    player_team = last_player_row["player_team"]

    # Next match
    team_matches = match_provider(player_team, LAST_3_SEASONS[0])

    # An empty table has no "isResult" column, so this case is tested first
    if team_matches.empty or team_matches["isResult"].all():
        raise ValueError(
            f"No upcoming match found for {player_team} (player {player_id}) in season {LAST_3_SEASONS[0]}."
        )

    next_match = team_matches[team_matches["isResult"] == False].sort_values("datetime").iloc[0]

    is_home = next_match["side"] == "h"
    player_team_id = (next_match["h"]["id"] if is_home else next_match["a"]["id"])
    opponent = next_match["a"] if is_home else next_match["h"]
    opponent_name = opponent["title"]
    opponent_id = opponent["id"]

    # Last completed matches

    def get_last_match(team_name, before_date):
        matches = match_provider(team_name, LAST_3_SEASONS[0])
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
    # prepare_data_for_ml only looks for "Sub": any other position is a starter
    new_data["position"] = "Starter" if starting else "Sub"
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


def prepare_new_data_for_prediction(new_data, skip_ids=True):
    """
    Prepare the new data for prediction, with the function that prepares the training data: same columns, same order.
    """

    return prepare_data_for_ml(new_data, skip_ids=skip_ids)
