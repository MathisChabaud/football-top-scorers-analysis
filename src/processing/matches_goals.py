import pandas as pd
import numpy as np
from src.core.config import RAW_DATA_DIR, PROCESSED_DATA_DIR
from src.core.io import load_dict_json


def determine_h_a(row):
    """
    Determine if the player is home or away based on the player's team
    """

    # If h_a is already filled, keep it
    if pd.isna(row['h_a']):
        teams = []
        
        # Retrieve the player's team(s) from the "player_team" column (which may contain multiple teams separated by commas)
        if pd.notna(row['player_team']):
            teams = [t.strip() for t in str(row['player_team']).split(',')]
        
        # Check each team
        for team in teams:
            if team == row['h_team']:
                return 'h'
            elif team == row['a_team']:
                return 'a'
    
    return row['h_a']


def create_matches_goals_dataset(save=False):
    """
    Create a dataset combining matches and goals data, with features related to the time between goals.
    """

    # Load data
    df_matches = pd.read_csv(f"{RAW_DATA_DIR}/matches_top50_last3seasons.csv")
    df_goals = pd.read_csv(f"{RAW_DATA_DIR}/goals_top50_last3seasons.csv")
    df_players = pd.read_csv(f"{RAW_DATA_DIR}/all_players_data.csv")
    
    # Keep only relevant columns
    df_matches = df_matches[["id", "season", "player_id", "goals", "xG", "time", "date", "position", "h_team", "a_team"]]
    df_goals = df_goals[["minute", "player_id", "player", "match_id", "h_a", "situation"]]

    # Merge matches and goals : we keep all matches and add goal information when the player scored(left join)
    df_matches_goals = df_matches.merge(df_goals, left_on=["player_id", "id"], right_on=["player_id", "match_id"], how="left")
    df_matches_goals.drop(columns=["match_id"], inplace=True)
    df_matches_goals = df_matches_goals.sort_values(["player_id", "date", "minute"])

    # Create league column
    match_league_map = load_dict_json("match_league_map")
    df_matches_goals['league'] = df_matches_goals['id'].astype(str).map(match_league_map)

    # Create player team column
    player_team_map = df_players[['id', 'season', 'team_title', 'league']].drop_duplicates(
        subset=['id', 'season', 'league']
    ).copy()
    df_matches_goals = df_matches_goals.merge(
        player_team_map[['id', 'season', 'team_title', 'league']],
        left_on=['player_id', 'season', 'league'],
        right_on=['id', 'season', 'league'],
        how='left',
        suffixes=('', '_player')
    )
    df_matches_goals = df_matches_goals.rename(columns={'team_title': 'player_team'})
    if 'id_player' in df_matches_goals.columns:
        df_matches_goals = df_matches_goals.drop(columns=['id_player'])

    # Filling nan

    # "player name"
    df_matches_goals["player"] = df_matches_goals["player_id"].map(df_matches_goals.dropna(subset=["player"]).drop_duplicates(subset=["player_id"]).set_index("player_id")["player"])
    # "h_a"
    mask_h_a_nan = df_matches_goals["h_a"].isna()
    df_matches_goals.loc[mask_h_a_nan, "h_a"] = df_matches_goals.loc[mask_h_a_nan].apply(determine_h_a, axis=1)
    # "situation"
    df_matches_goals["situation"] = df_matches_goals["situation"].fillna("NoGoal")

    # Create features related to time between goals

    # "cumulative_time" : cumulated playing time for each player
    df_unique_matches = df_matches_goals.drop_duplicates(subset=["player_id", "id"]).copy() # we keep only one row per match and player to calculate the cumulative time correctly
    df_unique_matches["cumulative_time"] = df_unique_matches.groupby("player_id")["time"].cumsum()
    df_matches_goals = df_matches_goals.merge(
        df_unique_matches[["player_id", "id", "cumulative_time"]],
        on=["player_id", "id"],
        how="left",
    )
    # "match_duration" : more than 90 minutes if the player scores in the added time
    df_matches_goals["match_duration"] = np.where(
        df_matches_goals["minute"] > 90,
        df_matches_goals["minute"],
        90
    )
    # "start_time" : 0 if the player starts the match, otherwise the time he enters the match
    df_matches_goals["start_time"] = np.where(
        df_matches_goals["position"] == "Sub",
        df_matches_goals["match_duration"] - df_matches_goals["time"],
        0
    )
    # "last_goal_time" : absolute time of the last goal scored by the player
    df_matches_goals["last_goal_time"] = np.where(
        df_matches_goals["minute"].notna(),
        df_matches_goals["cumulative_time"] - df_matches_goals["time"] + (df_matches_goals["minute"]-df_matches_goals["start_time"]),
        np.nan
    )
    df_matches_goals["last_goal_time"] = df_matches_goals.groupby("player_id")["last_goal_time"].ffill()
    # "time_between_goals" : time between the current goal and the previous one (=0 if no goal scored in the match)
    df_matches_goals["time_between_goals"] = df_matches_goals.groupby("player_id")["last_goal_time"].diff()
    # "minutes_since_last_goal" : time between the current moment and the last goal scored by the player
    df_matches_goals["minutes_since_last_goal"] = df_matches_goals["cumulative_time"] - df_matches_goals["last_goal_time"]
    df_matches_goals["minutes_since_last_goal"] = np.where(df_matches_goals["minutes_since_last_goal"] < 0, 0, df_matches_goals["minutes_since_last_goal"])
    # "minutes_since_last_goal_before_match" : time since the last goal scored by the player before the match
    df_matches_goals["minutes_since_last_goal_before_match"] = df_matches_goals.groupby("player_id")["minutes_since_last_goal"].shift(1)
    df_matches_goals["minutes_since_last_goal_before_match"] = df_matches_goals.groupby(
        ["player_id", "id"]
    )["minutes_since_last_goal_before_match"].transform("first")

    # rename and delete columns
    df_matches_goals.rename(columns={"id": "match_id"}, inplace=True)
    df_matches_goals.drop(columns=["match_duration"], inplace=True)

    if save:
        df_matches_goals.to_csv(f"{PROCESSED_DATA_DIR}/matches_goals_top50_last3seasons.csv", index=False)

    return df_matches_goals
