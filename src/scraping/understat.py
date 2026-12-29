import os
import random
import time
import pandas as pd
from understatapi import UnderstatClient
from understatapi.exceptions import InvalidMatch
from src.processing.team_metrics import calculate_team_metrics_global
from src.core.config import SEASONS, LAST_3_SEASONS, LEAGUES, YEAR, RAW_DATA_DIR, DICTS_DIR
from src.core.io import load_dict_json, save_dict_json
from src.core.logger import logger


def get_league_players(league, season):
    """
    Get player data for a specific league and season.
    """

    understat = UnderstatClient()

    league_data = understat.league(league=league)

    players = league_data.get_player_data(season=season)

    return pd.DataFrame(players)


def get_player_matches(player_id):
    """
    Get match data for a specific player.
    """

    understat = UnderstatClient()

    player = understat.player(player=player_id)

    matches = player.get_match_data()

    return pd.DataFrame(matches)


def get_player_shots(player_id):
    """
    Get shot data for a specific player.
    """

    understat = UnderstatClient()

    player = understat.player(player=player_id)

    shots = player.get_shot_data()

    return pd.DataFrame(shots)


def get_player_seasons(player_id):
    """
    Get season data for a specific player.
    """

    understat = UnderstatClient()

    player = understat.player(player=str(player_id))

    seasons = player.get_season_data()['season']

    return seasons


def get_match_data(match_id):
    """
    Get detailed match data for a specific match.
    """

    understat = UnderstatClient()

    match = understat.match(match=str(match_id))

    match_data = match.get_match_info()

    return pd.DataFrame([match_data])


def get_league_matches(league, season):
    """
    Get match data for a specific league and season.
    """

    understat = UnderstatClient()

    league_data = understat.league(league=league)

    matches = league_data.get_match_data(season=season)

    return pd.DataFrame(matches)


def get_team_matches(team_name, season):
    """
    Get match data for a specific team and season.
    """

    understat = UnderstatClient()

    team = understat.team(team=team_name)

    matches = team.get_match_data(season=season)

    return pd.DataFrame(matches)


def create_all_players_dataset():
    """
    Create a dataset containing all players from all leagues and seasons.
    """

    all_data = []
    for league in LEAGUES:
        for season in SEASONS:
            df = get_league_players(league, season)
            df["season"]=season
            df["league"]=league
            all_data.append(df)
        
    final_df = pd.concat(all_data)
    final_df.to_csv(f"{RAW_DATA_DIR}/all_players_data.csv", index=False)


def create_top_n_european_scorers_dataset(top_n=50, nb_seasons=3):
    """
    Create a dataset of the top N European scorers over the last M seasons.
    """

    df = pd.read_csv(f"{RAW_DATA_DIR}/all_players_data.csv")
    df_last_seasons = df[df["season"] >= (YEAR - nb_seasons)]
    df_last_seasons = df_last_seasons.sort_values("season")

    grouped = df_last_seasons.groupby(["id", "player_name"]).agg(
        goals=("goals", "sum"),
        assists=("assists", "sum"),
        matches=("games", "sum"),
        minutes=("time", "sum"),
        team=("team_title", "last")   # last club
    ).reset_index()

    grouped = grouped.sort_values(
        ["goals", "assists"],
        ascending=[False, False]
    ).head(top_n).reset_index(drop=True)

    grouped["rank"] = range(1, len(grouped) + 1)
    grouped["min/goal"] = grouped["minutes"] / grouped["goals"]

    return grouped


def create_players_goals_dataset(df_players, nb_seasons):
    """
    Create a dataset of all goals scored by the players in the provided DataFrame over the last M seasons.
    """

    # ids in string format
    ids = [str(pid) for pid in df_players["id"].tolist()]

    goals_data = []
    for player_id in ids:
        df_shots = get_player_shots(player_id)
        df_shots = df_shots[df_shots["season"].astype(int) >= (YEAR - nb_seasons)]
        goals = df_shots[df_shots["result"] == "Goal"]
        goals_data.append(goals)
    
    final_df = pd.concat(goals_data)

    final_df.to_csv(f"{RAW_DATA_DIR}/goals_top{len(df_players)}_last3seasons.csv", index=False)
    
    return final_df


def create_players_matches_dataset(df_players, nb_seasons):
    """
    Create a dataset of all matches played by the players in the provided DataFrame over the last M seasons.
    """

    # ids in string format
    ids = [str(pid) for pid in df_players["id"].tolist()]

    matches_data = []
    for player_id in ids:
        df_matches = get_player_matches(player_id)
        df_matches = df_matches[df_matches["season"].astype(int) >= (YEAR - nb_seasons)]
        df_matches["player_id"] = player_id
        matches_data.append(df_matches)
    
    final_df = pd.concat(matches_data)

    final_df.to_csv(f"{RAW_DATA_DIR}/matches_top{len(df_players)}_last3seasons.csv", index=False)

    return final_df


def update_raw_data():
    """
    Update all raw datasets by scraping Understat.
    """

    create_all_players_dataset()

    top_scorers_df = create_top_n_european_scorers_dataset(top_n=50, nb_seasons=4)

    goals_df = create_players_goals_dataset(top_scorers_df, nb_seasons=4)

    matches_df = create_players_matches_dataset(top_scorers_df, nb_seasons=4)


def create_matches_info_dataset(league, season):
    """
    Create a dataset containing detailed information about all matches in a specific league and season.
    """

    df_league_matches = get_league_matches(league, season)
    df_league_matches = df_league_matches[df_league_matches['isResult'] == True]
    match_ids = df_league_matches['id'].tolist()
    match_data_list = []
    for match_id in match_ids:
        match_data = get_match_data(match_id)
        match_data_list.append(match_data)
    df_match_info = pd.concat(match_data_list, ignore_index=True)

    return df_match_info


def create_matches_info_dataset_with_retries(league, season, retries=3):
    """
    create_matches_info_dataset with retries to handle potential rate limits or temporary issues with the Understat API.
    """

    for attempt in range(retries):
        try:
            return create_matches_info_dataset(league, season)

        except InvalidMatch as e:
            logger.warning(
                f"Fake InvalidMatch error on attempt likely due to rate limit"
                f"Attempt {attempt + 1}/{retries} failed "
                f"for {league} {season}: {e}"
            )
    
        except Exception as e:
            logger.exception(
                f"Unexpected error for "
                f"{league} {season}"
            )
            return None

        sleep_time = random.uniform(2, 5)
        logger.info(f"Sleeping {sleep_time:.2f}s before retry")
        time.sleep(sleep_time)

    raise RuntimeError(
        f"Failed after {retries} retries "
        f"for {league} {season}"
    )


def update_match_league_mapping(df_matches, path=f"{DICTS_DIR}/match_league_map.json"):
    """
    Update the match_league_map dictionary based on the current matches data.
    """

    # Load existing dictionary or create a new one if it doesn't exist
    if os.path.exists(path):
        match_league_map = load_dict_json("match_league_map")
    else:
        match_league_map = {}

    current_match_ids = set(df_matches["id"].astype(str).unique())
    existing_match_ids = set(match_league_map.keys())

    # Add missing keys
    missing_ids = current_match_ids - existing_match_ids

    dict_league = {
        "EPL": "EPL",
        "La liga": "La_Liga",
        "Bundesliga": "Bundesliga",
        "Serie A": "Serie_A",
        "Ligue 1": "Ligue_1"
    }

    for match_id in missing_ids:

        match_data = get_match_data(match_id)

        if len(match_data) > 0 and "league" in match_data.columns:
            league = match_data["league"].iloc[0]
            match_league_map[match_id] = dict_league.get(league, league)

        else:
            match_league_map[match_id] = None

    # Remove extra keys

    extra_ids = existing_match_ids - current_match_ids

    for match_id in extra_ids:
        del match_league_map[match_id]

    # Save updated dictionary
    save_dict_json(match_league_map, "match_league_map")

    return match_league_map


def create_team_metrics_dataset():
    """
    For each league and season, create a dataset with team metrics for each match and team.
    """

    all_team_metrics = []
    for league in LEAGUES:
        for season in LAST_3_SEASONS:
            logger.info(f"Processing {league} {season}")

            try:
                df = create_matches_info_dataset_with_retries(league, season)

            except RuntimeError as e:
                logger.error(str(e))

            if df is None: 
                logger.warning( f"Skipping {league} {season} due to an unexpected error" )
                continue

            df_team_metrics = calculate_team_metrics_global(df)
            all_team_metrics.append(df_team_metrics)

    df_all_team_metrics = pd.concat(all_team_metrics, ignore_index=True)

    return df_all_team_metrics
