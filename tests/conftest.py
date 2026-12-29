"""
Hand-made data shared by the unit tests: 3 players, 10 matches, 11 player-match rows.

Small enough to compute every expected value with a pencil. Player 1 has the cases that
matter: a match without a goal (102), two goals in one match (103), coming off the bench (104).
"""

import pandas as pd
import pytest

from src.processing.matches_goals import create_matches_goals_dataset


@pytest.fixture
def df_matches():
    """One row per player and match, like matches_top50_last3seasons.csv."""

    columns = ["id", "date", "player_id", "position", "time", "goals", "xG", "h_team", "a_team"]
    df = pd.DataFrame([
        (101, "2024-08-10", 1, "FW", 90, 1, 0.5, "Reds", "Blues"),
        (102, "2024-08-17", 1, "FW", 90, 0, 0.25, "Greys", "Reds"),
        (103, "2024-08-24", 1, "FW", 90, 2, 1.5, "Reds", "Greys"),
        (104, "2024-08-31", 1, "Sub", 30, 1, 0.75, "Blues", "Reds"),
        (105, "2024-09-14", 1, "FW", 90, 0, 0.125, "Reds", "Greys"),
        (101, "2024-08-10", 2, "FW", 60, 0, 0.25, "Reds", "Blues"),
        (202, "2024-08-18", 2, "FW", 90, 1, 0.5, "Blues", "Greys"),
        (203, "2024-08-25", 2, "FW", 45, 0, 0.0, "Greys", "Blues"),
        (301, "2024-08-12", 3, "FW", 90, 1, 0.5, "Greens", "Whites"),
        (302, "2024-08-19", 3, "FW", 90, 1, 0.5, "Whites", "Greens"),
        (303, "2024-08-26", 3, "FW", 90, 0, 0.25, "Greens", "Whites"),
    ], columns=columns)
    df["season"] = 2024

    return df


@pytest.fixture
def df_goals():
    """One row per goal, like goals_top50_last3seasons.csv."""

    columns = ["match_id", "player_id", "player", "minute", "h_a", "situation"]

    return pd.DataFrame([
        (101, 1, "Player 1", 30, "h", "OpenPlay"),
        (103, 1, "Player 1", 20, "h", "OpenPlay"),
        (103, 1, "Player 1", 70, "h", "Penalty"),
        (104, 1, "Player 1", 80, "a", "OpenPlay"),
        (202, 2, "Player 2", 94, "h", "OpenPlay"),
        (301, 3, "Player 3", 45, "h", "OpenPlay"),
        (302, 3, "Player 3", 45, "a", "OpenPlay"),
    ], columns=columns)


@pytest.fixture
def df_players():
    """One row per player and season, like all_players_data.csv."""

    return pd.DataFrame([
        (1, 2024, "Reds", "EPL"),
        (2, 2024, "Blues", "EPL"),
        (3, 2024, "Greens", "La_Liga"),
    ], columns=["id", "season", "team_title", "league"])


@pytest.fixture
def match_league_map():
    epl = {str(match_id): "EPL" for match_id in (101, 102, 103, 104, 105, 202, 203)}
    la_liga = {str(match_id): "La_Liga" for match_id in (301, 302, 303)}

    return {**epl, **la_liga}


@pytest.fixture
def df_matches_goals(df_matches, df_goals, df_players, match_league_map):
    return create_matches_goals_dataset(df_matches, df_goals, df_players, match_league_map)


@pytest.fixture
def df_delay_score():
    """Delay statistics chosen freely: the feature builder only looks them up."""

    return pd.DataFrame({
        "player_id": [1, 2, 3],
        "avg_delay": [100.0, 200.0, 150.0],
        "std_delay": [50.0, 100.0, 75.0],
        "reliability_score": [0.9, 0.5, 0.8],
    })


@pytest.fixture
def team_mapping():
    return {"Reds": "1", "Blues": "2", "Greys": "3", "Greens": "4", "Whites": "5"}


@pytest.fixture
def team_metrics(df_matches, team_mapping):
    """Metrics before each match, keyed by "matchid_teamid". Same values for every team."""

    metrics = {
        "total_matches_before_match": 2,
        "total_goals_scored_before_match": 3,
        "total_goals_conceded_before_match": 1,
        "total_xg_before_match": 2.5,
        "total_xga_before_match": 1.5,
        "clean_sheet_rate_before_match": 0.5,
        "pts_before_match": 4,
    }

    all_metrics = {}
    for match in df_matches.itertuples():
        home, away = team_mapping[match.h_team], team_mapping[match.a_team]
        all_metrics[f"{match.id}_{home}"] = {**metrics, "opponent_id": away}
        all_metrics[f"{match.id}_{away}"] = {**metrics, "opponent_id": home}

    return all_metrics
