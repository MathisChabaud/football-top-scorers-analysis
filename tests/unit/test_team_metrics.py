"""
Team form before a match: shifted by one match, and back to zero at the start of a season.

The offline rebuild never runs this code, since its output comes from the scraper. These
tests are its only protection.
"""

import pandas as pd
import pytest

from src.processing.team_metrics import calculate_team_metrics_global, create_team_features_before_match


def season_matches(season, scores):
    """Matches of team 1, always at home against team 2. scores: [(date, goals for, goals against)]."""

    return pd.DataFrame([
        {
            "id": f"{season}-{position}", "date": date, "league": "EPL", "season": season,
            "h": "1", "a": "2", "team_h": "Reds", "team_a": "Blues",
            "h_goals": goals_for, "a_goals": goals_against, "h_xg": goals_for / 2, "a_xg": goals_against / 2,
        }
        for position, (date, goals_for, goals_against) in enumerate(scores, start=1)
    ])


@pytest.fixture
def reds_before_match():
    # One call per season, then a concat: what create_team_metrics_dataset does
    seasons = [
        season_matches("2023", [("2023-08-12", 2, 0), ("2023-08-19", 1, 1), ("2023-08-26", 0, 3)]),
        season_matches("2024", [("2024-08-17", 4, 0), ("2024-08-24", 0, 0)]),
    ]
    df_team_metrics = pd.concat([calculate_team_metrics_global(df) for df in seasons], ignore_index=True)

    df = create_team_features_before_match(df_team_metrics)

    return df[df["team_id"] == "1"].set_index("match_id")


# Season 2023: 2-0, 1-1, 0-3. Season 2024: 4-0, 0-0. The result of a match only shows in the next one.
@pytest.mark.parametrize("column, expected", [
    ("total_matches_before_match", [0, 1, 2, 0, 1]),
    ("pts_before_match", [0, 3, 4, 0, 3]),
    ("total_goals_scored_before_match", [0, 2, 3, 0, 4]),
    ("total_goals_conceded_before_match", [0, 0, 1, 0, 0]),
    ("total_xg_before_match", [0, 1, 1.5, 0, 2]),
    ("total_xga_before_match", [0, 0, 0.5, 0, 0]),
    ("clean_sheet_rate_before_match", [0, 1, 0.5, 0, 1]),
])
def test_team_form_is_shifted_and_reset_each_season(reds_before_match, column, expected):
    matches = ["2023-1", "2023-2", "2023-3", "2024-1", "2024-2"]

    assert reds_before_match.loc[matches, column].tolist() == expected
