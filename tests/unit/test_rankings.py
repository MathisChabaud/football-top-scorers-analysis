"""
The ranking of the top scorers, shared by the dashboard and the scraper.

The scraper uses it to choose the 50 players of the whole project.
"""

import pandas as pd
import pytest

from src.core.config import YEAR
from src.processing.rankings import rank_top_scorers
from src.scraping import understat


@pytest.fixture
def df_clean_players():
    """One row per player, league and season, like all_players_data_clean.csv."""

    return pd.DataFrame([
        (1, "Player 1", 2026, "Greys", 10, 700, 8, 1),
        (1, "Player 1", 2025, "Reds", 30, 2500, 12, 2),
        (2, "Player 2", 2026, "Blues", 10, 900, 20, 4),
        (3, "Player 3", 2025, "Blues,Whites", 20, 1500, 9, 0),
        (4, "Player 4", 2026, "Greens", 5, 450, 1, 9),
    ], columns=["id", "player", "season", "team", "games", "time", "goals", "assists"])


def test_seasons_are_added_up(df_clean_players):
    ranking = rank_top_scorers(df_clean_players, top_n=10).set_index("player")

    totals = ranking.loc["Player 1", ["goals", "assists", "matches", "minutes"]]
    assert totals.tolist() == [20, 3, 40, 3200]
    assert ranking.loc["Player 3", "min/goal"] == pytest.approx(1500 / 9)  # not rounded: 166.67


def test_assists_decide_between_equal_goals(df_clean_players):
    ranking = rank_top_scorers(df_clean_players, top_n=10)

    # Players 1 and 2 both have 20 goals, with 3 and 4 assists
    assert ranking["player"].tolist() == ["Player 2", "Player 1", "Player 3", "Player 4"]
    assert ranking["rank"].tolist() == [1, 2, 3, 4]


def test_only_the_first_players_are_kept(df_clean_players):
    ranking = rank_top_scorers(df_clean_players, top_n=2)

    assert ranking["player"].tolist() == ["Player 2", "Player 1"]


@pytest.mark.parametrize("player, team", [
    ("Player 1", "Greys"),  # club of the latest season, whatever the order of the rows
    ("Player 3", "Whites"),  # second name of "Blues,Whites"
])
def test_a_single_club_is_shown(df_clean_players, player, team):
    ranking = rank_top_scorers(df_clean_players, top_n=10).set_index("player")

    assert ranking.loc[player, "team"] == team


def test_the_scraper_chooses_its_players_with_this_ranking(tmp_path, monkeypatch):
    # The columns of all_players_data.csv, which are not those of the clean file
    df_raw = pd.DataFrame([
        (1, "Player 1", YEAR - 1, "Reds", "EPL", 10, 900, 7, 1),
        (2, "Player 2", YEAR - 1, "Blues", "EPL", 10, 900, 7, 2),
        (3, "Player 3", YEAR - 4, "Greens", "La_Liga", 10, 900, 8, 0),
        (4, "Player 4", YEAR - 5, "Whites", "La_Liga", 30, 2700, 40, 0),  # too old
    ], columns=["id", "player_name", "season", "team_title", "league", "games", "time", "goals", "assists"])
    unused = ["xG", "xA", "shots", "key_passes", "yellow_cards", "red_cards", "position", "npxG", "xGChain", "xGBuildup"]
    df_raw[unused] = 0
    df_raw.to_csv(tmp_path / understat.ALL_PLAYERS_FILE, index=False)
    monkeypatch.setattr(understat, "RAW_DATA_DIR", tmp_path)

    top_scorers = understat.create_top_n_european_scorers_dataset(top_n=2, nb_seasons=4)

    assert top_scorers["id"].tolist() == [3, 2]
