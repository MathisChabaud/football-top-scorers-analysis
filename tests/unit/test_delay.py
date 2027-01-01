"""
Delay statistics and reliability_score, on three players whose values are computed by hand.

                 delays               mean   std   above 2 x mean
    Regular      100 100 100           100     0   0 of 3
    Average      100 100 100 500       200   200   1 of 4  (500 > 400)
    Streaky      100 100 100 900       300   400   1 of 4  (900 > 600)
"""

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from src.processing.delay import compute_delay_stats, create_delay_score_dataset

PLAYERS = ["Regular", "Average", "Streaky"]


@pytest.fixture
def delay_score():
    # NaN: before the first goal. 0: a match without a goal. Neither is a delay.
    delays = {
        "Regular": [np.nan, 100, 0, 100, 100],
        "Average": [np.nan, 100, 100, 0, 0, 100, 500],
        "Streaky": [np.nan, 100, 100, 100, 900, 0],
    }
    df_matches_goals = pd.concat([
        pd.DataFrame({
            "player_id": player_id,
            "player": player,
            "time_between_goals": delays[player],
            "minutes_since_last_goal": 10.0,
        })
        for player_id, player in enumerate(PLAYERS, start=1)
    ])

    return create_delay_score_dataset(df_matches_goals).set_index("player")


def test_delay_statistics(delay_score):
    assert delay_score.loc[PLAYERS, "avg_delay"].tolist() == pytest.approx([100, 200, 300])
    assert delay_score.loc[PLAYERS, "std_delay"].tolist() == pytest.approx([0, 200, 400])
    assert delay_score.loc[PLAYERS, "big_drought_freq"].tolist() == pytest.approx([0, 0.25, 0.25])


def test_reliability_score(delay_score):
    # Each statistic is scaled to 0-1 over the players, then inverted (1 = most regular):
    #   Regular  0.50 * 1.0 + 0.30 * 1.0 + 0.20 * 1 = 1.0
    #   Average  0.50 * 0.5 + 0.30 * 0.5 + 0.20 * 0 = 0.4
    #   Streaky  0.50 * 0.0 + 0.30 * 0.0 + 0.20 * 0 = 0.0
    assert delay_score.loc[PLAYERS, "reliability_score"].tolist() == pytest.approx([1.0, 0.4, 0.0])


def test_most_reliable_player_comes_first(delay_score):
    assert delay_score.index.tolist() == PLAYERS


def test_later_matches_change_no_statistic():
    """Otherwise the models would learn from statistics that know the matches they must predict."""

    columns = ["date", "player_id", "player", "time_between_goals"]
    known = pd.DataFrame([
        ("2025-08-16", 1, "Regular", np.nan),
        ("2025-09-13", 1, "Regular", 100),
        ("2025-11-14", 1, "Regular", 120),
        ("2025-08-16", 2, "Streaky", np.nan),
        ("2025-09-13", 2, "Streaky", 100),
        ("2025-11-14", 2, "Streaky", 500),
    ], columns=columns)
    # A long wait and a new player: both would move the scale shared by all the players
    later = pd.DataFrame([
        ("2025-11-15", 1, "Regular", 900),  # the first day excluded
        ("2026-01-10", 2, "Streaky", 10),
        ("2025-12-06", 3, "Newcomer", 2000),
        ("2026-02-14", 3, "Newcomer", 50),
    ], columns=columns)
    everything = pd.concat([known, later])

    stats = compute_delay_stats(everything, up_to_date="2025-11-15")

    assert_frame_equal(stats, compute_delay_stats(known, up_to_date=None))
    # Without this check, later matches that never count would pass the test
    assert compute_delay_stats(everything, up_to_date=None)["avg_delay"].tolist() != stats["avg_delay"].tolist()


def test_player_with_a_single_goal_has_no_line():
    df_matches_goals = pd.DataFrame({
        "player_id": [1, 2, 2, 2],
        "player": ["One goal", "Three goals", "Three goals", "Three goals"],
        "time_between_goals": [np.nan, np.nan, 100, 200],
        "minutes_since_last_goal": [30.0, 0.0, 0.0, 45.0],
    })

    df = create_delay_score_dataset(df_matches_goals)

    # The player who remains keeps their own wait, 45 minutes, and not the 30 of the other one
    assert df[["player", "actual_delay"]].values.tolist() == [["Three goals", 45]]
