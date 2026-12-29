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

from src.processing.delay import create_delay_score_dataset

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
