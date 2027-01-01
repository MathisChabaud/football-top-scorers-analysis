"""
The delay timeline: minutes add up per player, and goals are placed on that timeline.

Rows of player 1, two of them for match 103 (two goals):
    match          101  102  103  103  104  105
    minutes played  90   90   90   90   30   90
    goal minute     30    -   20   70   80    -
"""

import numpy as np
from pandas.testing import assert_frame_equal

from src.processing.matches_goals import create_matches_goals_dataset

NAN = np.nan


def values_of(df, player_id, column):
    return df.loc[df["player_id"] == player_id, column].to_numpy()


def test_minutes_are_counted_once_per_match(df_matches_goals):
    # Match 103 has two rows but 90 minutes were played, not 180
    np.testing.assert_array_equal(
        values_of(df_matches_goals, 1, "cumulative_time"), [90, 180, 270, 270, 300, 390]
    )
    # Player 2 does not inherit the minutes of player 1
    np.testing.assert_array_equal(values_of(df_matches_goals, 2, "cumulative_time"), [60, 150, 195])


def test_goals_are_placed_on_the_timeline(df_matches_goals):
    # Match 104: on the pitch from the 60th minute, a goal at the 80th comes after 20 minutes
    # of play, so 270 + 20 = 290
    np.testing.assert_array_equal(
        values_of(df_matches_goals, 1, "last_goal_time"), [30, 30, 200, 250, 290, 290]
    )
    np.testing.assert_array_equal(
        values_of(df_matches_goals, 1, "time_between_goals"), [NAN, 0, 170, 50, 40, 0]
    )


def test_minutes_since_last_goal_stops_before_the_match(df_matches_goals):
    # Each value is the wait at the end of the previous match. Both rows of match 103 carry
    # the same one (150): the second must not know about the first goal.
    np.testing.assert_array_equal(
        values_of(df_matches_goals, 1, "minutes_since_last_goal_before_match"),
        [NAN, 60, 150, 150, 20, 10],
    )
    # Player 2 scores at 90+4, past the 90 minutes counted: the wait is 0, not -4
    np.testing.assert_array_equal(
        values_of(df_matches_goals, 2, "minutes_since_last_goal_before_match"), [NAN, NAN, 0]
    )


def test_wait_is_unknown_until_the_match_after_the_first_goal(
    df_matches, df_goals, df_players, match_league_map
):
    # Without the goal of match 101, player 1 scores for the first time in match 103, twice.
    # Neither row may say 70, the wait between the first of these goals and the end of the match.
    df = create_matches_goals_dataset(
        df_matches, df_goals[df_goals["match_id"] != 101], df_players, match_league_map
    )

    np.testing.assert_array_equal(
        values_of(df, 1, "minutes_since_last_goal_before_match"), [NAN, NAN, NAN, NAN, 20, 10]
    )


def test_result_does_not_depend_on_input_order(
    df_matches, df_goals, df_players, match_league_map, df_matches_goals
):
    # Every cumulative column is wrong if the rows are not in chronological order. The
    # function has to sort them itself.
    from_reversed_rows = create_matches_goals_dataset(
        df_matches.iloc[::-1], df_goals.iloc[::-1], df_players, match_league_map
    )

    assert_frame_equal(from_reversed_rows, df_matches_goals)
