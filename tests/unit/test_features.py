"""
No feature of a match may know what happened in that match.

Not covered here: reliability_score and delay_score use statistics computed over the whole
period, future matches included. That leak is known and handled by chantier C4. These tests
receive fixed delay statistics, so they cannot see it.
"""

import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from src.processing.features import create_features_dataset, prepare_data_for_ml
from src.processing.matches_goals import create_matches_goals_dataset


@pytest.fixture
def build_features(df_players, match_league_map, df_delay_score, team_mapping, team_metrics):
    """Return a function running the whole chain, from matches and goals to the ML features."""

    def build(df_matches, df_goals):
        df_matches_goals = create_matches_goals_dataset(df_matches, df_goals, df_players, match_league_map)
        df_features = create_features_dataset(df_matches_goals, df_delay_score, team_mapping, team_metrics)
        return prepare_data_for_ml(df_features, skip_ids=False)

    return build


def change_goals_of_player_1(df_matches, df_goals, match_id, new_goals):
    """Rewrite the outcome of one match: goals and xG, and the rows of the goals table."""

    df_matches = df_matches.copy()
    is_match = (df_matches["player_id"] == 1) & (df_matches["id"] == match_id)
    df_matches.loc[is_match, "goals"] = new_goals
    df_matches.loc[is_match, "xG"] = 3.0

    is_goal_of_match = (df_goals["player_id"] == 1) & (df_goals["match_id"] == match_id)
    df_goals = df_goals[~is_goal_of_match]
    if new_goals > 0:
        h_a = "h" if df_matches.loc[is_match, "h_team"].item() == "Reds" else "a"
        goals_to_add = [(match_id, 1, "Player 1", 85, h_a, "OpenPlay")] * new_goals
        df_goals = pd.concat([df_goals, pd.DataFrame(goals_to_add, columns=df_goals.columns)])

    return df_matches, df_goals


@pytest.mark.parametrize("match_id, new_goals", [(102, 1), (103, 0), (104, 0)])
def test_features_of_a_match_ignore_its_goals(build_features, df_matches, df_goals, match_id, new_goals):
    before = build_features(df_matches, df_goals)
    after = build_features(*change_goals_of_player_1(df_matches, df_goals, match_id, new_goals))

    def features_until_match(df):
        is_known = (df["player_id"] == 1) & (df["match_id"] <= match_id)
        return df[is_known].drop(columns="scored").reset_index(drop=True)

    assert_frame_equal(features_until_match(after), features_until_match(before))

    # Without these two checks, a change that never reached the features would pass the test
    def row(df, match_id):
        return df[(df["player_id"] == 1) & (df["match_id"] == match_id)].iloc[0]

    assert row(after, match_id)["scored"] != row(before, match_id)["scored"]
    assert row(after, match_id + 1)["goals_last_3_matches"] != row(before, match_id + 1)["goals_last_3_matches"]


def test_recent_form_covers_the_three_previous_matches(build_features, df_matches, df_goals):
    df = build_features(df_matches, df_goals)
    form = df[df["player_id"] == 1].set_index("match_id")

    # Match 101 is dropped: no previous match. Match 105 looks at 102, 103 and 104, not at 101.
    assert form.index.tolist() == [102, 103, 104, 105]
    assert form["time_last_3_matches"].tolist() == [90, 180, 270, 210]
    assert form["goals_last_3_matches"].tolist() == [1, 1, 3, 3]
    assert form["xG_last_3_matches"].tolist() == [0.5, 0.75, 2.25, 2.5]


def test_prepare_data_for_ml_leaves_its_input_unchanged(
    df_matches_goals, df_delay_score, team_mapping, team_metrics
):
    df_features = create_features_dataset(df_matches_goals, df_delay_score, team_mapping, team_metrics)
    untouched = df_features.copy()

    prepare_data_for_ml(df_features)

    assert_frame_equal(df_features, untouched)
