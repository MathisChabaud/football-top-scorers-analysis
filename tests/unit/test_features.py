"""
No feature of a match may know what happened in that match.

reliability_score and delay_score are added apart, from statistics about each player. Here these
statistics are fixed. That they ignore the matches to predict is checked in test_delay.py, for
compute_delay_stats, and in test_evaluation.py, for evaluate_models.
"""

import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from src.core.config import MIN_PER_GOAL_FALLBACK
from src.processing.features import (
    LEAGUE_COLUMNS, add_delay_features, add_ratio_features, create_features_dataset, prepare_data_for_ml,
)
from src.processing.inference import prepare_new_data_for_prediction
from src.processing.matches_goals import create_matches_goals_dataset


@pytest.fixture
def build_features(df_players, match_league_map, team_mapping, team_metrics):
    """Return a function running the whole chain, from matches and goals to the ML features."""

    def build(df_matches, df_goals):
        df_matches_goals = create_matches_goals_dataset(df_matches, df_goals, df_players, match_league_map)
        df_features = create_features_dataset(df_matches_goals, team_mapping, team_metrics)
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


def test_delay_score_compares_the_wait_with_the_usual_delay(
    df_matches_goals, df_delay_score, team_mapping, team_metrics
):
    df_features = create_features_dataset(df_matches_goals, team_mapping, team_metrics)
    df = add_delay_features(df_features, df_delay_score)
    player_1 = df[df["player_id"] == 1].set_index("match_id")

    # Player 1 usually waits 100 minutes, with a standard deviation of 50
    assert player_1["minutes_since_last_goal_before_match"].tolist() == [60, 150, 20, 10]
    assert player_1["delay_score"].tolist() == pytest.approx([-0.8, 1.0, -1.6, -1.8])
    assert player_1["reliability_score"].tolist() == [0.9] * 4

    # Their place matters: random forest and XGBoost draw columns by position
    first = df.columns.get_loc("minutes_since_last_goal_before_match")
    assert df.columns[first:first + 4].tolist() == [
        "minutes_since_last_goal_before_match", "reliability_score", "delay_score", "time_last_3_matches",
    ]
    assert_frame_equal(df.drop(columns=["reliability_score", "delay_score"]), df_features)


def test_player_without_delay_statistics_gets_nan(
    df_matches_goals, df_delay_score, team_mapping, team_metrics
):
    all_but_player_2 = df_delay_score[df_delay_score["player_id"] != 2]
    df = add_delay_features(create_features_dataset(df_matches_goals, team_mapping, team_metrics), all_but_player_2)

    # Not 0: that is the delay score of a player whose wait is exactly the usual one.
    # Player 2 has a single row, match 203: before it, no goal to count the wait from.
    is_missing = df[["reliability_score", "delay_score"]].isna()
    assert is_missing[df["player_id"] == 2].to_numpy().tolist() == [[True, True]]
    assert not is_missing[df["player_id"] != 2].to_numpy().any()


def test_prepare_data_for_ml_leaves_its_input_unchanged(df_matches_goals, team_mapping, team_metrics):
    df_features = create_features_dataset(df_matches_goals, team_mapping, team_metrics)
    untouched = df_features.copy()

    prepare_data_for_ml(df_features)

    assert_frame_equal(df_features, untouched)


def test_inference_row_matches_the_training_row(
    df_matches_goals, df_delay_score, team_mapping, team_metrics
):
    df_features = add_delay_features(create_features_dataset(df_matches_goals, team_mapping, team_metrics), df_delay_score)
    training = prepare_data_for_ml(df_features).drop(columns="scored")

    # What predict gives: one row, which kept its index, without the target
    new_data = df_features.iloc[[-1]].drop(columns="scored")
    prediction = prepare_new_data_for_prediction(new_data)

    # A missing or moved column makes the models raise, but only during a real prediction.
    # A column computed in another way would raise nothing: hence the values, not only the names.
    assert prediction.columns.tolist() == training.columns.tolist()
    assert_frame_equal(prediction, training.iloc[[-1]])

    # The hand-made data has two leagues, and this row only one: the five columns are there anyway
    assert prediction[LEAGUE_COLUMNS].iloc[0].to_dict() == {
        "league_Bundesliga": 0, "league_EPL": 0, "league_La_Liga": 1, "league_Ligue_1": 0, "league_Serie_A": 0,
    }


def test_unknown_league_raises(df_matches_goals, team_mapping, team_metrics):
    df_features = create_features_dataset(df_matches_goals, team_mapping, team_metrics)
    df_features["league"] = "Eredivisie"

    with pytest.raises(ValueError, match="Eredivisie"):
        prepare_data_for_ml(df_features)


def test_ratios_and_their_fallback_values():
    # Second row: no goal, no xG and no match played yet, so every denominator is 0
    df = pd.DataFrame({
        "time_last_3_matches": [270, 90],
        "goals_last_3_matches": [3, 0],
        "xG_last_3_matches": [1.5, 0.0],
        "total_team_matches_before_match": [4, 0],
        "team_pts_before_match": [10, 0],
        "total_team_goals_scored_before_match": [7, 0],
        "total_team_xg_before_match": [5.0, 0.0],
        "total_opponent_matches_before_match": [5, 0],
        "opponent_pts_before_match": [5, 0],
        "total_opponent_goals_conceded_before_match": [10, 0],
        "total_opponent_xga_before_match": [7.5, 0.0],
    })

    ratios = add_ratio_features(df).drop(columns=df.columns)

    assert ratios.to_dict("list") == {
        "ratio_min_goals_last_3_matches": [90, MIN_PER_GOAL_FALLBACK],
        "ratio_min_xg_last_3_matches": [180, MIN_PER_GOAL_FALLBACK],
        "ratio_pts_match": [2.5, 0],
        "ratio_pts_match_opponent": [1, 0],
        "ratio_goals_scored": [1.75, 0],
        "ratio_xG": [1.25, 0],
        "ratio_goals_conceded_opponent": [2, 0],
        "ratio_xga_opponent": [1.5, 0],
    }
