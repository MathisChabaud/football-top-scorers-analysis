"""
The row built for the next match of a player, with a fake Understat.

This is the only check of the prediction path: the real one needs the network. It assumes
that Understat still returns the columns copied in TEAM_MATCHES.
"""

import pandas as pd
import pytest

from src.core.config import (
    CLEAN_FEATURES_FILE, DELAY_SCORE_FILE, ID_COLUMNS, MATCHES_GOALS_FILE, TEAM_ID_MAPPING_JSON, TEAM_METRICS_JSON,
)
from src.pipeline import predict
from src.processing.features import create_features_dataset, prepare_data_for_ml
from src.processing.inference import load_new_data, prepare_new_data_for_prediction

REDS = {"id": "1", "title": "Reds"}
BLUES = {"id": "2", "title": "Blues"}
GREYS = {"id": "3", "title": "Greys"}


def played(match_id, date, side, home, away, goals, xg, result):
    """Like Understat: numbers are strings, "side" and "result" are those of the team asked for."""

    return {
        "id": match_id, "isResult": True, "side": side, "h": home, "a": away, "datetime": date,
        "goals": {"h": goals[0], "a": goals[1]}, "xG": {"h": xg[0], "a": xg[1]}, "result": result,
    }


def upcoming(match_id, date, side, home, away):
    nothing = {"h": None, "a": None}

    return {
        "id": match_id, "isResult": False, "side": side, "h": home, "a": away, "datetime": date,
        "goals": nothing, "xG": nothing,
    }


# What Understat shows on 2024-08-26: the next match of the Reds is the 104, away to the Blues
TEAM_MATCHES = {
    "Reds": [
        played("102", "2024-08-17 16:00:00", "a", GREYS, REDS, ("1", "0"), ("0.5", "0.75"), "l"),
        played("103", "2024-08-24 16:00:00", "h", REDS, GREYS, ("3", "2"), ("1.75", "0.5"), "w"),
        upcoming("104", "2024-08-31 16:00:00", "a", BLUES, REDS),
        upcoming("105", "2024-09-14 16:00:00", "h", REDS, GREYS),
    ],
    "Blues": [
        played("202", "2024-08-18 16:00:00", "h", BLUES, GREYS, ("1", "0"), ("0.5", "0.25"), "w"),
        played("203", "2024-08-25 16:00:00", "a", GREYS, BLUES, ("3", "1"), ("1.25", "0.75"), "l"),
        upcoming("104", "2024-08-31 16:00:00", "h", BLUES, REDS),
    ],
}


def fake_team_matches(team_name, season):
    return pd.DataFrame(TEAM_MATCHES[team_name])


@pytest.fixture
def known_data(df_matches_goals, df_delay_score, team_mapping, team_metrics):
    """The files read by src/pipeline/predict.py, as they are before match 104."""

    before_match_203 = {
        "total_matches_before_match": 4,
        "total_goals_conceded_before_match": 4,
        "total_xga_before_match": 6.5,
        "clean_sheet_rate_before_match": 0.5,
        "pts_before_match": 6,
    }

    return {
        "df_matches_goals": df_matches_goals[~df_matches_goals["match_id"].isin([104, 105])],
        # Player 1 has waited 20 minutes since the last goal, and usually waits 100 +- 50
        "df_delay_score": df_delay_score.assign(delay_score=[-1.6, 9.0, 9.0]),
        "team_mapping": team_mapping,
        # Not the values of the other teams: taking the wrong team or match must be visible
        "team_metrics": {**team_metrics, "203_2": {**team_metrics["203_2"], **before_match_203}},
    }


def test_new_data_describes_the_next_match(known_data):
    new_data = load_new_data(1, starting=True, **known_data, match_provider=fake_team_matches)

    # The row starts as a copy of match 103, then every field is overwritten. Except for the three
    # marked "copied", each value below differs from the one of match 103, so a forgotten field is
    # seen. A new raw feature in create_features_dataset also fails here, until it is handled.
    assert len(new_data) == 1
    assert new_data.iloc[0].to_dict() == {
        "match_id": "104",
        "date": "2024-08-31 16:00:00",
        "player_id": 1,  # copied
        "position": "Starter",
        "league": "EPL",  # copied
        "h_a": "a",
        "minutes_since_last_goal_before_match": 20,
        "reliability_score": 0.9,  # copied
        "delay_score": -1.6,
        # Player 1 in matches 101, 102 and 103
        "time_last_3_matches": 90 + 90 + 90,
        "goals_last_3_matches": 1 + 0 + 2,
        "xG_last_3_matches": 0.5 + 0.25 + 1.5,
        # Reds: before match 103, plus match 103, won 3-2 at home
        "total_team_matches_before_match": 2 + 1,
        "team_pts_before_match": 4 + 3,
        "total_team_goals_scored_before_match": 3 + 3,
        "total_team_xg_before_match": 2.5 + 1.75,
        # Blues: before match 203, plus match 203, lost 3-1 away
        "total_opponent_matches_before_match": 4 + 1,
        "opponent_pts_before_match": 6 + 0,
        "total_opponent_goals_conceded_before_match": 4 + 3,
        "total_opponent_xga_before_match": 6.5 + 1.25,
        "opponent_clean_sheet_rate_before_match": 2 / 5,
    }


@pytest.mark.parametrize("last_position", ["FW", "Sub"])
@pytest.mark.parametrize("starting", [True, False])
def test_starting_comes_from_the_lineup_not_from_the_last_match(known_data, last_position, starting):
    df_matches_goals = known_data["df_matches_goals"].copy()
    is_last_match = (df_matches_goals["player_id"] == 1) & (df_matches_goals["match_id"] == 103)
    df_matches_goals.loc[is_last_match, "position"] = last_position
    known_data = {**known_data, "df_matches_goals": df_matches_goals}

    new_data = load_new_data(1, starting=starting, **known_data, match_provider=fake_team_matches)

    assert prepare_new_data_for_prediction(new_data)["starting"].tolist() == [int(starting)]


def test_prepared_row_has_the_training_columns(known_data):
    new_data = load_new_data(1, starting=True, **known_data, match_provider=fake_team_matches)

    training = prepare_data_for_ml(create_features_dataset(**known_data)).drop(columns="scored")

    assert prepare_new_data_for_prediction(new_data).columns.tolist() == training.columns.tolist()


def test_the_model_trains_on_the_columns_of_the_new_row(known_data, monkeypatch, tmp_path):
    """predict_next_match, on files written like those of data/processed/. Only the model is replaced."""

    training = prepare_data_for_ml(create_features_dataset(**known_data), skip_ids=False)
    assert set(ID_COLUMNS) < set(training)  # the file has the ids: they must not reach the model
    training.to_csv(tmp_path / CLEAN_FEATURES_FILE, index=False)
    known_data["df_matches_goals"].to_csv(tmp_path / MATCHES_GOALS_FILE, index=False)
    known_data["df_delay_score"].to_csv(tmp_path / DELAY_SCORE_FILE, index=False)
    dictionaries = {TEAM_ID_MAPPING_JSON: known_data["team_mapping"], TEAM_METRICS_JSON: known_data["team_metrics"]}
    columns = []

    def fake_train_and_predict(X_train, y_train, new_X, model_name, params):
        columns.extend([X_train.columns.tolist(), new_X.columns.tolist()])
        return [1], [0.6]

    monkeypatch.setattr(predict, "PROCESSED_DATA_DIR", tmp_path)
    monkeypatch.setattr(predict, "load_dict_json", dictionaries.get)
    monkeypatch.setattr(predict, "load_best_params", lambda model_names: {name: {} for name in model_names})
    monkeypatch.setattr(predict, "get_team_matches", fake_team_matches)
    monkeypatch.setattr(predict, "train_and_predict", fake_train_and_predict)

    predict.predict_next_match(1, "xgboost", starting=True)

    of_training, of_new_row = columns
    assert of_training == of_new_row
    assert not set(ID_COLUMNS) & set(of_training)


@pytest.mark.parametrize("matches", [
    pytest.param(TEAM_MATCHES["Reds"][:2], id="season over"),
    pytest.param([], id="nothing returned"),
])
def test_no_upcoming_match_raises(known_data, matches):
    with pytest.raises(ValueError, match="No upcoming match found for Reds"):
        load_new_data(
            1, starting=True, **known_data, match_provider=lambda team_name, season: pd.DataFrame(matches)
        )
