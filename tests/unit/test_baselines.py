"""
The predictions that need no model, and the folds with players seen or never seen in training.
"""

import pandas as pd
import pytest

from src.ml import baselines
from src.ml.baselines import predict_majority_class, predict_out_of_fold, predict_player_rate


@pytest.mark.parametrize("y_train, expected", [
    ([1, 1, 0], 1),
    ([1, 0, 0], 0),
    ([1, 0], 0),  # a tie: no goal predicted, so no bet
])
def test_majority_class_of_the_training_set(y_train, expected):
    X_test = pd.DataFrame({"player_id": [1, 2]}, index=[7, 3])

    y_pred = predict_majority_class(pd.Series(y_train), X_test)

    assert y_pred.to_dict() == {7: expected, 3: expected}


def test_player_rate_comes_from_the_training_set():
    X_train = pd.DataFrame({"player_id": [1, 1, 1, 1, 2]})
    y_train = pd.Series([1, 1, 1, 0, 0])
    X_test = pd.DataFrame({"player_id": [2, 1, 3]}, index=[9, 4, 6])

    y_proba = predict_player_rate(X_train, y_train, X_test)

    # Player 3 is not in the training set: 3 goals in 5 matches, all players together
    assert y_proba.to_dict() == {9: 0.0, 4: 0.75, 6: 0.6}


@pytest.fixture
def folds(monkeypatch):
    """Replace the training: remember the rows of each fold, and answer with the feature of each row."""

    folds = []

    def fake_train_and_predict(X_train, y_train, X_test, model_name, params):
        assert y_train.index.equals(X_train.index)
        folds.append((X_train.index, X_test.index))
        return None, X_test["feature"].to_numpy()

    monkeypatch.setattr(baselines, "train_and_predict", fake_train_and_predict)

    return folds


@pytest.mark.parametrize("unseen_players", [True, False])
def test_each_row_is_predicted_by_a_model_that_has_not_seen_it(folds, unseen_players):
    X = pd.DataFrame({"feature": range(100, 160)}, index=range(60, 0, -1))
    y = pd.Series([0, 1] * 30, index=X.index)
    player_ids = pd.Series([player for player in range(6) for _ in range(10)], index=X.index)

    y_proba = predict_out_of_fold(X, y, player_ids, "xgboost", {}, unseen_players, n_splits=3)

    assert y_proba.equals(X["feature"].astype(float))  # each answer is back on its own row
    assert len(folds) == 3
    for train, test in folds:
        assert train.intersection(test).empty
        players_in_both = set(player_ids[train]) & set(player_ids[test])
        # 10 matches per player and 20 in a fold: at random, every player is on both sides
        assert players_in_both == (set() if unseen_players else set(range(6)))
