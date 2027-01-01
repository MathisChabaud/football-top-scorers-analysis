"""
What the models learn from, what they are judged on, and the intervals of their metrics. The
published metrics are checked by tests/regression/.
"""

import numpy as np
import pandas as pd
import pytest

from src.core.stats import wilson_interval
from src.ml import evaluation, tuning


def test_the_models_learn_from_the_matches_before_the_test(monkeypatch):
    """Neither the ids nor the target reach them, and the grid search does not see the test."""

    monkeypatch.setattr("src.ml.split.TEST_START", "2024-08-17")
    df_features = pd.DataFrame({
        "match_id": range(1, 21),
        "date": [f"2024-08-{day:02d}" for day in range(1, 21)],
        "player_id": 1,
        "reliability_score": 0.9,
        "day": range(1, 21),
        "scored": [0, 1] * 10,
    }).sample(frac=1, random_state=0)  # the file is not sorted by date
    training_days, test_days = list(range(1, 17)), [17, 18, 19, 20]
    seen = []

    def check_training_set(X_train, y_train):
        assert X_train.columns.tolist() == ["reliability_score", "day"]
        assert X_train["day"].tolist() == training_days  # in order: the folds of the grid search need it
        assert y_train.tolist() == [0, 1] * 8

    def fake_find_best_parameters(X_train, y_train):
        check_training_set(X_train, y_train)
        seen.append("grid search")
        return None, {"logistic_regression": {"C": 1}, "random_forest": {"max_depth": 2}, "xgboost": {"max_depth": 3}}

    def fake_train_and_predict(X_train, y_train, X_test, model_name, params):
        check_training_set(X_train, y_train)
        assert X_test.columns.equals(X_train.columns)
        assert X_test["day"].tolist() == test_days
        seen.append((model_name, params))
        return np.ones(len(X_test)), np.ones(len(X_test))

    monkeypatch.setattr(evaluation, "find_best_parameters", fake_find_best_parameters)
    monkeypatch.setattr(evaluation, "train_and_predict", fake_train_and_predict)

    evaluation.models_evaluation(df_features)

    assert seen == [
        "grid search", ("logistic_regression", {"C": 1}), ("random_forest", {"max_depth": 2}), ("xgboost", {"max_depth": 3}),
    ]


def test_each_fold_is_validated_on_later_matches(monkeypatch):
    folds = []

    class FakeGridSearchCV:
        def __init__(self, *args, cv, **kwargs):
            self.cv = cv

        def fit(self, X, y):
            folds.extend(self.cv.split(X, y))

    monkeypatch.setattr(tuning, "GridSearchCV", FakeGridSearchCV)
    X = pd.DataFrame({"day": range(60)})  # sorted by date, as the function requires

    tuning.run_search(None, {}, X, pd.Series([0, 1] * 30))

    assert len(folds) == 5
    for training_rows, validation_rows in folds:
        assert training_rows.max() < validation_rows.min()


def test_each_rate_has_the_interval_of_its_own_rows():
    # 100 matches, 30 with a goal. 40 goals predicted, 20 of them right
    y_test = pd.Series([1] * 30 + [0] * 70)
    y_pred = np.array([1] * 20 + [0] * 10 + [1] * 20 + [0] * 50)

    metrics = evaluation.evaluate_predictions(y_test, y_pred)

    for name, successes, trials in [("accuracy", 70, 100), ("precision", 20, 40), ("recall", 20, 30)]:
        assert metrics.pop(name) == pytest.approx(successes / trials)
        assert (metrics.pop(f"{name}_low"), metrics.pop(f"{name}_high")) == wilson_interval(successes, trials)
    assert list(metrics) == ["fbeta"]  # not a proportion: no interval
