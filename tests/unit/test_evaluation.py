"""
What the models are given to learn from. The published metrics are checked by tests/regression/.
"""

import numpy as np
import pandas as pd

from src.ml import evaluation


def test_the_models_get_neither_the_ids_nor_the_target(monkeypatch):
    df_features = pd.DataFrame({
        "match_id": range(20),
        "date": [f"2024-08-{day:02d}" for day in range(1, 21)],
        "player_id": 1,
        "reliability_score": 0.9,
        "starting": 1,
        "scored": [0, 1] * 10,
    })
    columns = {}

    def fake_find_best_parameters(X_train, y_train):
        columns["grid search"] = X_train.columns.tolist()
        return None, {"logistic_regression": {}, "random_forest": {}, "xgboost": {}}

    def fake_train_and_predict(X_train, y_train, X_test, model_name, params):
        assert X_train.columns.equals(X_test.columns)
        columns[model_name] = X_train.columns.tolist()
        return np.ones(len(X_test)), np.ones(len(X_test))

    monkeypatch.setattr(evaluation, "find_best_parameters", fake_find_best_parameters)
    monkeypatch.setattr(evaluation, "train_and_predict", fake_train_and_predict)

    evaluation.models_evaluation(df_features)

    features = ["reliability_score", "starting"]
    assert columns == {
        "grid search": features, "logistic_regression": features, "random_forest": features, "xgboost": features,
    }
