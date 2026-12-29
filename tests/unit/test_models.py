"""
Training twice with the same parameters must give the same probabilities, to the last bit.

The seed only matters for random_forest. logistic_regression has no randomness, and xgboost
falls back on a fixed seed: for that one, the test guards against its threads adding up
numbers in a different order from one run to the next.
"""

import numpy as np
import pandas as pd
import pytest

from src.ml.models import train_and_predict

PARAMS = {
    "logistic_regression": {"C": 1.0},
    "random_forest": {"n_estimators": 20, "max_depth": 5},
    "xgboost": {"n_estimators": 20, "max_depth": 3, "subsample": 0.8},
}


@pytest.mark.parametrize("model_name", PARAMS)
def test_two_trainings_give_the_same_probabilities(model_name):
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(300, 5)), columns=list("abcde"))
    y = (X["a"] + rng.normal(size=300) > 0).astype(int)

    def probabilities():
        _, y_proba = train_and_predict(X[:200], y[:200], X[200:], model_name, PARAMS[model_name])
        return y_proba

    first, second = probabilities(), probabilities()

    np.testing.assert_array_equal(first, second)
    # A model that always answers the same thing would pass the line above
    assert np.unique(first).size > 1
