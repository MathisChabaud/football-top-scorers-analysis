"""
What the models must be compared with: two predictions that need no model, and the predictions
of the models themselves for players they have never seen.
"""

import pandas as pd
from sklearn.model_selection import GroupKFold, StratifiedKFold

from src.core.config import RANDOM_STATE
from src.ml.models import train_and_predict


def predict_majority_class(y_train: pd.Series, X_test: pd.DataFrame) -> pd.Series:
    """
    Same answer for every row of X_test: the most frequent one in the training set
    (1: the player scored, 0: they did not).
    """

    majority_class = int(y_train.mean() > 0.5)

    return pd.Series(majority_class, index=X_test.index)


def predict_player_rate(X_train: pd.DataFrame, y_train: pd.Series, X_test: pd.DataFrame) -> pd.Series:
    """
    Probability that a player scores: the share of their training matches in which they did.
    It says nothing about the match itself. A player absent from the training set gets the
    rate of all the players.

    X_train and X_test must have the column player_id.
    """

    rates = y_train.groupby(X_train["player_id"]).mean()

    return X_test["player_id"].map(rates).fillna(y_train.mean())


def predict_out_of_fold(
    X: pd.DataFrame,
    y: pd.Series,
    player_ids: pd.Series,
    model_name: str,
    params: dict,
    unseen_players: bool,
    n_splits: int = 5,
) -> pd.Series:
    """
    Probability of each row, from a model that was not trained on it: the rows are cut into
    n_splits folds, and each fold is predicted by a model trained on the others.

    unseen_players: if True, a fold holds all the matches of its players, so the model has never
        seen the players it predicts. If False, the matches are shared out at random, so it has.

    A model that only learns who scores often does much worse on unseen players.
    The folds ignore the dates: compare the two cases with each other, not with a backtest.
    """

    if unseen_players:
        folds = GroupKFold(n_splits=n_splits).split(X, y, groups=player_ids)
    else:
        folds = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE).split(X, y)

    y_proba = pd.Series(index=X.index, dtype=float)
    for train, test in folds:
        _, fold_proba = train_and_predict(X.iloc[train], y.iloc[train], X.iloc[test], model_name, params)
        y_proba.iloc[test] = fold_proba

    return y_proba
