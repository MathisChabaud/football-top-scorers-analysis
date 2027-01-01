import pandas as pd
from src.core.config import REL_THR, TEST_START


def filter_players_by_reliability(df):
    """
    Keep the rows of the players whose reliability score reaches REL_THR. The models and the betting
    strategies both call it: the threshold is applied nowhere else.

    df must have the column reliability_score. A player without a score (NaN) is removed.
    """

    df_filtered = df[df['reliability_score'] >= REL_THR].reset_index(drop=True)

    return df_filtered


def train_test_split_by_date(df_features, test_start):
    """
    Splits the DataFrame into training and testing sets based on the date :
    the training set consists of the matches played before test_start, and the testing set of the others.
    Both are sorted by date.

    test_start: str, written YYYY-MM-DD like the dates of df_features, because they are compared as text.
    """

    df_features = df_features.sort_values("date")
    is_test = df_features["date"] >= test_start
    train_df = df_features[~is_test]
    test_df = df_features[is_test]

    X_train = train_df.drop(columns=["scored"])
    y_train = train_df["scored"]
    X_test = test_df.drop(columns=["scored"])
    y_test = test_df["scored"]

    return X_train, X_test, y_train, y_test


def split_evaluation_window(
    df_features_with_ids: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Matches of the reliable players, split by date: the models are trained on those before
    TEST_START. The others are used to evaluate them and to place the bets.

    Returns X_train, X_test, y_train, y_test. Both X still have the ids and the date.
    """

    df_reliable = filter_players_by_reliability(df_features_with_ids)

    return train_test_split_by_date(df_reliable, TEST_START)
