import pandas as pd
from sklearn.model_selection import train_test_split
from src.core.config import RANDOM_STATE, REL_THR, TEST_START


def filter_players_by_reliability(df_features):
    """
    Filter players based on their reliability score.
    """

    df_filtered = df_features[df_features['reliability_score'] >= REL_THR].reset_index(drop=True)

    return df_filtered


def classic_train_test_split(df, test_size=0.2, random_state=RANDOM_STATE):
    """
    Splits the DataFrame into training and testing sets using a random split with stratification.
    """

    features = df.drop(columns=['scored'])
    target = df['scored']

    X_train, X_test, y_train, y_test = train_test_split(
        features, target, test_size=test_size, random_state=random_state, stratify=target
    )
    
    return X_train, X_test, y_train, y_test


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
    TEST_START, and the bets are placed on the others.

    Returns X_train, X_test, y_train, y_test. Both X still have the ids and the date.
    """

    df_reliable = filter_players_by_reliability(df_features_with_ids)

    return train_test_split_by_date(df_reliable, TEST_START)
