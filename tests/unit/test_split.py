"""
Chronological split. Dates are plain text in the whole project, so sorting them is only
chronological because they are written YYYY-MM-DD.
"""

import pandas as pd

from src.core.config import MATCHES_FILE, RAW_DATA_DIR
from src.ml.split import train_test_split_by_date


def test_test_set_comes_after_the_training_set():
    df = pd.DataFrame({
        "date": [
            "2025-01-05", "2024-08-10", "2025-10-04", "2024-12-01", "2025-03-15",
            "2024-09-30", "2025-02-28", "2024-10-19", "2025-08-16", "2024-11-02",
        ],
        "scored": [1, 0, 1, 0, 0, 1, 0, 1, 0, 0],
    })

    X_train, X_test, y_train, y_test = train_test_split_by_date(df, train_ratio=0.8)

    assert sorted(X_test["date"]) == ["2025-08-16", "2025-10-04"]
    assert len(X_train) == 8
    assert X_train["date"].max() < X_test["date"].min()

    # The target is out of the features, and each label still belongs to its row
    assert "scored" not in X_train.columns and "scored" not in X_test.columns
    assert y_train.equals(df.loc[X_train.index, "scored"])
    assert y_test.equals(df.loc[X_test.index, "scored"])


def test_dates_of_the_raw_matches_are_iso():
    # Real data on purpose: a new source with DD/MM/YYYY dates would break the split silently
    dates = pd.read_csv(RAW_DATA_DIR / MATCHES_FILE, usecols=["date"])["date"]

    not_iso = dates[~dates.astype(str).str.fullmatch(r"\d{4}-\d{2}-\d{2}")]

    assert not_iso.empty, f"{len(not_iso)} dates are not YYYY-MM-DD, e.g. {not_iso.iloc[0]}"
