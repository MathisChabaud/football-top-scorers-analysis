"""
The published figures must not move unless a commit says so.

The datasets of data/processed/ are rebuilt from data/raw/ in a temporary folder, then the
three models are evaluated on them. Each file must be identical, byte for byte, to the one
whose SHA-256 fingerprint is in expected_outputs.json.

If a change is intended, copy the new fingerprint from the failure message into
expected_outputs.json, in the same commit: its diff then lists the files that moved.

A fingerprint also depends on the versions pinned in requirements-lock.txt, and possibly on
the machine: a failure after an upgrade is not necessarily a bug.

Not covered: the grid search (the tuned parameters are read from results/) and the
strategy backtests.
"""

import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest

from src.core.config import CLEAN_FEATURES_FILE, MODEL_RESULTS_JSON
from src.core.io import load_best_params, save_dict_json
from src.ml.evaluation import models_evaluation
from src.pipeline.data import REBUILD_STEPS, rebuild

pytestmark = pytest.mark.slow

EXPECTED = json.loads((Path(__file__).parent / "expected_outputs.json").read_text(encoding="utf-8"))

# Read from the pipeline: a new step without a fingerprint fails instead of going unnoticed
REBUILT_FILES = [name for _, _, names in REBUILD_STEPS for name in names]


@pytest.fixture(scope="module")
def rebuilt_dir(tmp_path_factory):
    """Rebuild once for the whole file. data/processed/ is neither read nor written."""

    out_dir = tmp_path_factory.mktemp("processed")
    rebuild(out_dir)

    return out_dir


def check_fingerprint(path, published_as):
    fingerprint = hashlib.sha256(path.read_bytes()).hexdigest()

    assert fingerprint == EXPECTED.get(published_as), f"{published_as} has changed"


@pytest.mark.parametrize("name", REBUILT_FILES)
def test_processed_dataset(rebuilt_dir, name):
    check_fingerprint(rebuilt_dir / name, f"data/processed/{name}")


def test_model_evaluation(rebuilt_dir, tmp_path):
    df_features = pd.read_csv(rebuilt_dir / CLEAN_FEATURES_FILE)
    params = load_best_params(["logistic_regression", "random_forest", "xgboost"])

    results, _ = models_evaluation(df_features, params=params)
    save_dict_json(results, MODEL_RESULTS_JSON, directory=tmp_path)

    check_fingerprint(tmp_path / f"{MODEL_RESULTS_JSON}.json", f"results/{MODEL_RESULTS_JSON}.json")
