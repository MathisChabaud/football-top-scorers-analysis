"""
The published results must not move unless a commit says so, and must never be out of date.

Same rule and same limits as test_offline_artifacts.py. Every strategy and every baseline is
run again with the published configurations, on datasets rebuilt from data/raw/ in a
temporary folder.

The other tests read the files of results/ themselves, and the provenance.json written with
them. When one fails, run again the evaluation it names, then commit results/. If both must
be run, evaluate_models goes first: evaluate_strategies reads the parameters it tunes.

Not covered: a change of a parameter grid without a new grid search.
"""

import hashlib
from pathlib import Path

import pytest

from src.core.config import (
    MODEL_RESULTS_JSON, PROJECT_ROOT, PROVENANCE_JSON, RESULTS_DIR,
    BASELINES_FILE, STRATEGY_1_5_FILE, STRATEGY_6_FILE,
)
from src.core.io import load_dict_json
from src.pipeline.evaluate_strategies import evaluate_strategies
from src.pipeline.provenance import fingerprints

pytestmark = pytest.mark.slow

# Written by evaluate_strategies
STRATEGY_FILES = [STRATEGY_1_5_FILE, STRATEGY_6_FILE, BASELINES_FILE]


@pytest.fixture(scope="module")
def results_dir(rebuilt_dir, tmp_path_factory):
    """Run the backtests once for all the files. results/ is not written: only the tuned parameters are read there."""

    results_dir = tmp_path_factory.mktemp("results")
    evaluate_strategies(processed_dir=rebuilt_dir, results_dir=results_dir)

    return results_dir


@pytest.fixture(scope="module")
def provenance():
    return load_dict_json(PROVENANCE_JSON, directory=RESULTS_DIR)


@pytest.mark.parametrize("name", STRATEGY_FILES)
def test_strategy_results(results_dir, check_fingerprint, name):
    check_fingerprint(results_dir / name, f"results/{name}")


@pytest.mark.parametrize("name", [*STRATEGY_FILES, f"{MODEL_RESULTS_JSON}.json"])
def test_published_file_is_up_to_date(check_fingerprint, name):
    """The test above recomputes the file. This one reads the file that was committed."""

    check_fingerprint(RESULTS_DIR / name, f"results/{name}")


@pytest.mark.parametrize("evaluation", ["evaluate_models", "evaluate_strategies"])
def test_inputs_are_still_the_same(provenance, rebuilt_dir, evaluation):
    recorded = provenance[evaluation]["inputs"]

    current = {}
    for name in recorded:
        # data/processed/ is not tracked by git and can be out of date itself: read the rebuilt file
        path = rebuilt_dir / Path(name).name if name.startswith("data/processed/") else PROJECT_ROOT / name
        current[name] = hashlib.sha256(path.read_bytes()).hexdigest()

    assert current == recorded, f"results/ is out of date: run `python -m scripts.{evaluation}`"


def test_published_files_are_those_of_the_last_run(provenance):
    """Every file of results/ has a provenance, and none was edited or replaced since."""

    recorded = {}
    for run in provenance.values():
        recorded.update(run["outputs"])

    published = [path for path in RESULTS_DIR.iterdir() if path.name != f"{PROVENANCE_JSON}.json"]

    assert fingerprints(published) == recorded
