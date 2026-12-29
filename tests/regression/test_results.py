"""
The two strategy CSVs of results/ must not move unless a commit says so.

Same rule and same limits as test_offline_artifacts.py. Every strategy is run again with the
published configurations, on datasets rebuilt from data/raw/ in a temporary folder.
"""

import pytest

from src.core.config import STRATEGY_1_5_FILE, STRATEGY_6_FILE
from src.pipeline.evaluate_strategies import evaluate_strategies

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def results_dir(rebuilt_dir, tmp_path_factory):
    """Run the backtests once for both files. results/ is not written: only the tuned parameters are read there."""

    results_dir = tmp_path_factory.mktemp("results")
    evaluate_strategies(processed_dir=rebuilt_dir, results_dir=results_dir)

    return results_dir


@pytest.mark.parametrize("name", [STRATEGY_1_5_FILE, STRATEGY_6_FILE])
def test_strategy_results(results_dir, check_fingerprint, name):
    check_fingerprint(results_dir / name, f"results/{name}")
