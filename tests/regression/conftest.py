"""Shared by the regression tests: the rebuilt datasets, and the comparison of fingerprints."""

import hashlib
import json
from pathlib import Path

import pytest

from src.pipeline.data import rebuild

EXPECTED = json.loads((Path(__file__).parent / "expected_outputs.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def rebuilt_dir(tmp_path_factory):
    """Rebuild once for all the tests. data/processed/ is neither read nor written."""

    out_dir = tmp_path_factory.mktemp("processed")
    rebuild(out_dir)

    return out_dir


@pytest.fixture(scope="session")
def check_fingerprint():
    def check(path, published_as):
        fingerprint = hashlib.sha256(path.read_bytes()).hexdigest()

        assert fingerprint == EXPECTED.get(published_as), f"{published_as} has changed"

    return check
