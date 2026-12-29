"""
processing/, ml/ and betting/ only compute: they must work without the network, without the
scraping library and without knowing where files are.
"""

import subprocess
import sys

from src.core.config import PROJECT_ROOT

PURE_FOLDERS = ["processing", "ml", "betting"]

# Still calls the scraper and reads its own files, until chantier A8
NOT_PURE_YET = ["src.processing.inference"]

FORBIDDEN = ("understatapi", "src.scraping", "src.pipeline", "src.core.io")

# Runs in a new interpreter: in this one, another test may have loaded understatapi already.
# Modules are imported one by one, to name the first that brings in something forbidden.
CHECK = f"""
import importlib, sys
for name in sys.argv[1:]:
    importlib.import_module(name)
    loaded = [module for module in sys.modules if module.startswith({FORBIDDEN})]
    if loaded:
        sys.exit(f"importing {{name}} loads {{', '.join(loaded)}}")
"""


def pure_modules():
    """Read from the folders, so a new module is checked without editing this file."""

    modules = [
        f"src.{folder}.{path.stem}"
        for folder in PURE_FOLDERS
        for path in sorted((PROJECT_ROOT / "src" / folder).glob("*.py"))
        if path.stem != "__init__"
    ]

    return [module for module in modules if module not in NOT_PURE_YET]


def test_pure_modules_load_neither_scraping_nor_file_access():
    modules = pure_modules()
    assert "src.ml.models" in modules  # the search did find the code

    check = subprocess.run(
        [sys.executable, "-c", CHECK, *modules], cwd=PROJECT_ROOT, capture_output=True, text=True
    )

    assert check.returncode == 0, check.stderr
