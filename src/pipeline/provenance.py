"""
Where the files of results/ come from: when they were computed, by which code, from which data.
Kept next to them in provenance.json, with one entry per evaluation.
"""

import hashlib
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from src.core.config import PROJECT_ROOT, PROVENANCE_JSON
from src.core.io import load_dict_json, save_dict_json
from src.core.logger import get_logger

logger = get_logger(__name__)

CODE_FOLDERS = ["src", "scripts"]


def fingerprints(paths: list[Path]) -> dict[str, str]:
    """
    Return {path: SHA-256 of the file}.
    Paths are relative to the project, so that they mean the same on another machine. A file
    outside the project (the tests write to a temporary folder) keeps its absolute path.
    """

    result = {}
    for path in paths:
        name = path.relative_to(PROJECT_ROOT) if path.is_relative_to(PROJECT_ROOT) else path
        result[name.as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()

    return result


def run_git(*args: str) -> str | None:
    """
    Return the output of a git command run in the project, or None if git cannot answer:
    not installed, or the project was downloaded without its history.
    """

    try:
        done = subprocess.run(["git", *args], cwd=PROJECT_ROOT, capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return None

    return done.stdout.strip()


def start_run(inputs: list[Path]) -> dict:
    """
    Describe an evaluation that is about to start: date, commit, fingerprints of its inputs.
    Called before the computation, which can last minutes: a file edited or a commit made
    in the meantime must not be recorded as what the evaluation used.
    """

    commit = run_git("rev-parse", "HEAD")
    if commit is None:
        logger.warning("Commit unknown: the provenance will not say which code was run.")

    # Only the code: the data has its fingerprints, and an evaluation modifies results/ itself
    changes = run_git("status", "--porcelain", "--", *CODE_FOLDERS)

    return {
        "started_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": commit,
        "code_modified": None if changes is None else changes != "",
        "inputs": fingerprints(inputs),
    }


def save_run(name: str, run: dict, outputs: list[Path], results_dir: Path) -> None:
    """
    Add the fingerprints of the outputs to run, the description returned by start_run, and
    write it to provenance.json under name. The entries of the other evaluations are kept.
    """

    provenance = {}
    if (results_dir / f"{PROVENANCE_JSON}.json").is_file():
        provenance = load_dict_json(PROVENANCE_JSON, directory=results_dir)

    provenance[name] = {**run, "outputs": fingerprints(outputs)}
    save_dict_json(provenance, PROVENANCE_JSON, directory=results_dir)
