"""The description of a run, on small files in a temporary folder that plays the project."""

import json
import subprocess

import pytest

from src.pipeline import provenance

# Published test vector of SHA-256, for the three bytes "abc"
SHA_ABC = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


@pytest.fixture
def project(tmp_path, monkeypatch):
    """A project folder with one input file. It is not a git repository."""

    root = tmp_path / "project"
    for folder in ("data", "results", "src", "scripts"):
        (root / folder).mkdir(parents=True)
    (root / "data" / "input.csv").write_bytes(b"abc")
    monkeypatch.setattr(provenance, "PROJECT_ROOT", root)

    return root


@pytest.fixture
def fake_git(monkeypatch):
    """Choose the answers of git: the commit, and the list of modified files."""

    def choose(commit, changes):
        answers = {"rev-parse": commit, "status": changes}
        monkeypatch.setattr(provenance, "run_git", lambda command, *args: answers[command])

    return choose


def test_fingerprints_are_named_from_the_project_root(project):
    assert provenance.fingerprints([project / "data" / "input.csv"]) == {"data/input.csv": SHA_ABC}


def test_file_outside_the_project_keeps_its_absolute_path(project, tmp_path):
    outside = tmp_path / "outside.csv"
    outside.write_bytes(b"abc")

    assert provenance.fingerprints([outside]) == {outside.as_posix(): SHA_ABC}


@pytest.mark.parametrize("changes, code_modified", [("", False), ("M src/a.py", True)])
def test_start_run_describes_the_code_and_the_inputs(project, fake_git, changes, code_modified):
    fake_git("c0ffee", changes)

    run = provenance.start_run([project / "data" / "input.csv"])

    assert run.pop("started_at").endswith("+00:00")
    assert run == {"git_commit": "c0ffee", "code_modified": code_modified, "inputs": {"data/input.csv": SHA_ABC}}


def test_without_git_the_commit_is_unknown_and_the_run_goes_on(project, caplog):
    run = provenance.start_run([])

    assert run["git_commit"] is None
    assert run["code_modified"] is None  # unknown, which is not "unmodified"
    assert "Commit unknown" in caplog.text


@pytest.mark.parametrize("folder, code_modified", [("results", False), ("src", True), ("scripts", True)])
def test_only_the_code_counts_as_modified(project, folder, code_modified):
    """With the real git, where a new file is a modification."""

    subprocess.run(["git", "init", "--quiet"], cwd=project, check=True)
    (project / folder / "new_file").write_text("")

    assert provenance.start_run([])["code_modified"] is code_modified


def test_save_run_replaces_its_own_entry_only(project):
    results_dir = project / "results"
    (results_dir / "provenance.json").write_text('{"models": {"git_commit": "old"}, "strategies": {"git_commit": "old"}}')
    (results_dir / "metrics.json").write_bytes(b"abc")

    provenance.save_run("models", {"git_commit": "new"}, [results_dir / "metrics.json"], results_dir)

    assert json.loads((results_dir / "provenance.json").read_text()) == {
        "models": {"git_commit": "new", "outputs": {"results/metrics.json": SHA_ABC}},
        "strategies": {"git_commit": "old"},
    }


def test_save_run_creates_the_file(project):
    provenance.save_run("models", {"git_commit": "new"}, [], project / "results")

    assert json.loads((project / "results" / "provenance.json").read_text()) == {
        "models": {"git_commit": "new", "outputs": {}},
    }
