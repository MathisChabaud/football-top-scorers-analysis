import os
from functools import partial

import pandas as pd

from src.scraping.understat import update_raw_data, update_match_league_mapping, create_team_metrics_dataset
from src.processing.players import build_clean_players_dataset
from src.processing.matches_goals import create_matches_goals_dataset
from src.processing.delay import create_delay_score_dataset
from src.processing.team_metrics import create_dict_matchid_teamid_metrics, create_dict_team_id_name, create_team_features_before_match
from src.processing.features import create_clean_features_dataset
from src.core.config import RAW_DATA_DIR, PROCESSED_DATA_DIR, DICTS_DIR
from src.core.logger import logger


def refresh_match_league_mapping():
    """
    Refresh match_league_map.json from the raw matches file.

    Thin wrapper so the step fits SCRAPE_STEPS: update_match_league_mapping takes
    the matches DataFrame, not a path.
    """

    df_matches = pd.read_csv(f"{RAW_DATA_DIR}/matches_top50_last3seasons.csv")
    update_match_league_mapping(df_matches)


def create_team_mappings():
    """
    Create mappings for team IDs and team metrics to facilitate feature engineering.
    """

    df_team_metrics = create_team_metrics_dataset()
    create_dict_team_id_name(df_team_metrics)

    df_team_metrics_before_match = create_team_features_before_match(df_team_metrics)
    create_dict_matchid_teamid_metrics(df_team_metrics_before_match)


# Network half. Each entry is (label, callable, [files written]).
SCRAPE_STEPS = [
    (
        "Updating raw data",
        update_raw_data,
        [
            f"{RAW_DATA_DIR}/all_players_data.csv",
            f"{RAW_DATA_DIR}/goals_top50_last3seasons.csv",
            f"{RAW_DATA_DIR}/matches_top50_last3seasons.csv",
        ],
    ),
    (
        "Updating match-league mapping",
        refresh_match_league_mapping,
        [f"{DICTS_DIR}/match_league_map.json"],
    ),
    (
        "Creating team mappings",
        create_team_mappings,
        [
            f"{DICTS_DIR}/team_id_mapping.json",
            f"{DICTS_DIR}/all_team_metrics_before_match.json",
        ],
    ),
]

# Offline half. Reads data/raw/ and data/dictionaries/, writes only to
# data/processed/. Each step reads what the previous one wrote, so this list is
# the sequencing contract: do not reorder it.
REBUILD_STEPS = [
    (
        "Building clean players dataset",
        build_clean_players_dataset,
        [f"{PROCESSED_DATA_DIR}/all_players_data_clean.csv"],
    ),
    (
        "Creating matches-goals dataset",
        partial(create_matches_goals_dataset, save=True),
        [f"{PROCESSED_DATA_DIR}/matches_goals_top50_last3seasons.csv"],
    ),
    (
        "Creating delay score dataset",
        create_delay_score_dataset,
        [f"{PROCESSED_DATA_DIR}/top50_players_delay_score.csv"],
    ),
    (
        "Creating clean features dataset",
        create_clean_features_dataset,
        [f"{PROCESSED_DATA_DIR}/clean_features_dataset.csv"],
    ),
]

# Files the offline half reads. All of them are committed to git.
REBUILD_INPUTS = [
    f"{RAW_DATA_DIR}/all_players_data.csv",
    f"{RAW_DATA_DIR}/goals_top50_last3seasons.csv",
    f"{RAW_DATA_DIR}/matches_top50_last3seasons.csv",
    f"{DICTS_DIR}/match_league_map.json",
    f"{DICTS_DIR}/team_id_mapping.json",
    f"{DICTS_DIR}/all_team_metrics_before_match.json",
]


def run_steps(steps):
    """
    Run a list of (label, callable, outputs) in order, logging each step.
    """

    for position, (label, step, outputs) in enumerate(steps, start=1):
        logger.info("[%d/%d] %s", position, len(steps), label)
        step()
        for output in outputs:
            logger.info("        wrote %s", output)


def scrape():
    """
    Network half: refresh data/raw/ and the three mapping dictionaries.
    """

    run_steps(SCRAPE_STEPS)


def rebuild():
    """
    Offline half: rebuild data/processed/ from data/raw/ and the dictionaries.
    """

    # data/processed/ is gitignored, so it does not exist in a fresh clone.
    os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)
    run_steps(REBUILD_STEPS)


def check_rebuild_inputs():
    """
    Fail early with an explicit message if an input of the offline half is missing.
    """

    missing = [path for path in REBUILD_INPUTS if not os.path.isfile(path)]

    if missing:
        raise FileNotFoundError(
            "Missing input file(s):\n  "
            + "\n  ".join(missing)
            + "\n\nThese paths are relative, so this must be run from the "
            "repository root:\n    python -m scripts.rebuild_processed\n"
            "If the files are genuinely absent, they are tracked by git: check "
            "`git status` and `git checkout -- data/`."
        )


def planned_rebuild_writes():
    """
    Return (output path, "create" or "overwrite") for every step of the offline half.
    """

    plan = []
    for _, _, outputs in REBUILD_STEPS:
        for output in outputs:
            plan.append((output, "overwrite" if os.path.isfile(output) else "create"))

    return plan
