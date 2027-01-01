import os
from functools import partial

import pandas as pd

from src.scraping.understat import update_raw_data, update_match_league_mapping, create_team_metrics_dataset
from src.processing.players import build_clean_players_dataset
from src.processing.matches_goals import create_matches_goals_dataset
from src.processing.delay import create_delay_score_dataset
from src.processing.team_metrics import create_dict_matchid_teamid_metrics, create_dict_team_id_name, create_team_features_before_match
from src.processing.features import create_features_dataset, prepare_data_for_ml
from src.core.config import (
    RAW_DATA_DIR, PROCESSED_DATA_DIR, DICTS_DIR,
    ALL_PLAYERS_FILE, GOALS_FILE, MATCHES_FILE,
    CLEAN_PLAYERS_FILE, MATCHES_GOALS_FILE, DELAY_SCORE_FILE, CLEAN_FEATURES_FILE,
    MATCH_LEAGUE_MAP_JSON, TEAM_ID_MAPPING_JSON, TEAM_METRICS_JSON,
)
from src.core.io import load_dict_json, save_dict_json
from src.core.logger import get_logger

logger = get_logger(__name__)


def refresh_match_league_mapping():
    """
    Refresh match_league_map.json from the raw matches file.

    Thin wrapper so the step fits SCRAPE_STEPS: update_match_league_mapping takes
    the matches DataFrame, not a path.
    """

    df_matches = pd.read_csv(f"{RAW_DATA_DIR}/{MATCHES_FILE}")
    update_match_league_mapping(df_matches)


def create_team_mappings():
    """
    Create mappings for team IDs and team metrics to facilitate feature engineering.
    """

    df_team_metrics = create_team_metrics_dataset()
    save_dict_json(create_dict_team_id_name(df_team_metrics), TEAM_ID_MAPPING_JSON)

    df_team_metrics_before_match = create_team_features_before_match(df_team_metrics)
    save_dict_json(create_dict_matchid_teamid_metrics(df_team_metrics_before_match), TEAM_METRICS_JSON)


def rebuild_clean_players(out_dir):
    """
    Build all_players_data_clean.csv, read by the dashboard only.
    """

    df_players = pd.read_csv(f"{RAW_DATA_DIR}/{ALL_PLAYERS_FILE}")

    df_clean = build_clean_players_dataset(df_players)
    df_clean.to_csv(f"{out_dir}/{CLEAN_PLAYERS_FILE}", index=False)


def rebuild_matches_goals(out_dir):
    """
    Build matches_goals_top50_last3seasons.csv, one row per match, or per goal scored.
    """

    df_matches = pd.read_csv(f"{RAW_DATA_DIR}/{MATCHES_FILE}")
    df_goals = pd.read_csv(f"{RAW_DATA_DIR}/{GOALS_FILE}")
    df_players = pd.read_csv(f"{RAW_DATA_DIR}/{ALL_PLAYERS_FILE}")
    match_league_map = load_dict_json(MATCH_LEAGUE_MAP_JSON)

    df_matches_goals = create_matches_goals_dataset(df_matches, df_goals, df_players, match_league_map)
    df_matches_goals.to_csv(f"{out_dir}/{MATCHES_GOALS_FILE}", index=False)


def rebuild_delay_score(out_dir):
    """
    Build top50_players_delay_score.csv, one row per player.
    """

    df_matches_goals = pd.read_csv(f"{out_dir}/{MATCHES_GOALS_FILE}")

    df_delay_score = create_delay_score_dataset(df_matches_goals)
    df_delay_score.to_csv(f"{out_dir}/{DELAY_SCORE_FILE}", index=False)


def rebuild_clean_features(out_dir):
    """
    Build clean_features_dataset.csv: one row per match of a player, with the features, the
    target and the ids. The ids (ID_COLUMNS) must be dropped before training a model.
    reliability_score and delay_score are not in it: whoever reads it adds them, with
    add_delay_features and statistics that stop at the right date.
    """

    df_matches_goals = pd.read_csv(f"{out_dir}/{MATCHES_GOALS_FILE}")
    team_mapping = load_dict_json(TEAM_ID_MAPPING_JSON)
    team_metrics = load_dict_json(TEAM_METRICS_JSON)

    df_features = create_features_dataset(df_matches_goals, team_mapping, team_metrics)
    df_clean_features = prepare_data_for_ml(df_features, skip_ids=False)
    df_clean_features.to_csv(f"{out_dir}/{CLEAN_FEATURES_FILE}", index=False)


# Network half. Each entry is (label, callable, [files written]).
SCRAPE_STEPS = [
    (
        "Updating raw data",
        update_raw_data,
        [
            f"{RAW_DATA_DIR}/{ALL_PLAYERS_FILE}",
            f"{RAW_DATA_DIR}/{GOALS_FILE}",
            f"{RAW_DATA_DIR}/{MATCHES_FILE}",
        ],
    ),
    (
        "Updating match-league mapping",
        refresh_match_league_mapping,
        [f"{DICTS_DIR}/{MATCH_LEAGUE_MAP_JSON}.json"],
    ),
    (
        "Creating team mappings",
        create_team_mappings,
        [
            f"{DICTS_DIR}/{TEAM_ID_MAPPING_JSON}.json",
            f"{DICTS_DIR}/{TEAM_METRICS_JSON}.json",
        ],
    ),
]

# Offline half. Reads data/raw/ and data/dictionaries/, writes only to the folder
# given to rebuild(), data/processed/ by default. Each callable takes that folder,
# and the files written are named relative to it. A step can read what an earlier one
# wrote, so this list is the sequencing contract: do not reorder it.
REBUILD_STEPS = [
    ("Building clean players dataset", rebuild_clean_players, [CLEAN_PLAYERS_FILE]),
    ("Creating matches-goals dataset", rebuild_matches_goals, [MATCHES_GOALS_FILE]),
    ("Creating delay score dataset", rebuild_delay_score, [DELAY_SCORE_FILE]),
    ("Creating clean features dataset", rebuild_clean_features, [CLEAN_FEATURES_FILE]),
]

# Files the offline half reads. All of them are committed to git.
REBUILD_INPUTS = [
    f"{RAW_DATA_DIR}/{ALL_PLAYERS_FILE}",
    f"{RAW_DATA_DIR}/{GOALS_FILE}",
    f"{RAW_DATA_DIR}/{MATCHES_FILE}",
    f"{DICTS_DIR}/{MATCH_LEAGUE_MAP_JSON}.json",
    f"{DICTS_DIR}/{TEAM_ID_MAPPING_JSON}.json",
    f"{DICTS_DIR}/{TEAM_METRICS_JSON}.json",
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


def rebuild_steps(out_dir):
    """
    Return REBUILD_STEPS with out_dir filled in, in the form run_steps expects.
    """

    return [
        (label, partial(step, out_dir), [f"{out_dir}/{name}" for name in names])
        for label, step, names in REBUILD_STEPS
    ]


def rebuild(out_dir=PROCESSED_DATA_DIR):
    """
    Offline half: rebuild data/processed/ from data/raw/ and the dictionaries.
    Another out_dir gets a complete set of files and leaves data/processed/ untouched.
    """

    # data/processed/ is gitignored, so it does not exist in a fresh clone.
    os.makedirs(out_dir, exist_ok=True)
    run_steps(rebuild_steps(out_dir))


def check_rebuild_inputs():
    """
    Fail early with an explicit message if an input of the offline half is missing.
    """

    missing = [path for path in REBUILD_INPUTS if not os.path.isfile(path)]

    if missing:
        raise FileNotFoundError(
            "Missing input file(s):\n  "
            + "\n  ".join(missing)
            + "\n\nThey are tracked by git: check `git status` and "
            "`git checkout -- data/`."
        )


def planned_rebuild_writes(out_dir=PROCESSED_DATA_DIR):
    """
    Return (output path, "create" or "overwrite") for every step of the offline half.
    """

    plan = []
    for _, _, outputs in rebuild_steps(out_dir):
        for output in outputs:
            plan.append((output, "overwrite" if os.path.isfile(output) else "create"))

    return plan
