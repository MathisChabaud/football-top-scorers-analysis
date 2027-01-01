from pathlib import Path

# =========================
# YEARS
# =========================

# One ahead of the running season (2027 during 2026-27): filters read season >= YEAR - nb_seasons
YEAR = 2027

SEASONS = [2026, 2025, 2024, 2023, 2022, 2021]

LAST_3_SEASONS = ["2026", "2025", "2024", "2023"]

# =========================
# LEAGUES
# =========================

LEAGUES = ["Bundesliga", "EPL", "La_Liga", "Ligue_1", "Serie_A"]

# League code -> name shown in the dashboard
LEAGUE_MAPPING = {
        "EPL": "Premier League",
        "La_Liga": "La Liga",
        "Bundesliga": "Bundesliga",
        "Serie_A": "Serie A",
        "Ligue_1": "Ligue 1"
    }

# League name in Understat's match data -> league code
UNDERSTAT_LEAGUE_TO_CODE = {
        "EPL": "EPL",
        "La liga": "La_Liga",
        "Bundesliga": "Bundesliga",
        "Serie A": "Serie_A",
        "Ligue 1": "Ligue_1"
    }

# =========================
# PATHS
# =========================

# Absolute paths: the folder a command is run from does not matter. They are deduced from the
# location of this file, so the project must be installed in editable mode (pip install -e .)
PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"

PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"

DICTS_DIR = PROJECT_ROOT / "data" / "dictionaries"

RESULTS_DIR = PROJECT_ROOT / "results" # tuned hyperparameters, model evaluation metrics and strategy backtest results

# =========================
# FILE NAMES
# =========================

# data/raw/
ALL_PLAYERS_FILE = "all_players_data.csv"
GOALS_FILE = "goals_top50_last3seasons.csv"
MATCHES_FILE = "matches_top50_last3seasons.csv"

# data/processed/, or the --out-dir of rebuild_processed
CLEAN_PLAYERS_FILE = "all_players_data_clean.csv"
MATCHES_GOALS_FILE = "matches_goals_top50_last3seasons.csv"
DELAY_SCORE_FILE = "top50_players_delay_score.csv"
CLEAN_FEATURES_FILE = "clean_features_dataset.csv"

# results/
STRATEGY_1_5_FILE = "strategy_1_5_results.csv"
STRATEGY_6_FILE = "strategy_6_results.csv"
BASELINES_FILE = "baselines.csv"
STRATEGY_RISK_FILE = "strategy_risk.csv"
ODDS_SENSITIVITY_FILE = "odds_sensitivity.csv"

# JSON files, without extension: save_dict_json and load_dict_json add it.
# The first three are in data/dictionaries/, the last three in results/
MATCH_LEAGUE_MAP_JSON = "match_league_map"
TEAM_ID_MAPPING_JSON = "team_id_mapping"
TEAM_METRICS_JSON = "all_team_metrics_before_match"
BEST_PARAMS_JSON = "best_ml_params"
MODEL_RESULTS_JSON = "model_evaluation_results"
PROVENANCE_JSON = "provenance"

# =========================
# ML
# =========================

RANDOM_STATE = 42 # seed of the tree models, and of the folds and the bootstrap of the strategy results

ID_COLUMNS = ["match_id", "date", "player_id"] # which match of which player: never given to a model

# First day of the test set: the models are trained on the matches before it, and judged on the
# others. The reliable players are chosen before it too, and every strategy bets from it on.
# It falls in an international break. It was chosen before any model was run with it, and must not
# be moved to get better results
TEST_START = "2025-11-15"

BETA = 0.4 # weight for the F-beta score

REL_THR = 0.73 # reliability score threshold (selecting only the most reliable players)

MIN_PER_GOAL_FALLBACK = 300 # minutes per goal (or per xG) of a player with none in the last 3 matches

# =========================
# BETTING
# =========================

# Fair odds of an event with one chance in two, without any bookmaker margin: an assumption, not
# data. The project has no source of real odds
ODDS = 2.0

# Odds at which odds_sensitivity.csv gives the gain of each strategy
ODDS_GRID = [1.70, 1.75, 1.80, 1.85, 1.90, 1.95, 2.00]

STAKE = 1

# =========================
# DASHBOARD
# =========================

# Highest delay_score shown in green, yellow and orange; red above. The unit is one standard
# deviation of the player's usual delay
DELAY_COLOR_THRESHOLDS = (-1, 0, 1)
