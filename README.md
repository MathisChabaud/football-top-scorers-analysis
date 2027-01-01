# Football Top Scorers Analysis

Machine learning and statistical analysis project for predicting whether a football player will score in an upcoming match, using historical player/team statistics and betting-oriented evaluation metrics. The project focuses on the top 50 European scorers over the last 3 seasons.

Goals:
- Analyze scoring patterns and player performance trends
- Detect scoring droughts and rhythm anomalies
- Predict goal probabilities for upcoming matches
- Simulate and evaluate betting strategies based on ML predictions
- Dashboard for visualizing top scorers ranking and player delay analysis (time since last goal, average delay...)

## Data Sources

All data used in this project is sourced from [understat](https://understat.com/), a comprehensive football analytics platform providing detailed shot-based statistics for European leagues. Data was collected using the understatapi Python library, which provides a clean interface to scrape Understat's public data.

Leagues covered:
- Premier League (England)
- La Liga (Spain)
- Bundesliga (Germany)
- Ligue 1 (France)
- Serie A (Italy)

## Project Structure

```
football-top-scorers-analysis/
│
├── data/
│   ├── raw/                    # Raw data from Understat
│   ├── processed/              # Cleaned datasets (generated, not tracked)
│   └── dictionaries/           # Mappings & team metrics (cannot be re-scraped)
│
├── results/                    # Tuned hyperparameters, model metrics, backtest results, risk, baselines & their provenance
│
├── scripts/
│   ├── update_data.py
│   ├── rebuild_processed.py
│   ├── evaluate_models.py
│   ├── evaluate_strategies.py
│   └── predict.py
│
├── src/
│   ├── core/
│   ├── betting/
│   ├── dashboard/
│   ├── ml/
│   ├── pipeline/               # one module per task
│   ├── processing/
│   └── scraping/
│
├── tests/
│   ├── unit/                   # hand-made data, expected values computed by hand
│   ├── regression/             # rebuilds the real datasets and compares their fingerprints
│   ├── test_dashboard.py       # runs both pages of the dashboard on hand-made data
│   └── test_layering.py        # processing/, ml/ and betting/ stay free of network and file access
│
├── notebooks/                  # Jupyter notebooks for exploration
│
├── pyproject.toml              # Package definition & direct dependencies
├── requirements-lock.txt       # Exact versions used to produce the results
├── .gitignore                  
└── README.md
```

## Installation

1. **Clone the repository**

```bash
git clone https://github.com/MathisChabaud/football-top-scorers-analysis.git
cd football-top-scorers-analysis
```

2. **Create and activate a virtual environment** (Python 3.10 or later)

```bash
python3 -m venv .venv
source .venv/bin/activate
```

3. **Install the dependencies, then the project itself**

```bash
pip install -r requirements-lock.txt
pip install -e . --no-deps
```

The lock file pins the exact versions behind the published results (Python 3.10,
Linux), plus the test and notebook tools. `pyproject.toml` declares the direct
dependencies with looser ranges: `pip install -e ".[dev,notebooks]"` installs from
those instead, without guaranteeing identical results.

4. **Rebuild the processed datasets**

`data/processed/` is generated and not tracked by git, so a fresh clone has none of
it. Build it once, no network access is required:

```bash
python3 -m scripts.rebuild_processed
```

Takes a few seconds. After this, the dashboard, the model evaluation and the
strategy backtests all run.

> Once the project is installed (step 3), the `python3 -m scripts.*` commands and the
> dashboard run from any folder.

## Tests

```bash
pytest                  # everything, about 20 seconds
pytest -m "not slow"    # without the regression tests
```

No network access is required, and nothing is written to `data/` or `results/`.

- **Unit tests** check the delay timeline, the features, the chronological split, the
  models, the baselines, the confidence intervals, the betting engine, its KPIs, the risk, the row
  built for a prediction (with a fake Understat) and the provenance record, on small
  made-up data.
- **Regression tests** rebuild the processed datasets, the model metrics, the strategy
  results, their risk and the baselines in a temporary folder, and compare them byte for byte with
  `tests/regression/expected_outputs.json`. They assume the versions of
  `requirements-lock.txt`. The grid search is not covered. They also fail if a file of
  `results/` is out of date.

## Configuration

Global project constants are centralized in `src/core/config.py`. This file contains all configurable parameters, making it easy to modify behavior without digging through multiple files.

### Key Configuration Parameters

| Parameter | Description |
|-----------|-------------|
| `YEAR` | Current year used for data filtering and season calculations |
| `LEAGUES` | List of leagues to scrape from Understat (e.g., EPL, La_Liga, Serie_A) |
| `TEST_START` | First day of the test set (2025-11-15, during an international break): the models are trained on the earlier matches, and `reliability_score` is computed on them |
| `BETA` | F-beta score weight for evaluation and model tuning (β < 1 emphasizes precision over recall) |
| `REL_THR` | Minimum player reliability score. Only players above this threshold are kept for ML training and betting strategy simulation. Filters out inconsistent players. |

## Data Pipeline

The pipeline is a sequential chain of files on disk: each step reads what the
previous one wrote. It splits in two, and the split matters.

- **Offline steps** rebuild `data/processed/` from `data/raw/` and
  `data/dictionaries/`, both of which are committed. This is `scripts.rebuild_processed`.
- **Network steps** scrape Understat to refresh `data/raw/` and the three mapping
  dictionaries. This is `scripts.update_data`.

### Rebuild Processed Datasets (offline)

```bash
python3 -m scripts.rebuild_processed
python3 -m scripts.rebuild_processed --dry-run   # list the target files, write nothing
python3 -m scripts.rebuild_processed --out-dir tmp/rebuild   # write elsewhere, to compare with data/processed/
```

Four steps, in this order, each reading what the previous one wrote. The steps do all
the file access; the computation is in functions that take and return DataFrames:

| Step (`src/pipeline/data.py`) | Computation (`src/processing/`) | Writes to `data/processed/` |
|---|---|---|
| `rebuild_clean_players` | `build_clean_players_dataset` | `all_players_data_clean.csv` |
| `rebuild_matches_goals` | `create_matches_goals_dataset` | `matches_goals_top50_last3seasons.csv` |
| `rebuild_delay_score` | `create_delay_score_dataset` | `top50_players_delay_score.csv` |
| `rebuild_clean_features` | `create_features_dataset`, `prepare_data_for_ml` | `clean_features_dataset.csv` |

Reads `data/raw/` and `data/dictionaries/`, writes **only** to `data/processed/`
(or to `--out-dir`), makes no HTTP call. Missing inputs are reported by name before any work starts.

This is the script to run after cloning, and the one to re-run after changing any
feature-engineering code.

### Create / Update Datasets (network)

Fetches the latest match data from Understat and rebuilds every artifact:

```bash
python3 -m scripts.update_data
```

This script runs both halves of the pipeline in turn:

1. `scrape()` — three network steps: refreshes the three raw CSVs, then
   `match_league_map.json`, then `team_id_mapping.json` and
   `all_team_metrics_before_match.json`.
2. `rebuild()` — the same four offline steps as `scripts.rebuild_processed`.

Both halves live in `src/pipeline/data.py`, which holds the single definition of the
step order (`SCRAPE_STEPS` and `REBUILD_STEPS`) plus `scrape()` and `rebuild()`.

> **This script overwrites `data/raw/`, which cannot currently be re-scraped.**
> Understat has been unreachable since early November 2026, so a partial run would
> replace the only working copy of the raw data with a truncated one. It also
> rewrites `match_league_map.json`, `team_id_mapping.json` and
> `all_team_metrics_before_match.json`, which come from a separate scrape of ~2900
> HTTP calls and have no other source. Use `scripts.rebuild_processed` unless you
> specifically intend to re-scrape.

### Machine Learning Workflow

Tuning, training and evaluating models:

```bash
python3 -m scripts.evaluate_models
```

This script:
1. **Loads and filters data** - Loads processed match data with engineered features, adds `reliability_score` and `delay_score`, computed from the matches played before `TEST_START` only, and keeps players with `reliability_score ≥ REL_THR`.
2. **Splits data** - Trains on the matches played before `TEST_START`, and evaluates on the later ones, like strategy 6.
3. **Tunes hyperparameters** - Finds optimal parameters for Logistic Regression, Random Forest, and XGBoost. Optimization uses F-beta score on the training set only, with 5 chronological folds: each one is validated on the matches that follow those it is trained on.
4. **Trains & evaluates models** - Trains each model with its optimal parameters and evaluates performance. Accuracy, precision and recall have a 95% confidence interval (Wilson).
5. **Optimizes threshold** - Finds the optimal probability threshold for `y_pred` and computes corresponding metrics.
6. **Saves results** - Exports the optimal parameters to `results/best_ml_params.json` and all evaluation metrics to `results/model_evaluation_results.json`.

**Run it before `scripts.predict` and `scripts.evaluate_strategies`**: both read
`results/best_ml_params.json` and stop with an explicit message if the file, or the
model they need, is missing. The file is committed, so a fresh clone can skip this
step; re-run it after changing a feature, a parameter grid or the list of models.

### Making Predictions for Future Matches

Predict whether a specific player will score in their next match.

**Setup:**
1. Open `scripts/predict.py`
2. Set the following variables:
   - `PLAYER_ID` - Target player's unique identifier
   - `MODEL_NAME` - Model to use (`logistic_regression`, `random_forest`, or `xgboost`)
   - `STARTING` - `True` if the player is in the announced starting lineup of the next match, `False` for a substitute who comes on.

**Run prediction:**

```bash
python3 -m scripts.predict
```

- The model is trained on all available data (filtered by `reliability_score ≥ REL_THR`)
- The next match is read from Understat, so this script needs the network. It stops with an explicit message if the player's team has no upcoming match, and writes no file
- Output includes prediction (1 (will score) or 0 (will not score)) and probability (confidence score between 0 and 1)

### Betting Strategies

**Assumption: the bet is placed after the lineups are announced**, about one hour before
kick-off. Every strategy bets on starting players only, and the models use `starting` as a
feature: neither is possible earlier.

Simulate and backtest betting strategies using historical data:

```bash
python3 -m scripts.evaluate_strategies
```

This script generates five result datasets:
- `results/strategy_1_5_results.csv` contains KPIs for strategies 1 to 5 (non-ML based) across various parameter configurations. They bet on the matches played from `TEST_START` on; the players and their average delay are known from the earlier ones.
- `results/strategy_6_results.csv` contains KPIs for strategy 6 (progressive stake using ML predictions) across various parameter configurations. For Strategy 6, the ML model is trained on the matches played before `TEST_START` and applied on the later ones.
- `results/strategy_risk.csv` gives the price and the capital that each strategy needs: break-even odds, longest losing run, highest stake, bankroll and return on that bankroll. It also gives the gain of the same bets with a fixed stake, with a 95% confidence interval (bootstrap, 10,000 draws).
- `results/odds_sensitivity.csv` gives the final gain of each strategy at seven odds, from 1.70 to 2.00, next to the win rate that breaks even at these odds.
- `results/baselines.csv` compares the two models of strategy 6 with rules that need no model. Each rule gets its accuracy on all the matches, and the win rate and gain of fixed-stake bets on the starting players for whom it predicts a goal. Both rates have a 95% confidence interval (Wilson).

The rules of `baselines.csv` are judged on two sets of matches (column `evaluated_on`):

| Rule | `test_period`: the matches strategy 6 bets on | `5_folds`: all the matches of the reliable players, by cross-validation |
|---|---|---|
| `all_starters`: every starting player scores | yes | yes |
| `majority_class`: the most frequent answer in the training set | yes | |
| `player_rate`: scoring rate of the player in the training set | yes | |
| Logistic regression and XGBoost | yes | twice: on players seen in training (`_seen_players`), and on players never seen (`_unseen_players`) |

A probability predicts a goal from 0.5, the break-even point at odds of 2.0. The stake is
fixed, so the gains cannot be compared with those of `strategy_6_results.csv`.

## Dashboard

Launch the Streamlit dashboard:

```bash
streamlit run src/dashboard/app.py
```

**Dashboard features:**
- "⚽ Top Scorers" - Filter by league, season, and cumulative periods to view player rankings
- "⏳ Delay Score" - Identify players in scoring droughts with customizable thresholds
