# CLAUDE.md

ML/statistical pipeline predicting whether one of the top 50 European scorers will score in their next match, plus betting-strategy backtests on those predictions. Single source: Understat via `understatapi` (EPL, La Liga, Bundesliga, Serie A, Ligue 1).

## Execution guardrails

- **Never run `python -m scripts.update_data`.** Understat has been down since early November 2026; a partial scrape would overwrite `data/raw/`, the only working copy, which cannot be regenerated. To rebuild derived data use `python -m scripts.rebuild_processed`: offline, writes only to `data/processed/`.
- **`data/raw/` is off limits, with no exception**: never write to, delete or move anything under it, whatever the command and whatever approval is in force.
- For the duration of the refactor (`docs/revue/04-plan-de-refonte.md`, until chantier D is done) you have my standing approval to overwrite `data/processed/` and `results/` without asking first. `scripts.rebuild_processed --dry-run` lists the targets without writing.
- Anything that writes to `data/dictionaries/` still needs my approval first: tell me what it will overwrite and wait. Only the scraper writes there.
- `data/dictionaries/match_league_map.json`, `team_id_mapping.json` and `all_team_metrics_before_match.json` are **not** regenerable from `data/raw/`: they come from a separate scrape of ~2900 HTTP calls to a site that is down. The committed copies are the only ones. Never delete, truncate or regenerate them.
- No git command that pushes or rewrites history (`push`, `rebase`, `reset --hard`, `filter-repo`) unless I explicitly ask for it.

## Environment

The repo lives in WSL (Ubuntu) and runs on the `.venv` virtualenv there (Python 3.10). There is no usable Python on the Windows side:

```bash
wsl -d Ubuntu -- bash -lc 'cd ~/git/football-top-scorers-analysis && .venv/bin/python -m scripts.rebuild_processed --dry-run'
```

Inside WSL: `source .venv/bin/activate`, then `pip install -r requirements-lock.txt` and `pip install -e . --no-deps`. `pyproject.toml` declares the direct dependencies (soft ranges, extras `dev` and `notebooks`); the lock pins everything. A new dependency goes in both. Lint with `ruff check src scripts tests` (F rules only).

## Commands

Commands run from any folder: `src/core/config.py` builds absolute paths from `PROJECT_ROOT`. Only a relative `--out-dir` follows the current folder.

```bash
python -m scripts.rebuild_processed    # offline rebuild of data/processed/ (--dry-run lists targets, --out-dir writes elsewhere)
python -m scripts.update_data          # full scrape + rebuild (NEVER run it, see guardrails)
python -m scripts.evaluate_models      # tuning + eval of the 3 models -> the 2 JSON files in results/
python -m scripts.evaluate_strategies  # backtests strategies 1-6, measures their risk, compares the models with baselines -> the 5 CSVs in results/
python -m scripts.predict              # single-player prediction (needs network)
streamlit run src/dashboard/app.py     # dashboard
```

- **A fresh clone must run `scripts.rebuild_processed` first**: `data/processed/` is untracked, so every other command fails on a missing file. Takes seconds, no network.
- Use `python -m scripts.<name>`, never `python scripts/<name>.py`. `src` and `scripts` are installed packages: a new subfolder needs its `__init__.py`.
- `scripts/predict.py` takes no CLI arguments: edit the `PLAYER_ID`, `MODEL_NAME` and `STARTING` module constants.
- **Tests**: `pytest` (about 20 s; `-m "not slow"` skips the regression). `tests/unit/` and `tests/test_dashboard.py` (both pages, through Streamlit's `AppTest`) use hand-made data. `tests/regression/` rebuilds the four `data/processed/` files, the model metrics and the 5 CSVs of `results/` in a temp folder and compares SHA-256 with `expected_outputs.json`: update that file only in a commit that announces the change. It also fails when `results/` is out of date: re-run the evaluation, never edit `provenance.json`. Keep the `test_*.py` name for real tests.

## Data pipeline

A strictly sequential chain of files on disk, no in-memory orchestration: each step reads what the previous one wrote, so order matters and a failed step silently poisons everything downstream.

**`src/pipeline/data.py` is the authoritative ordering**, as two tables of `(label, callable, [files written])`. The scripts are thin wrappers over them; `scripts.evaluate_models`, `scripts.evaluate_strategies` and `scripts.predict` likewise wrap the module of the same name in `src/pipeline/`.

- `SCRAPE_STEPS` / `scrape()` — 3 network steps: `update_raw_data` → the 3 raw CSVs; `refresh_match_league_mapping` → `match_league_map.json`; `create_team_mappings` → `team_id_mapping.json` + `all_team_metrics_before_match.json`.
- `REBUILD_STEPS` / `rebuild()` — 4 offline steps `rebuild_*(out_dir)`, in order. Each reads its inputs (intermediates from `out_dir`), calls pure functions of `src/processing/` and writes the result: `build_clean_players_dataset` → `all_players_data_clean.csv` (dashboard only); `create_matches_goals_dataset` → `matches_goals_top50_last3seasons.csv`; `create_delay_score_dataset` → `top50_players_delay_score.csv`; `create_features_dataset` then `prepare_data_for_ml` → `clean_features_dataset.csv` (target = `scored`; it keeps the ids, to be dropped with `config.ID_COLUMNS` before training; `reliability_score` and `delay_score` are not in it: each reader adds them with `add_delay_features`).

`update_data.main()` runs `scrape()` then `rebuild()`. That reorders the original interleaved sequence; it is safe because `create_team_mappings` reads nothing from disk and every other step still follows the one it consumes — verified by dependency analysis, not by execution.

Two concepts carry the whole project:

- **Delay** (`create_matches_goals_dataset`, then `create_delay_score_dataset`): playing minutes accumulate per player (`cumulative_time`), goals are placed on that absolute timeline (`last_goal_time`), giving `time_between_goals` and `minutes_since_last_goal_before_match` — the leak-free "how long has this player gone without scoring" feature.
- **`reliability_score`** (`compute_delay_stats`, in `delay.py`; its `up_to_date` ignores the matches from that day on: `TEST_START` for `evaluate_models`, strategy 6 and the baselines, `None` = every match for `top50_players_delay_score.csv`, read by the dashboard, `predict` and strategies 1-5): `0.50·avg_delay + 0.30·std_delay + 0.20·big_drought_freq`, each min-max scaled then inverted so higher = more regular scorer. `config.REL_THR` (0.73) filters players for **both** ML training and the backtests, through the same `filter_players_by_reliability` (`src/ml/split.py`), so changing it moves every downstream number.
- `all_team_metrics_before_match.json` is keyed by `"{match_id}_{team_id}"` and holds each team's pre-match cumulative form; the feature builder joins on it for the player's team and again for the opponent.

**Tracking.** `data/raw/` and `data/dictionaries/` are committed on purpose (1-6 MB, not re-scrapable). `data/processed/` is **not** tracked — fully regenerable by `scripts.rebuild_processed`; never re-add it. `results/` **is** tracked and holds the seven published outputs (`best_ml_params.json`, `model_evaluation_results.json`, the 2 strategy CSVs, `strategy_risk.csv`, `odds_sensitivity.csv`, `baselines.csv`) and `provenance.json`, written by both evaluations through `src/pipeline/provenance.py`: commit, `src/`+`scripts/` modified or not, SHA-256 of inputs and outputs. A file that an evaluation newly reads or writes goes in its `start_run` or `save_run` list. `save_dict_json` and `load_dict_json` (`src/core/io.py`) use `DICTS_DIR` unless given `directory=RESULTS_DIR`. The tag `baseline-before-refactor` is the non-regression reference. The four offline artifacts are deterministic (rebuilt identically, 2026-11-26), which `pytest tests/regression` checks.

## ML layer

`src/ml/` is split by concern: `split.py` (the `REL_THR` filter, `train_test_split_by_date`, and `split_evaluation_window`, the only train/test window, shared by `evaluate_models`, strategy 6 and the baselines), `tuning.py` (`GridSearchCV`, 5 chronological folds, refit on F-beta: the training rows must stay sorted by date), `models.py` (factory + `train_and_predict`), `evaluation.py` (metrics with their Wilson interval, threshold search), `baselines.py` (majority class, scoring rate per player, out-of-fold predictions on players seen or never seen in training). Nothing in it reads or writes a file: `src/pipeline/` does.

- `train_and_predict` takes its hyperparameters as an argument. `scripts.predict` and strategy 6 get them from `results/best_ml_params.json` through `load_best_params`, which raises if the file or the model is missing. It cannot detect stale params: after changing features or grids, re-run `scripts.evaluate_models`, then `scripts.evaluate_strategies`. `pytest tests/regression` catches a forgotten re-run after a feature change, not after a grid change.
- `config.BETA = 0.4` makes F-beta favour precision over recall — deliberate: a false positive costs a real stake.
- `StandardScaler` is applied **only** for `logistic_regression`; tree models get raw features.

## Betting layer

`src/betting/` works on DataFrames only: `engine.py` (`run_martingale`, the only stake loop: `group_by` counts losses per player, `max_doublings=0` is a fixed stake; it does not sort, and the order of the bets of a day changes strategy 6), `strategies.py` (1-6: which bets, which stake, `odds` as an argument; 2 and 5 read a table with one row per goal and first keep one per match), `kpis.py` (one row per bet: two rows for the same player and match raise; the KPIs of the 2 strategy CSVs, and `risk_kpis`: break-even odds, bankroll, 95% interval of the same bets at a fixed stake, because redrawing the gains of a martingale would break the link between a stake and the losses before it) and `backtest.py` (the configurations compared in the 2 strategy CSVs, kept there and not in `config.py`; line names derive from them, so append new ones at the end of their list; `run_*` run the strategies once, `create_*_dataset` build each CSV from these runs; and `create_baselines_dataset`, which judges the models and the baselines at a fixed stake, each rate with its `wilson_interval` from `src/core/stats.py`). `src/pipeline/evaluate_strategies.py` reads the inputs and writes the 5 CSVs. `odds_sensitivity.csv` is deduced from the runs at `ODDS`: this only holds while neither the bets nor the stakes depend on the odds. Strategies 1-5 are non-ML (fixed stake, global and per-player martingale, delay-conditioned variants) and backtest the whole period. Strategy 6 is the only one that uses the models and the only one with a chronological split (trained before `config.TEST_START`, evaluated from that day on: `split_evaluation_window`, in `src/ml/split.py`). `compute_kpis_for_ml_strat` additionally tracks `max_consecutive_losses`, which is what actually kills a martingale.

## Conventions and known rough edges

- **Never open the project's CSVs directly.** To inspect one, write a short pandas script printing `df.shape`, `df.dtypes` and `df.head(5)`, and read its output. The files are 1-6 MB.
- **Config-first**: tunable constants (`YEAR`, `SEASONS`, `LEAGUES`, `TEST_START`, `BETA`, `REL_THR`, `RANDOM_STATE`, `MIN_PER_GOAL_FALLBACK`, `ODDS`, `ODDS_GRID`, `STAKE`, data dirs, file names) live in `src/core/config.py`. Do not hardcode them elsewhere. A module that logs declares `logger = get_logger(__name__)` (`src/core/logger.py`), so each line names its origin.
- `YEAR` is **one ahead** of the running season (2027 during 2026-27); season filters read `season >= YEAR - nb_seasons`.
- Names lie about season counts: `LAST_3_SEASONS` holds **four** seasons, `update_raw_data` passes `nb_seasons=4`, and filenames still say `last3seasons`. Filenames are constants in `config.py`; those of `data/raw/` cannot change, since the files cannot be scraped again.
- **Derived features live in one place**: `prepare_new_data_for_prediction` (inference) calls `prepare_data_for_ml` (training), so a new ratio or encoding goes in `features.py` only. A new **raw** feature still goes in two: `create_features_dataset`, and `load_new_data` in `inference.py`. `add_delay_features` serves both sides and puts its two columns at a fixed place, because random forest and XGBoost draw columns by position. `load_new_data` starts from the row of the player's last match and overwrites it field by field: a forgotten field silently keeps its old value, so `tests/unit/test_inference.py` lists every column with its expected value. `starting` is an argument there (bets are placed after the lineups are announced), never copied from the last match. `LEAGUE_COLUMNS` comes from `config.LEAGUES`; a league outside that list raises.
- Scraping is the fragile part. `create_matches_info_dataset_with_retries` absorbs Understat's spurious `InvalidMatch` rate-limit (3 attempts, 2-5 s sleep) and raises `RuntimeError` when exhausted; any other exception goes through. Either one stops `create_team_mappings` before it writes a dictionary, on purpose: skipping the league/season would replace `all_team_metrics_before_match.json` with an incomplete file. Only a season without any completed match yet is skipped. `tests/unit/test_scraping.py` checks this with a fake Understat, the only way to run this code.
- `notebooks/` is exploratory only; nothing in the pipeline imports from it.

## Answered — do not re-derive (put new open questions here)

- One protocol since C2 (2027-01-01): `evaluate_models`, strategy 6 and the `test_period` of `baselines.csv` are all cut at `TEST_START`, and the grid search only sees the matches before it. So one set of hyperparameters is enough. Since C4 the delay statistics stop there too. Accepted limit: inside the training set, a row still sees statistics that include later training matches, so the folds of the grid search are not clean, but the test is. Only the `5_folds` rows of `baselines.csv` ignore the dates, on purpose.
- `date` is a plain string everywhere (no `pd.to_datetime` in the repo), so `train_test_split_by_date` sorts text lexicographically. With the ISO format in use, that matches true chronological order.
- Random seeds are centralised since A5: `config.RANDOM_STATE` (42) is used by `models.py`, `baselines.py` (folds) and `stats.py` (bootstrap). `LogisticRegression` gets none — harmless, `lbfgs` is deterministic.
- **A full run is bit-for-bit reproducible on this machine**, despite `n_jobs=-1` in `GridSearchCV` and `XGBClassifier`: measured in chantier A0 (2026-12-15), two successive runs of `rebuild_processed`, `evaluate_strategies`, `evaluate_models`, `evaluate_strategies` gave byte-identical `data/processed/`, `results/` and `best_ml_params.json`. Two runs on one machine (8 cores): not a cross-machine guarantee. `tests/regression/` checks all of it except the grid search.
- `clean_features_dataset.csv` has a single producer, `rebuild_clean_features`, and three readers: `evaluate_models`, `evaluate_strategies` and `predict`. Until C2, `evaluate_strategies` computed it a second time in memory; reading the file instead gives the same results byte for byte (2027-01-01).

## Working with me

- Answer me in French. Code, identifiers and comments stay in English.
- No opportunistic refactoring: touch only what I asked for. If you spot something else worth fixing, mention it and move on.
- Scripts in `scripts/` are entry points: `main()` and argument parsing only. Logic, orchestration and anything worth testing or reusing belongs in `src/`.
- This project is also how I learn. Prefer solutions I can understand and explain back, and tell me when you rule out a more idiomatic but more opaque option.
- Keep this file under 100 lines.

@CONTEXTE-PERSO.md
