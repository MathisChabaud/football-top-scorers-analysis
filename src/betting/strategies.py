import pandas as pd
import numpy as np
from src.betting.engine import aggregate_daily, run_martingale
from src.betting.kpis import compute_kpis, compute_kpis_for_ml_strat
from src.ml.models import train_and_predict
from src.ml.split import train_test_split_by_date
from src.core.config import ODDS, REL_THR


def select_reliable_player_lines(df_matches: pd.DataFrame, df_delay_score: pd.DataFrame) -> pd.DataFrame:
    """
    Select only the lines of players with a reliability score above the threshold.
    """

    df_score = df_delay_score[df_delay_score["reliability_score"] >= REL_THR].copy()
    ids_top_n = df_score["player_id"].tolist()
    df_matches = df_matches[df_matches["player_id"].isin(ids_top_n)].copy()

    return df_matches


def prepare_bets(df_matches: pd.DataFrame, df_delay_score: pd.DataFrame) -> pd.DataFrame:
    """
    Lines of the reliable players in the order of the bets, with the "scored" column read by the engine.
    """

    df_matches = select_reliable_player_lines(df_matches, df_delay_score)
    df_matches = df_matches.sort_values(["date", "player_id"])
    df_matches["scored"] = (df_matches["goals"] > 0).astype(int)

    return df_matches


def add_cumulative_gain(df_matches: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Last step of every strategy: returns the bets with their cumulative gain, and the gains by day.
    """

    df_matches["cumulative_gain"] = df_matches["gain"].cumsum()

    return df_matches, aggregate_daily(df_matches)


def select_bets_on_delay(df_matches_goals: pd.DataFrame, bet_after_avg_delay: bool, delay_prop: float) -> pd.Series:
    """
    True for the starting players who
    - have waited for a goal at least delay_prop times their average delay (if bet_after_avg_delay is True).
    - have waited at most that long (if bet_after_avg_delay is False).
    """

    is_starting = df_matches_goals["position"] != "Sub"
    delay_threshold = df_matches_goals["avg_delay"] * delay_prop
    is_overdue = df_matches_goals["minutes_since_last_goal_before_match"] >= delay_threshold
    # Not the opposite of is_overdue: when the player has not scored yet, the wait can be unknown (NaN), and both are False
    is_not_overdue = df_matches_goals["minutes_since_last_goal_before_match"] <= delay_threshold

    return is_starting & (is_overdue if bet_after_avg_delay else is_not_overdue)


def bet_on_delay(
    df_matches_goals: pd.DataFrame,
    df_delay_score: pd.DataFrame,
    bet_after_avg_delay: bool,
    delay_prop: float,
    max_doublings: int | None,
    odds: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Strategies 2 and 5, which only differ by max_doublings: fixed stake or by-player martingale.
    """

    df_matches_goals = prepare_bets(df_matches_goals, df_delay_score)
    df_matches_goals["avg_delay"] = df_matches_goals["player_id"].map(
        df_delay_score.set_index("player_id")["avg_delay"]
    )

    bet_mask = select_bets_on_delay(df_matches_goals, bet_after_avg_delay, delay_prop)
    df_matches_goals = run_martingale(
        df_matches_goals, bet_mask, group_by="player_id", max_doublings=max_doublings, odds=odds
    )

    # There is one line per goal. If a player scores multiple goals in a match, we win only one bet:
    # its gain is shared between the lines. Its stake is repeated on each of them, so the KPIs count it several times.
    first_line = df_matches_goals.groupby(["player_id", "match_id"])[["stake", "gain"]].transform("first")
    df_matches_goals["stake"] = first_line["stake"]
    df_matches_goals["gain"] = np.where(
        df_matches_goals["goals"] >= 2,
        first_line["gain"] / df_matches_goals["goals"],
        df_matches_goals["gain"]
    )

    return add_cumulative_gain(df_matches_goals)


def strategy_1(
    df_matches: pd.DataFrame, df_delay_score: pd.DataFrame, odds: float = ODDS
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Strategy 1: Bet on all starting players, with a fixed stake.
    """

    df_matches = prepare_bets(df_matches, df_delay_score)
    df_matches = run_martingale(df_matches, df_matches["position"] != "Sub", max_doublings=0, odds=odds)

    return add_cumulative_gain(df_matches)


def strategy_2(
    df_matches_goals: pd.DataFrame,
    df_delay_score: pd.DataFrame,
    bet_after_avg_delay: bool = True,
    delay_prop: float = 1.0,
    odds: float = ODDS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Strategy 2: Bet on starting players who 
    - have exceeded their average minutes per goal by a factor of delay_prop (if bet_after_avg_delay is True).
    - have not exceeded their average minutes per goal by a factor of delay_prop (if bet_after_avg_delay is False).
    Fixed stake.
    """

    return bet_on_delay(df_matches_goals, df_delay_score, bet_after_avg_delay, delay_prop, max_doublings=0, odds=odds)


def strategy_3(
    df_matches: pd.DataFrame, df_delay_score: pd.DataFrame, odds: float = ODDS
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Strategy 3: Global martingale strategy on starting players. Double the stake after each loss.
    """

    df_matches = prepare_bets(df_matches, df_delay_score)
    df_matches = run_martingale(df_matches, df_matches["position"] != "Sub", odds=odds)

    return add_cumulative_gain(df_matches)


def strategy_4(
    df_matches: pd.DataFrame, df_delay_score: pd.DataFrame, odds: float = ODDS
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Strategy 4: By-player martingale strategy on starting players.
    Double the stake after each loss for each player.
    """

    df_matches = prepare_bets(df_matches, df_delay_score)
    df_matches = run_martingale(df_matches, df_matches["position"] != "Sub", group_by="player_id", odds=odds)

    return add_cumulative_gain(df_matches)


def strategy_5(
    df_matches_goals: pd.DataFrame,
    df_delay_score: pd.DataFrame,
    bet_after_avg_delay: bool = True,
    delay_prop: float = 1.0,
    odds: float = ODDS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Strategy 5: By-player martingale strategy with delay condition.
    - If bet_after_avg_delay is True, we bet on players who have exceeded their average minutes per goal by a factor of delay_prop.
    - If bet_after_avg_delay is False, we bet on players who have not exceeded their average minutes per goal by a factor of delay_prop.
    """

    return bet_on_delay(df_matches_goals, df_delay_score, bet_after_avg_delay, delay_prop, max_doublings=None, odds=odds)


def strategy_6(
    df_features_with_ids: pd.DataFrame,
    model_name: str,
    params: dict,
    threshold: float = 0.5,
    odds: float = ODDS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Strategy 6: Global martingale strategy with model predictions.
    We bet only if the player is a starting player and the model predicts a goal, which means that
    the predicted probability of scoring is above the threshold.

    model_name can be "logistic_regression", "random_forest" or "xgboost".
    params: dict, hyperparameters of this model.
    """

    # Select only reliable player lines
    df_features_with_ids = df_features_with_ids[df_features_with_ids["reliability_score"] >= REL_THR].reset_index(drop=True)
    
    # Train-test split by date (test set is the last 20% of the matches)
    X_train, X_test, y_train, y_test = train_test_split_by_date(df_features_with_ids, train_ratio=0.8)
    X_train_for_fit =  X_train.drop(columns=['match_id', 'date', 'player_id'])
    X_test_for_predict = X_test.drop(columns=['match_id', 'date', 'player_id'])

    y, y_proba = train_and_predict(X_train_for_fit, y_train, X_test_for_predict, model_name, params)

    # Create a dataframe with the matches, the true labels, the predicted probabilities and the predicted labels
    df_matches = pd.concat([X_test, y_test], axis=1)
    df_matches['y_proba'] = y_proba
    df_matches['y_custom'] = (df_matches['y_proba'] >= threshold).astype(int)

    # Not sorted by player like the other strategies: the bets of a day keep the order of the split
    bet_mask = (df_matches["starting"] == 1) & (df_matches["y_custom"] == 1)
    df_matches = run_martingale(df_matches, bet_mask, odds=odds)

    return add_cumulative_gain(df_matches)


def create_results_dataset(df_matches, df_matches_goals, df_delay_score):
    """
    Create a dataset with the results of the different strategies and parameters choices (no ML).
    """

    df_matches = df_matches.rename(columns={"id":"match_id"})

    results = []
    df, df_days = strategy_1(df_matches, df_delay_score)
    kpis = compute_kpis(df, df_days)
    results.append({"strategy": "strategy_1", **kpis})
    df, df_days = strategy_2(df_matches_goals, df_delay_score, bet_after_avg_delay=True, delay_prop=1.0)
    kpis = compute_kpis(df, df_days)
    results.append({"strategy": "strategy_2_1", **kpis})
    df, df_days = strategy_2(df_matches_goals, df_delay_score, bet_after_avg_delay=False, delay_prop=1.0)
    kpis = compute_kpis(df, df_days)
    results.append({"strategy": "strategy_2_2", **kpis})
    df, df_days = strategy_3(df_matches, df_delay_score)
    kpis = compute_kpis(df, df_days)
    results.append({"strategy": "strategy_3", **kpis})
    df, df_days = strategy_4(df_matches, df_delay_score)
    kpis = compute_kpis(df, df_days)
    results.append({"strategy": "strategy_4", **kpis})
    df, df_days = strategy_5(df_matches_goals, df_delay_score, bet_after_avg_delay=True, delay_prop=1.0)
    kpis = compute_kpis(df, df_days)
    results.append({"strategy": "strategy_5_1", **kpis})
    df, df_days = strategy_5(df_matches_goals, df_delay_score, bet_after_avg_delay=False, delay_prop=1.0)
    kpis = compute_kpis(df, df_days)
    results.append({"strategy": "strategy_5_2", **kpis})
    df, df_days = strategy_5(df_matches_goals, df_delay_score, bet_after_avg_delay=False, delay_prop=1.5)
    kpis = compute_kpis(df, df_days)
    results.append({"strategy": "strategy_5_3", **kpis})

    return pd.DataFrame(results)


def create_results_dataset_for_ml_strat(df_features_with_ids, best_params):
    """
    Create a dataset with the results of the different parameters choices for strategy 6 (ML).

    best_params: dict, {model name: hyperparameters}.
    """

    params_lr, params_xgb = best_params["logistic_regression"], best_params["xgboost"]

    results = []
    df, df_days = strategy_6(df_features_with_ids, model_name="logistic_regression", params=params_lr, threshold=0)
    kpis = compute_kpis_for_ml_strat(df, df_days)
    results.append({"strategy": "strategy_6_noML", **kpis})
    df, df_days = strategy_6(df_features_with_ids, model_name="logistic_regression", params=params_lr, threshold=0.5)
    kpis = compute_kpis_for_ml_strat(df, df_days)
    results.append({"strategy": "strategy_6_lr_0.5", **kpis})
    df, df_days = strategy_6(df_features_with_ids, model_name="logistic_regression", params=params_lr, threshold=0.53)
    kpis = compute_kpis_for_ml_strat(df, df_days)
    results.append({"strategy": "strategy_6_lr_0.53", **kpis})
    df, df_days = strategy_6(df_features_with_ids, model_name="logistic_regression", params=params_lr, threshold=0.55)
    kpis = compute_kpis_for_ml_strat(df, df_days)
    results.append({"strategy": "strategy_6_lr_0.55", **kpis})
    df, df_days = strategy_6(df_features_with_ids, model_name="logistic_regression", params=params_lr, threshold=0.6)
    kpis = compute_kpis_for_ml_strat(df, df_days)
    results.append({"strategy": "strategy_6_lr_0.6", **kpis})
    df, df_days = strategy_6(df_features_with_ids, model_name="logistic_regression", params=params_lr, threshold=0.65)
    kpis = compute_kpis_for_ml_strat(df, df_days)
    results.append({"strategy": "strategy_6_lr_0.65", **kpis})
    df, df_days = strategy_6(df_features_with_ids, model_name="xgboost", params=params_xgb, threshold=0.5)
    kpis = compute_kpis_for_ml_strat(df, df_days)
    results.append({"strategy": "strategy_6_xgb_0.5", **kpis})
    df, df_days = strategy_6(df_features_with_ids, model_name="xgboost", params=params_xgb, threshold=0.53)
    kpis = compute_kpis_for_ml_strat(df, df_days)
    results.append({"strategy": "strategy_6_xgb_0.53", **kpis})
    df, df_days = strategy_6(df_features_with_ids, model_name="xgboost", params=params_xgb, threshold=0.55)
    kpis = compute_kpis_for_ml_strat(df, df_days)
    results.append({"strategy": "strategy_6_xgb_0.55", **kpis})
    df, df_days = strategy_6(df_features_with_ids, model_name="xgboost", params=params_xgb, threshold=0.6)
    kpis = compute_kpis_for_ml_strat(df, df_days)
    results.append({"strategy": "strategy_6_xgb_0.6", **kpis})
    df, df_days = strategy_6(df_features_with_ids, model_name="xgboost", params=params_xgb, threshold=0.65)
    kpis = compute_kpis_for_ml_strat(df, df_days)
    results.append({"strategy": "strategy_6_xgb_0.65", **kpis})

    return pd.DataFrame(results)
