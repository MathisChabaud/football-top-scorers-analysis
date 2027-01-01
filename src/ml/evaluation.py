import numpy as np
from sklearn.metrics import accuracy_score, fbeta_score, precision_score, recall_score
from src.ml.split import split_evaluation_window
from src.ml.tuning import find_best_parameters
from src.ml.models import train_and_predict
from src.core.config import BETA, ID_COLUMNS
from src.core.logger import get_logger
from src.core.stats import wilson_interval

logger = get_logger(__name__)


def evaluate_predictions(y_test, y_pred):
    """
    Evaluate the predictions using accuracy, precision, recall, and F-beta score.
    The first three are proportions: each one comes with its 95% interval. The F-beta score is not
    a proportion, so it has none.
    """

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    fbeta = fbeta_score(y_test, y_pred, beta=BETA)

    nb_right = (y_test == y_pred).sum()
    nb_goals_predicted = (y_pred == 1).sum()
    nb_goals = (y_test == 1).sum()
    nb_goals_found = ((y_test == 1) & (y_pred == 1)).sum()

    acc_low, acc_high = wilson_interval(nb_right, len(y_test))
    prec_low, prec_high = wilson_interval(nb_goals_found, nb_goals_predicted)
    rec_low, rec_high = wilson_interval(nb_goals_found, nb_goals)

    return {
        "accuracy": acc, "accuracy_low": acc_low, "accuracy_high": acc_high,
        "precision": prec, "precision_low": prec_low, "precision_high": prec_high,
        "recall": rec, "recall_low": rec_low, "recall_high": rec_high,
        "fbeta": fbeta,
    }


def find_best_threshold(y_true, y_proba):
    """
    Find the best threshold for converting probabilities to binary predictions based on F-beta score.
    """

    thresholds = np.arange(0, 1, 0.01)
    scores = [fbeta_score(y_true, (y_proba >= t).astype(int), beta=BETA) for t in thresholds]
    best_idx = np.argmax(scores)
    best_threshold = thresholds[best_idx]

    y_pred_optimal = (y_proba >= best_threshold).astype(int)
    metrics = evaluate_predictions(y_true, y_pred_optimal)

    return best_threshold, metrics


def models_evaluation(df_features, params=None):
    """
    Evaluate the performance of different models on the given features (ids included, they are dropped here).
    Return (results, best_params) and write nothing.

    params: dict, {model_name: hyperparameters}. If None, run the grid search on the training set (about 2 min).
    """
    
    # Matches of the reliable players, cut at TEST_START: the same window as strategy 6
    X_train, X_test, y_train, y_test = split_evaluation_window(df_features)
    X_train = X_train.drop(columns=ID_COLUMNS)
    X_test = X_test.drop(columns=ID_COLUMNS)

    # Compute the best parameters on the training set for each model, unless they are given
    if params is None:
        _, best_params = find_best_parameters(X_train, y_train)
    else:
        best_params = params

    # Train and predict with each model
    y_lr, y_proba_lr = train_and_predict(X_train, y_train, X_test, "logistic_regression", best_params["logistic_regression"])
    y_rf, y_proba_rf = train_and_predict(X_train, y_train, X_test, "random_forest", best_params["random_forest"])
    y_xgb, y_proba_xgb = train_and_predict(X_train, y_train, X_test, "xgboost", best_params["xgboost"])

    # Evaluate predictions for each model
    metrics_lr = evaluate_predictions(y_test, y_lr)
    metrics_rf = evaluate_predictions(y_test, y_rf)
    metrics_xgb = evaluate_predictions(y_test, y_xgb)

    logger.info(f"Logistic Regression - Accuracy: {metrics_lr['accuracy']:.2f}, Precision: {metrics_lr['precision']:.2f}, Recall: {metrics_lr['recall']:.2f}, F-BETA: {metrics_lr['fbeta']:.2f}")
    logger.info(f"Random Forest - Accuracy: {metrics_rf['accuracy']:.2f}, Precision: {metrics_rf['precision']:.2f}, Recall: {metrics_rf['recall']:.2f}, F-BETA: {metrics_rf['fbeta']:.2f}")
    logger.info(f"XGBoost - Accuracy: {metrics_xgb['accuracy']:.2f}, Precision: {metrics_xgb['precision']:.2f}, Recall: {metrics_xgb['recall']:.2f}, F-BETA: {metrics_xgb['fbeta']:.2f}")

    # Find the best threshold for each model and evaluate the metrics at that threshold
    thr_lr, scores_lr = find_best_threshold(y_test, y_proba_lr)
    thr_rf, scores_rf = find_best_threshold(y_test, y_proba_rf)
    thr_xgb, scores_xgb = find_best_threshold(y_test, y_proba_xgb)

    logger.info(f"Logistic Regression - Best Threshold: {thr_lr:.2f}, Accuracy: {scores_lr['accuracy']:.2f}, Precision: {scores_lr['precision']:.2f}, Recall: {scores_lr['recall']:.2f}, F-BETA: {scores_lr['fbeta']:.2f}")
    logger.info(f"Random Forest - Best Threshold: {thr_rf:.2f}, Accuracy: {scores_rf['accuracy']:.2f}, Precision: {scores_rf['precision']:.2f}, Recall: {scores_rf['recall']:.2f}, F-BETA: {scores_rf['fbeta']:.2f}")
    logger.info(f"XGBoost - Best Threshold: {thr_xgb:.2f}, Accuracy: {scores_xgb['accuracy']:.2f}, Precision: {scores_xgb['precision']:.2f}, Recall: {scores_xgb['recall']:.2f}, F-BETA: {scores_xgb['fbeta']:.2f}")

    results = {
        "logistic_regression": {"metrics": metrics_lr, "best_threshold": thr_lr, "threshold_metrics": scores_lr},
        "random_forest": {"metrics": metrics_rf, "best_threshold": thr_rf, "threshold_metrics": scores_rf},
        "xgboost": {"metrics": metrics_xgb, "best_threshold": thr_xgb, "threshold_metrics": scores_xgb}
    }

    return results, best_params
