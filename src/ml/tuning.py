import pandas as pd
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import fbeta_score, make_scorer
from src.ml.models import get_model
from src.core.config import BETA


def run_search(pipeline, params, X, y):
    """
    Run GridSearchCV for a given pipeline and parameter grid.
    The rows of X and y must be sorted by date.
    """
    
    # Each fold is validated on the matches that follow those it is trained on, as in real use.
    # The training part grows from one fold to the next
    cv = TimeSeriesSplit(n_splits=5)
    scoring = {
        'accuracy': 'accuracy',
        'precision': 'precision',
        'recall': 'recall',
        'fbeta': make_scorer(fbeta_score, beta=BETA)
    }

    # We search best parameters based on F-BETA score
    search = GridSearchCV(
        pipeline,
        param_grid=params,
        scoring=scoring,
        refit='fbeta',
        cv=cv,
        verbose=1,
        n_jobs=-1,
    )
        
    search.fit(X, y)
        
    return search


def find_best_parameters(X_train, y_train):
    """
    Find the best parameters for each model using GridSearchCV and return the results in a DataFrame,
    along with the best parameters as {model_name: params}.
    The rows of X_train and y_train must be sorted by date.
    """

    pipelines = {
        'logistic_regression': Pipeline([('scaler', StandardScaler()), 
                                         ('model', get_model('logistic_regression', {}))]),
        'random_forest': Pipeline([('model', get_model('random_forest', {}))]),
        'xgboost': Pipeline([('model', get_model('xgboost', {}))])
    }

    param_grids = {
        'logistic_regression': {
            'model__C': [0.01, 0.1, 1, 10, 100],
            'model__penalty': ['l2'],
            'model__solver': ['lbfgs']
        },
        'random_forest': {
            'model__n_estimators': [100, 300, 500],
            'model__max_depth': [None, 5, 10, 20],
            'model__min_samples_split': [2, 5, 10],
            'model__min_samples_leaf': [1, 2, 4],
            'model__max_features': ['sqrt']
        },
        'xgboost': {
            'model__n_estimators': [100, 300],
            'model__max_depth': [3, 5, 7],
            'model__learning_rate': [0.01, 0.05, 0.1],
            'model__subsample': [0.8, 0.9, 1.0],
            'model__colsample_bytree': [0.8, 0.9, 1.0]
        }
    }

    searches = {}
    for name in pipelines:
        searches[name] = run_search(pipelines[name], param_grids[name], X_train, y_train)

    results = pd.DataFrame({
        'Model': ['LogReg', 'RandomForest', 'XGBoost'],
        'Best Params': [searches['logistic_regression'].best_params_,
                        searches['random_forest'].best_params_,
                        searches['xgboost'].best_params_],
        'F-BETA': [searches['logistic_regression'].best_score_,
                   searches['random_forest'].best_score_,
                   searches['xgboost'].best_score_]
    })

    best_params = {}
    for name in searches:
        best_params[name] = {k.replace('model__', ''): v 
                            for k, v in searches[name].best_params_.items()}

    return results, best_params
