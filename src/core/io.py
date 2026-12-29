import json
import os

from src.core.config import BEST_PARAMS_JSON, DICTS_DIR, RESULTS_DIR
from src.core.logger import get_logger

logger = get_logger(__name__)


def save_dict_json(dictionary, dict_name, directory=DICTS_DIR):
    """
    Save a dictionary as a JSON file with the specified name.
    Written to DICTS_DIR unless another directory is given (e.g. RESULTS_DIR).
    """

    filepath = f"{directory}/{dict_name}.json"
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(dictionary, f, ensure_ascii=False, indent=4)
    logger.info(f"Dictionary saved to {filepath}")


def load_dict_json(dict_name, directory=DICTS_DIR):
    """
    Load a dictionary from a JSON file with the specified name.
    Read from DICTS_DIR unless another directory is given (e.g. RESULTS_DIR).
    """

    filepath = f"{directory}/{dict_name}.json"
    with open(filepath, 'r', encoding='utf-8') as f:
        dictionary = json.load(f)
    logger.info(f"Dictionary loaded from {filepath}")

    return dictionary


def load_best_params(model_names):
    """
    Load the tuned hyperparameters, as {model_name: params}.
    Fail with an explicit message if the file, or one of model_names, is missing.
    """

    filepath = f"{RESULTS_DIR}/{BEST_PARAMS_JSON}.json"
    hint = "Run `python -m scripts.evaluate_models` first."

    if not os.path.isfile(filepath):
        raise FileNotFoundError(f"{filepath} not found. {hint}")

    best_params = load_dict_json(BEST_PARAMS_JSON, directory=RESULTS_DIR)

    missing = [name for name in model_names if name not in best_params]
    if missing:
        raise KeyError(f"No hyperparameters for {', '.join(missing)} in {filepath}. {hint}")

    return best_params
