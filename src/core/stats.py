"""How far a measured rate, or a measured total, can be from the true one."""

from math import nan, sqrt
from statistics import NormalDist

import numpy as np

from src.core.config import RANDOM_STATE


def wilson_interval(successes: int, trials: int, confidence: float = 0.95) -> tuple[float, float]:
    """
    Wilson score interval of a success rate, such as the share of winning bets.

    Unlike the usual "rate +/- 1.96 standard errors", it never leaves [0, 1] and stays valid
    with few trials or a rate close to 0 or 1. Its center is pulled from the rate towards 0.5,
    all the more so as there are few trials.

    The trials are assumed independent. Without any trial, nothing is known: (nan, nan).
    """

    if trials == 0:
        return nan, nan

    rate = successes / trials
    z = NormalDist().inv_cdf((1 + confidence) / 2)  # 1.96 for 95%
    shrinkage = 1 + z**2 / trials

    center = (rate + z**2 / (2 * trials)) / shrinkage
    half_width = z * sqrt(rate * (1 - rate) / trials + z**2 / (4 * trials**2)) / shrinkage

    # At a rate of 0 or 1 the bound is exactly 0 or 1, but rounding can push it just outside
    return max(0.0, center - half_width), min(1.0, center + half_width)


def bootstrap_sums(values: np.ndarray, nb_draws: int = 10_000, seed: int = RANDOM_STATE) -> np.ndarray:
    """
    Totals that the same values could have given with other luck, such as the gain of a list of
    bets. Each draw takes as many values as there are, at random and with replacement (some come
    several times, others never), and adds them up.

    Returns the nb_draws totals: their spread shows how much the real one owes to chance.
    The values are assumed independent.
    """

    rng = np.random.default_rng(seed)
    draws = rng.choice(values, size=(nb_draws, len(values)))

    return draws.sum(axis=1)
