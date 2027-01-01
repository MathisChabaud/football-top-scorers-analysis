"""Wilson interval, against published values."""

from math import isnan

import pytest

from src.core.stats import wilson_interval


# Newcombe (1998), "Two-sided confidence intervals for the single proportion", table I, method 3
@pytest.mark.parametrize("successes, trials, low, high", [
    (81, 263, 0.2553, 0.3662),
    (15, 148, 0.0624, 0.1605),
    (0, 20, 0.0000, 0.1611),
    (1, 29, 0.0061, 0.1718),
])
def test_published_values(successes, trials, low, high):
    assert wilson_interval(successes, trials) == pytest.approx((low, high), abs=5e-5)


# Without clipping, rounding gives a bound below 0 for 0 wins out of 21, and above 1 for 26 out of 26
@pytest.mark.parametrize("trials", [1, 12, 21, 26, 151])
def test_the_interval_contains_the_rate_and_stays_between_0_and_1(trials):
    for successes in range(trials + 1):
        low, high = wilson_interval(successes, trials)

        assert 0 <= low < high <= 1
        # Tolerance: with only wins, the upper bound is 1 up to rounding
        assert low - 1e-12 <= successes / trials <= high + 1e-12


def test_wins_and_losses_mirror_each_other():
    low, high = wilson_interval(11, 12)
    low_of_losses, high_of_losses = wilson_interval(1, 12)

    assert (low, high) == pytest.approx((1 - high_of_losses, 1 - low_of_losses))


def test_more_confidence_gives_a_wider_interval():
    low, high = wilson_interval(80, 151)
    low_99, high_99 = wilson_interval(80, 151, confidence=0.99)

    assert low_99 < low < high < high_99


def test_without_any_trial_nothing_is_known():
    assert all(isnan(bound) for bound in wilson_interval(0, 0))
