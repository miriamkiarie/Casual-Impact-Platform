"""Checks for the campaign readout. All data here is made up."""

import numpy as np
import pytest
from scipy import stats

from causal_impact.readout import difference_in_means, holm, split_check


def test_matches_scipy_welch():
    rng = np.random.default_rng(1)
    a, b = rng.normal(1, 2, 300), rng.normal(0, 1, 200)
    e = difference_in_means(a, b)
    ref = stats.ttest_ind(a, b, equal_var=False)
    ci = ref.confidence_interval(0.95)
    assert e.p_value == pytest.approx(ref.pvalue)
    assert (e.lower, e.upper) == pytest.approx((ci.low, ci.high))


def test_interval_holds_the_truth_about_95_percent_of_the_time():
    rng = np.random.default_rng(2)
    hits = 0
    for _ in range(1000):
        e = difference_in_means(rng.random(500) < 0.15, rng.random(500) < 0.10)
        hits += e.lower <= 0.05 <= e.upper
    assert 0.93 <= hits / 1000 <= 0.97


def test_split_check_flags_a_broken_split():
    assert split_check([1000, 1010, 990]) > 0.5
    assert split_check([1000, 1200, 800]) < 0.001


def test_holm_known_values():
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_too_few_people_is_refused():
    with pytest.raises(ValueError, match="at least two"):
        difference_in_means([1], [0, 1])
