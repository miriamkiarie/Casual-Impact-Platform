"""
test_quasi_experimental.py
=============================
Validates difference-in-differences and propensity score matching against
known true effects in simulated data, plus input validation and edge cases.
"""

import numpy as np
import pandas as pd
import pytest

from causal_impact.quasi_experimental import (
    check_parallel_trends,
    covariate_balance_improvement,
    difference_in_differences,
    estimate_propensity_scores,
    propensity_score_matching,
)


# DIFFERENCE-IN-DIFFERENCES
def _make_did_data(true_effect=5.0, n=500, seed=42):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"group": np.repeat([0, 1], n), "period": np.tile([0, 1], n)})
    df["outcome"] = (
        10 + df["period"] * 3 + df["group"] * 2 + df["group"] * df["period"] * true_effect + rng.normal(0, 2, len(df))
    )
    return df


def test_did_recovers_true_effect():
    df = _make_did_data(true_effect=5.0)
    result = difference_in_differences(df, "outcome", "group", "period")
    assert abs(result.did_estimate - 5.0) < 0.5
    assert result.p_value < 0.05


def test_did_recovers_zero_when_no_true_effect():
    df = _make_did_data(true_effect=0.0)
    result = difference_in_differences(df, "outcome", "group", "period")
    assert abs(result.did_estimate) < 0.5
    assert result.ci_lower < 0 < result.ci_upper  # CI should contain zero


def test_did_confidence_interval_contains_true_effect():
    df = _make_did_data(true_effect=5.0, n=2000)
    result = difference_in_differences(df, "outcome", "group", "period")
    assert result.ci_lower < 5.0 < result.ci_upper


def test_did_rejects_missing_columns():
    df = pd.DataFrame({"a": [1, 2], "b": [3, 4]})
    with pytest.raises(ValueError, match="Missing required"):
        difference_in_differences(df, "outcome", "group", "period")


def test_did_rejects_non_binary_group_col():
    df = _make_did_data()
    df["group"] = df["group"].replace({1: 2})  # now 0/2, not 0/1
    with pytest.raises(ValueError, match="binary"):
        difference_in_differences(df, "outcome", "group", "period")


def test_did_rejects_missing_cell_combination():
    df = _make_did_data()
    df = df[~((df["group"] == 1) & (df["period"] == 1))]  # drop one whole cell
    with pytest.raises(ValueError, match="4 group"):
        difference_in_differences(df, "outcome", "group", "period")


def test_did_warns_about_single_pre_period():
    df = _make_did_data()
    result = difference_in_differences(df, "outcome", "group", "period")
    assert result.parallel_trends_warning is not None
    assert "cannot be checked" in result.parallel_trends_warning.lower()


# PARALLEL TRENDS CHECK
def _make_multiperiod_data(slope_diff=0.0, seed=1):
    rng = np.random.default_rng(seed)
    rows = []
    for t in [-3, -2, -1, 0]:
        for g in [0, 1]:
            slope = 2.0 + (slope_diff if g == 1 else 0.0)
            for _ in range(80):
                rows.append({"time": t, "group": g, "outcome": 10 + slope * t + g * 3 + rng.normal(0, 1)})
    return pd.DataFrame(rows)


def test_parallel_trends_holds_when_slopes_match():
    df = _make_multiperiod_data(slope_diff=0.0)
    result = check_parallel_trends(df, "outcome", "group", "time", treatment_period=0)
    assert result["parallel_trends_plausible"] is True
    assert result["warning"] is None


def test_parallel_trends_flagged_when_slopes_diverge():
    df = _make_multiperiod_data(slope_diff=3.0)  # large divergence
    result = check_parallel_trends(df, "outcome", "group", "time", treatment_period=0)
    assert result["parallel_trends_plausible"] is False
    assert result["warning"] is not None


def test_parallel_trends_requires_multiple_pre_periods():
    df = pd.DataFrame({"time": [0, 0], "group": [0, 1], "outcome": [1, 2]})
    with pytest.raises(ValueError, match="at least 2"):
        check_parallel_trends(df, "outcome", "group", "time", treatment_period=1)


# PROPENSITY SCORE MATCHING
def _make_psm_data(true_effect=8.0, n=1000, seed=42):
    rng = np.random.default_rng(seed)
    age = rng.uniform(20, 70, n)
    income = rng.uniform(20000, 120000, n)
    propensity_true = 1 / (1 + np.exp(-(0.02 * (income - 60000) / 10000 + 0.01 * (age - 45))))
    treatment = (rng.uniform(0, 1, n) < propensity_true).astype(int)
    outcome = 50 + 0.0003 * income + 0.1 * age + treatment * true_effect + rng.normal(0, 5, n)
    return pd.DataFrame({"age": age, "income": income, "treatment": treatment, "outcome": outcome})


def test_psm_recovers_approximately_true_effect():
    df = _make_psm_data(true_effect=8.0)
    result = propensity_score_matching(df, "outcome", "treatment", ["age", "income"])
    # PSM with confounded selection won't be exact, but should be in a
    # reasonable neighborhood of the true effect, far closer than the
    # naive unmatched difference would be
    assert 4.0 < result.att_estimate < 12.0


def test_psm_naive_comparison_is_more_biased_than_matched():
    """Confirms PSM is actually doing something, the naive treated-vs-control
    gap (with confounding) should be further from truth than the matched estimate."""
    df = _make_psm_data(true_effect=8.0)
    naive_diff = df[df["treatment"] == 1]["outcome"].mean() - df[df["treatment"] == 0]["outcome"].mean()
    result = propensity_score_matching(df, "outcome", "treatment", ["age", "income"])
    assert abs(result.att_estimate - 8.0) < abs(naive_diff - 8.0)


def test_psm_improves_covariate_balance():
    df = _make_psm_data()
    result = propensity_score_matching(df, "outcome", "treatment", ["age", "income"])
    for col in ["age", "income"]:
        assert abs(result.mean_covariate_balance_after[col]) < abs(result.mean_covariate_balance_before[col])


def test_psm_rejects_missing_columns():
    df = pd.DataFrame({"a": [1, 2]})
    with pytest.raises(ValueError, match="Missing required"):
        propensity_score_matching(df, "outcome", "treatment", ["age"])


def test_psm_rejects_no_treated_or_no_control():
    df = _make_psm_data()
    df_all_treated = df.copy()
    df_all_treated["treatment"] = 1
    with pytest.raises(ValueError, match="at least one treated and one control"):
        propensity_score_matching(df_all_treated, "outcome", "treatment", ["age", "income"])


def test_psm_rejects_missing_covariate_values():
    df = _make_psm_data()
    df.loc[0, "age"] = np.nan
    with pytest.raises(ValueError, match="missing values"):
        propensity_score_matching(df, "outcome", "treatment", ["age", "income"])


def test_psm_raises_when_no_matches_within_caliper():
    df = _make_psm_data()
    with pytest.raises(ValueError, match="No matches found"):
        propensity_score_matching(df, "outcome", "treatment", ["age", "income"], caliper=1e-10)


def test_estimate_propensity_scores_returns_valid_probabilities():
    df = _make_psm_data()
    scores = estimate_propensity_scores(df, "treatment", ["age", "income"])
    assert len(scores) == len(df)
    assert (scores >= 0).all() and (scores <= 1).all()


def test_covariate_balance_table_structure():
    df = _make_psm_data()
    result = propensity_score_matching(df, "outcome", "treatment", ["age", "income"])
    balance_df = covariate_balance_improvement(result)
    assert set(balance_df["covariate"]) == {"age", "income"}
    assert "pct_bias_reduction" in balance_df.columns


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
