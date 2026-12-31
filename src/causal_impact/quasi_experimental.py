"""
quasi_experimental.py
========================
Methods for estimating causal effects when TRUE randomization isn't
available, e.g. a retention campaign already launched without a proper
holdout, or treatment assignment was driven by business rules rather
than a coin flip.

Two methods, each addressing a different failure mode of naive
"compare treated vs untreated" comparisons:

  1. Difference-in-Differences (DiD): controls for PRE-EXISTING TRENDS.
     Useful when treated and control groups were already diverging
     before treatment even started, DiD removes that baseline drift.

  2. Propensity Score Matching (PSM): controls for SELECTION BIAS.
     Useful when treated and untreated customers differ systematically
     on observed characteristics (e.g. only high-value customers got
     the campaign), PSM matches treated units to similar untreated
     ones before comparing outcomes.

The formulas are written out here and checked against known answers and simulation in the tests.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


# 1. DIFFERENCE-IN-DIFFERENCES
@dataclass
class DiDResult:
    """Result of a difference-in-differences estimate."""

    treated_pre_mean: float
    treated_post_mean: float
    control_pre_mean: float
    control_post_mean: float
    treated_change: float
    control_change: float
    did_estimate: float  # the causal effect estimate
    std_error: float
    t_statistic: float
    p_value: float
    ci_lower: float
    ci_upper: float
    parallel_trends_warning: str | None


def difference_in_differences(
    df: pd.DataFrame,
    outcome_col: str,
    group_col: str,  # 1 = treated, 0 = control
    period_col: str,  # 1 = post, 0 = pre
    alpha: float = 0.05,
) -> DiDResult:
    """
    Estimate the causal effect of treatment using difference-in-differences.

    DiD estimate = (treated_post - treated_pre) - (control_post - control_pre)

    This removes any effect that was already trending in BOTH groups
    before treatment, e.g. if churn was falling for everyone due to a
    seasonal effect, naively comparing treated-post vs control-post would
    wrongly credit the campaign for some of that general improvement.
    DiD nets out exactly that shared trend, isolating treatment's own effect.

    CRITICAL ASSUMPTION (the "parallel trends" assumption): absent
    treatment, the treated and control groups would have moved in
    PARALLEL over time. This cannot be tested directly post-treatment (we
    never observe the counterfactual), but it CAN and SHOULD be checked
    using PRE-treatment data across multiple periods if available, see
    check_parallel_trends() below. This function raises a clear warning
    if only a single pre-period is available, since with just two time
    points there is no way to detect a pre-existing trend divergence at all.
    """
    required = {outcome_col, group_col, period_col}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    for col, name in [(group_col, "group_col"), (period_col, "period_col")]:
        unique_vals = set(df[col].dropna().unique())
        if not unique_vals.issubset({0, 1}):
            raise ValueError(f"'{name}' ({col}) must be binary 0/1, found: {unique_vals}")

    cells = df.groupby([group_col, period_col])[outcome_col].agg(["mean", "std", "count"])

    try:
        treated_pre = cells.loc[(1, 0)]
        treated_post = cells.loc[(1, 1)]
        control_pre = cells.loc[(0, 0)]
        control_post = cells.loc[(0, 1)]
    except KeyError as e:
        raise ValueError(
            f"Data must contain all 4 group×period combinations (treated/control × pre/post). Missing combination: {e}"
        ) from e

    treated_change = treated_post["mean"] - treated_pre["mean"]
    control_change = control_post["mean"] - control_pre["mean"]
    did_estimate = treated_change - control_change

    # Standard error of the DiD estimate (sum of 4 independent sample means' variances)
    var_sum = (
        treated_pre["std"] ** 2 / treated_pre["count"]
        + treated_post["std"] ** 2 / treated_post["count"]
        + control_pre["std"] ** 2 / control_pre["count"]
        + control_post["std"] ** 2 / control_post["count"]
    )
    se = np.sqrt(var_sum)
    t_stat = did_estimate / se if se > 0 else 0.0
    df_resid = treated_pre["count"] + treated_post["count"] + control_pre["count"] + control_post["count"] - 4
    p_value = float(2 * (1 - stats.t.cdf(abs(t_stat), df_resid)))

    t_crit = stats.t.ppf(1 - alpha / 2, df_resid)
    ci_lower = did_estimate - t_crit * se
    ci_upper = did_estimate + t_crit * se

    warning = None
    if "pre_period_id" not in df.columns:
        warning = (
            "Only a single pre-treatment period was used. The parallel-trends "
            "assumption CANNOT be checked with just two time points, if you "
            "have multiple pre-treatment periods available, use "
            "check_parallel_trends() before trusting this estimate."
        )

    return DiDResult(
        treated_pre_mean=float(treated_pre["mean"]),
        treated_post_mean=float(treated_post["mean"]),
        control_pre_mean=float(control_pre["mean"]),
        control_post_mean=float(control_post["mean"]),
        treated_change=float(treated_change),
        control_change=float(control_change),
        did_estimate=float(did_estimate),
        std_error=float(se),
        t_statistic=float(t_stat),
        p_value=p_value,
        ci_lower=float(ci_lower),
        ci_upper=float(ci_upper),
        parallel_trends_warning=warning,
    )


def check_parallel_trends(
    df: pd.DataFrame,
    outcome_col: str,
    group_col: str,
    time_col: str,
    treatment_period: float,
) -> dict:
    """
    Check the parallel-trends assumption using MULTIPLE pre-treatment
    periods: do treated and control groups show similar trends BEFORE
    treatment occurs? A significant pre-treatment divergence is evidence
    AGAINST the validity of a DiD estimate (the groups were already on
    different paths, so attributing the post-treatment gap entirely to
    treatment would be wrong).

    Returns the pre-treatment trend slope for each group and a formal
    test of whether those slopes differ significantly.
    """
    pre_df = df[df[time_col] < treatment_period].copy()
    if pre_df[time_col].nunique() < 2:
        raise ValueError(
            "Need at least 2 distinct pre-treatment time periods to check "
            "parallel trends, only one was found in the data."
        )

    slopes = {}
    for group_val in [0, 1]:
        group_df = pre_df[pre_df[group_col] == group_val]
        if len(group_df) < 2:
            continue
        slope, intercept, r, p, se = stats.linregress(group_df[time_col], group_df[outcome_col])
        slopes[group_val] = {"slope": slope, "se": se, "r_squared": r**2}

    if 0 not in slopes or 1 not in slopes:
        raise ValueError("Insufficient pre-treatment data in one or both groups.")

    slope_diff = slopes[1]["slope"] - slopes[0]["slope"]
    se_diff = np.sqrt(slopes[1]["se"] ** 2 + slopes[0]["se"] ** 2)
    t_stat = slope_diff / se_diff if se_diff > 0 else 0.0
    p_value = float(2 * (1 - stats.norm.cdf(abs(t_stat))))

    return {
        "treated_pre_slope": slopes[1]["slope"],
        "control_pre_slope": slopes[0]["slope"],
        "slope_difference": slope_diff,
        "p_value": p_value,
        "parallel_trends_plausible": p_value > 0.05,
        "warning": None
        if p_value > 0.05
        else (
            "Pre-treatment trends differ significantly (p < 0.05), the "
            "parallel trends assumption is questionable. DiD estimates "
            "should be interpreted with caution."
        ),
    }


# 2. PROPENSITY SCORE MATCHING
@dataclass
class PSMResult:
    """Result of propensity score matching."""

    n_treated: int
    n_control_pool: int
    n_matched_pairs: int
    att_estimate: float  # Average Treatment effect on the Treated
    std_error: float
    t_statistic: float
    p_value: float
    ci_lower: float
    ci_upper: float
    mean_covariate_balance_before: dict
    mean_covariate_balance_after: dict
    matched_data: pd.DataFrame


def estimate_propensity_scores(
    df: pd.DataFrame,
    treatment_col: str,
    covariate_cols: list[str],
    random_state: int = 42,
) -> np.ndarray:
    """
    Fit a logistic regression predicting treatment assignment from observed
    covariates, the propensity score is each unit's predicted probability
    of having received treatment, given what we observed about them.

    Two units with similar propensity scores looked similarly likely to
    receive treatment based on observables, even if one did and one didn't -
    matching on this score approximates comparing "similar" units.
    """
    X = df[covariate_cols].copy()
    if X.isnull().any().any():
        raise ValueError(f"Covariates contain missing values: {covariate_cols}")

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = LogisticRegression(random_state=random_state, max_iter=1000)
    model.fit(X_scaled, df[treatment_col])

    return model.predict_proba(X_scaled)[:, 1]


def propensity_score_matching(
    df: pd.DataFrame,
    outcome_col: str,
    treatment_col: str,
    covariate_cols: list[str],
    caliper: float = 0.05,
    alpha: float = 0.05,
    random_state: int = 42,
) -> PSMResult:
    """
    Match each treated unit to its nearest-propensity-score control (1:1
    nearest-neighbor matching within a caliper), then compare outcomes
    among matched pairs only, this approximates what a randomized
    experiment would have shown, by comparing treated units only to
    controls who looked similar on observed characteristics.

    `caliper` bounds how close a match must be (in propensity-score units)
    to be accepted, prevents matching units that are too dissimilar just
    because they're the "closest available" option.
    """
    required = {outcome_col, treatment_col} | set(covariate_cols)
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df = df.copy().reset_index(drop=True)

    # Check BEFORE fitting propensity scores, sklearn's LogisticRegression
    # fails with an opaque "needs at least 2 classes" error if treatment_col
    # has only one value, which is harder to debug than a clear message here.
    n_treated_check = (df[treatment_col] == 1).sum()
    n_control_check = (df[treatment_col] == 0).sum()
    if n_treated_check == 0 or n_control_check == 0:
        raise ValueError(
            f"Need at least one treated and one control unit. Found "
            f"{n_treated_check} treated, {n_control_check} control."
        )

    df["_propensity_score"] = estimate_propensity_scores(df, treatment_col, covariate_cols, random_state)

    treated = df[df[treatment_col] == 1].copy()
    control = df[df[treatment_col] == 0].copy()

    # Covariate balance BEFORE matching
    balance_before = {col: float(treated[col].mean() - control[col].mean()) for col in covariate_cols}

    # Greedy nearest-neighbor matching within caliper, without replacement
    control_remaining = control.copy()
    matched_pairs = []

    for _, t_row in treated.sort_values("_propensity_score").iterrows():
        if control_remaining.empty:
            break
        diffs = (control_remaining["_propensity_score"] - t_row["_propensity_score"]).abs()
        best_idx = diffs.idxmin()
        if diffs.loc[best_idx] <= caliper:
            matched_pairs.append((t_row.name, best_idx))
            control_remaining = control_remaining.drop(best_idx)

    if len(matched_pairs) == 0:
        raise ValueError(
            f"No matches found within caliper={caliper}. Try a larger caliper "
            f"or check that treated/control propensity score distributions overlap."
        )

    treated_idx = [p[0] for p in matched_pairs]
    control_idx = [p[1] for p in matched_pairs]

    matched_treated = df.loc[treated_idx]
    matched_control = df.loc[control_idx]
    matched_data = pd.concat([matched_treated, matched_control])

    # Covariate balance AFTER matching, should be much closer to zero than before
    balance_after = {col: float(matched_treated[col].mean() - matched_control[col].mean()) for col in covariate_cols}

    # Average Treatment effect on the Treated (paired comparison)
    diffs = matched_treated[outcome_col].values - matched_control[outcome_col].values
    att = float(diffs.mean())
    se = float(diffs.std(ddof=1) / np.sqrt(len(diffs))) if len(diffs) > 1 else np.nan
    t_stat = att / se if se > 0 else 0.0
    dof = len(diffs) - 1
    p_value = float(2 * (1 - stats.t.cdf(abs(t_stat), dof))) if dof > 0 else np.nan

    t_crit = stats.t.ppf(1 - alpha / 2, dof) if dof > 0 else np.nan
    ci_lower = att - t_crit * se if dof > 0 else np.nan
    ci_upper = att + t_crit * se if dof > 0 else np.nan

    return PSMResult(
        n_treated=len(treated),
        n_control_pool=len(control),
        n_matched_pairs=len(matched_pairs),
        att_estimate=att,
        std_error=se,
        t_statistic=t_stat,
        p_value=p_value,
        ci_lower=ci_lower,
        ci_upper=ci_upper,
        mean_covariate_balance_before=balance_before,
        mean_covariate_balance_after=balance_after,
        matched_data=matched_data,
    )


def covariate_balance_improvement(result: PSMResult) -> pd.DataFrame:
    """
    Summarize how much matching improved covariate balance, the standard
    diagnostic table for judging whether PSM actually worked, not just
    whether it ran without error.
    """
    rows = []
    for col in result.mean_covariate_balance_before:
        before = result.mean_covariate_balance_before[col]
        after = result.mean_covariate_balance_after[col]
        pct_reduction = (1 - abs(after) / abs(before)) * 100 if before != 0 else np.nan
        rows.append(
            {
                "covariate": col,
                "diff_before_matching": round(before, 4),
                "diff_after_matching": round(after, 4),
                "pct_bias_reduction": round(pct_reduction, 1),
            }
        )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    # Did smoke test
    np.random.seed(42)
    n = 500
    did_df = pd.DataFrame(
        {
            "group": np.repeat([0, 1], n),
            "period": np.tile([0, 1], n),
        }
    )
    # Both groups trend up over time by the same baseline amount; treated
    # gets an EXTRA +5 boost in period 1 only
    did_df["outcome"] = (
        10
        + did_df["period"] * 3  # shared time trend
        + did_df["group"] * 2  # baseline group difference (fine for DiD)
        + did_df["group"] * did_df["period"] * 5  # the TRUE causal effect
        + np.random.normal(0, 2, len(did_df))
    )
    did_result = difference_in_differences(did_df, "outcome", "group", "period")
    print("=== DiD smoke test (true effect = 5.0) ===")
    print(f"  DiD estimate: {did_result.did_estimate:.2f}  (p={did_result.p_value:.4f})")
    print(f"  95% CI: [{did_result.ci_lower:.2f}, {did_result.ci_upper:.2f}]")

    # Psm smoke test
    n = 1000
    age = np.random.uniform(20, 70, n)
    income = np.random.uniform(20000, 120000, n)
    # Treatment assignment correlated with covariates (selection bias)
    propensity_true = 1 / (1 + np.exp(-(0.02 * (income - 60000) / 10000 + 0.01 * (age - 45))))
    treatment = (np.random.uniform(0, 1, n) < propensity_true).astype(int)
    # True causal effect is +8, plus covariates also affect outcome (confounding)
    outcome = 50 + 0.0003 * income + 0.1 * age + treatment * 8 + np.random.normal(0, 5, n)

    psm_df = pd.DataFrame({"age": age, "income": income, "treatment": treatment, "outcome": outcome})
    psm_result = propensity_score_matching(psm_df, "outcome", "treatment", ["age", "income"])
    print("\n=== PSM smoke test (true effect = 8.0) ===")
    print(f"  Matched pairs: {psm_result.n_matched_pairs}")
    print(f"  ATT estimate: {psm_result.att_estimate:.2f}  (p={psm_result.p_value:.4f})")
    print(f"  95% CI: [{psm_result.ci_lower:.2f}, {psm_result.ci_upper:.2f}]")
    print("\n  Covariate balance:")
    print(covariate_balance_improvement(psm_result).to_string(index=False))
