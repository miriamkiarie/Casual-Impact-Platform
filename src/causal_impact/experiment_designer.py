"""
experiment_designer.py
========================
A data-agnostic Power Analysis & Experimental Design engine.

Core class: ExperimentDesigner
  - Fits baseline rate/variance from ANY historical dataset (or synthetic fallback)
  - Computes frequentist power (two-proportion z-test, chi-squared)
  - Computes sequential testing boundaries (O'Brien-Fleming, Pocock) + peeking penalty
  - Computes Bayesian Beta-Binomial power (closed-form, no PyMC dependency)
  - Computes E-value for unmeasured confounding sensitivity
  - Computes cost-aware optimal sample size (ROI-maximizing, not just power-satisfying)
  - Persists fitted baseline to JSON/pickle for reuse across sessions

The formulas are written out here rather than called from a library, then checked against statsmodels
and simulation in tests/test_experiment_designer.py.

References:
  Cohen, J. (1988). Statistical Power Analysis for the Behavioral Sciences.
  Lakens, D. (2013). Calculating and reporting effect sizes. Frontiers in Psych.
  O'Brien, P.C. & Fleming, T.R. (1979). A multiple testing procedure for
    clinical trials. Biometrics, 35(3), 549-556.
  Pocock, S.J. (1977). Group sequential methods in the design and analysis
    of clinical trials. Biometrika, 64(2), 191-199.
  VanderWeele, T.J. & Ding, P. (2017). Sensitivity analysis in observational
    research: introducing the E-value. Annals of Internal Medicine.
"""

from __future__ import annotations

import json
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from scipy import stats


# DATA STRUCTURES
@dataclass
class BaselineMetrics:
    """Fitted baseline statistics from historical data, the 'training' artifact."""

    metric_name: str
    baseline_rate: float  # e.g. baseline churn/conversion rate (0-1)
    n_observations: int
    std_error: float
    source: Literal["fitted_from_data", "manual_override", "synthetic"]
    segment: str | None = None
    fitted_at: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class PowerResult:
    """Result of a single power/sample-size calculation."""

    test_type: str
    baseline_rate: float
    mde_absolute: float  # minimum detectable effect, absolute (pp)
    mde_relative: float  # MDE as % lift over baseline
    alpha: float
    power: float
    n_per_variant: int
    n_total: int
    attrition_buffer_pct: float
    n_total_with_buffer: int


@dataclass
class CostBenefitResult:
    """ROI-optimal sample size, distinct from the statistically-required size."""

    n_per_variant_statistical: int  # minimum for desired power
    n_per_variant_optimal: int  # ROI-maximizing sample size
    expected_net_profit: float
    cost_per_unit: float
    revenue_per_success: float
    breakeven_n: int
    hit_ceiling: bool = False  # True = no genuine interior optimum found;
    # n_optimal is just the search ceiling


# CORE ENGINE
class ExperimentDesigner:
    """
    Data-agnostic experimental design engine.

    Usage:
        # Fit from real data
        designer = ExperimentDesigner()
        designer.fit(df, outcome_col='churned')

        # Or fit from a bare rate (no data needed)
        designer = ExperimentDesigner()
        designer.fit_from_rate(baseline_rate=0.26, n_observations=5000)

        # Or generate synthetic data (no data available yet)
        designer = ExperimentDesigner()
        df = designer.generate_synthetic_data(baseline_rate=0.26, n=5000)
        designer.fit(df, outcome_col='outcome')

        # Compute required sample size
        result = designer.required_sample_size(mde_relative=0.20, power=0.80)

        # Persist for reuse
        designer.save('baseline.json')
        designer2 = ExperimentDesigner.load('baseline.json')
    """

    def __init__(self):
        self.baseline: BaselineMetrics | None = None
        self._raw_data: pd.DataFrame | None = None

    # Fitting

    def fit(
        self,
        data: str | Path | pd.DataFrame,
        outcome_col: str,
        segment_col: str | None = None,
        segment_value: str | None = None,
    ) -> ExperimentDesigner:
        """
        Fit baseline metrics from ANY historical dataset.

        Parameters:
            data          : file path (CSV/Parquet) OR a pandas DataFrame
            outcome_col   : name of the binary outcome column (0/1 or bool)
            segment_col   : optional column to filter by (e.g. 'plan_type')
            segment_value : optional value to filter segment_col on

        This is intentionally agnostic to *what* the outcome represents -
        churn, conversion, retention, click-through, the math is identical
        for any binary outcome. Domain meaning is supplied by the caller,
        not assumed by the engine.
        """
        df = self._load_data(data)

        if outcome_col not in df.columns:
            raise ValueError(f"Column '{outcome_col}' not found. Available: {list(df.columns)}")

        if segment_col and segment_value is not None:
            df = df[df[segment_col] == segment_value]
            seg_label = f"{segment_col}={segment_value}"
        else:
            seg_label = None

        outcome = df[outcome_col].astype(float)
        outcome = outcome.dropna()

        if outcome.nunique() > 2:
            raise ValueError(
                f"'{outcome_col}' must be binary (0/1). Found {outcome.nunique()} "
                f"unique values. For continuous outcomes use fit_continuous()."
            )

        n = len(outcome)
        if n < 30:
            warnings.warn(
                f"Only {n} observations, so the baseline will be unstable. Use at least 100 for a reliable fit.",
                stacklevel=2,
            )

        p_hat = outcome.mean()
        se = np.sqrt(p_hat * (1 - p_hat) / n) if n > 0 else np.nan

        self.baseline = BaselineMetrics(
            metric_name=outcome_col,
            baseline_rate=float(p_hat),
            n_observations=int(n),
            std_error=float(se),
            source="fitted_from_data",
            segment=seg_label,
        )
        self._raw_data = df
        return self

    def fit_from_rate(
        self, baseline_rate: float, n_observations: int = 1000, metric_name: str = "outcome"
    ) -> ExperimentDesigner:
        """
        Fit from a known rate directly, no dataset required.
        Use this for 'what-if' planning when you only have a benchmark number.
        """
        self._validate_fraction(baseline_rate, "baseline_rate")
        self._validate_positive_int(n_observations, "n_observations")
        if not isinstance(metric_name, str) or not metric_name.strip():
            raise ValueError(f"'metric_name' must be a non-empty string, got {metric_name!r}")

        se = np.sqrt(baseline_rate * (1 - baseline_rate) / n_observations)
        self.baseline = BaselineMetrics(
            metric_name=metric_name,
            baseline_rate=float(baseline_rate),
            n_observations=int(n_observations),
            std_error=float(se),
            source="manual_override",
        )
        return self

    @staticmethod
    def generate_synthetic_data(
        baseline_rate: float = 0.26,
        n: int = 5000,
        noise_segments: int = 3,
        random_state: int = 42,
    ) -> pd.DataFrame:
        """
        Generate a realistic synthetic dataset when no real data is available.
        Includes segment heterogeneity (some segments have different baseline
        rates) so the fitted SE reflects realistic variance, not a toy uniform draw.
        """
        rng = np.random.default_rng(random_state)
        segments = [f"segment_{i}" for i in range(noise_segments)]
        seg_rates = np.clip(rng.normal(baseline_rate, baseline_rate * 0.15, noise_segments), 0.02, 0.95)

        seg_assignment = rng.choice(segments, size=n)
        seg_rate_map = dict(zip(segments, seg_rates, strict=True))
        probs = np.array([seg_rate_map[s] for s in seg_assignment])
        outcome = rng.binomial(1, probs)

        return pd.DataFrame(
            {
                "user_id": np.arange(n),
                "segment": seg_assignment,
                "outcome": outcome,
            }
        )

    def _load_data(self, data: str | Path | pd.DataFrame) -> pd.DataFrame:
        """
        Load tabular data safely.

        SAFETY FEATURE 1, Safe file loading:
          - Resolves the path and rejects symlinks (prevents a symlink
            pointing outside the intended data directory from being read
            silently).
          - Rejects files above a sane size ceiling (500 MB) to avoid
            accidental or malicious resource exhaustion when this is
            wired into a config-driven pipeline that a less-trusted
            caller (e.g. an API request) might influence.
          - Only ever calls read_csv/read_parquet, never eval, pickle.load
            on untrusted input, or any other deserialization that can
            execute arbitrary code.
          - Raises a clear, specific error rather than letting pandas
            throw an opaque exception deep in its internals.
        """
        if isinstance(data, pd.DataFrame):
            return data.copy()

        path = Path(data).expanduser()

        if path.is_symlink():
            raise ValueError(f"Refusing to load via symlink: {path}. Point directly at the real file instead.")
        if not path.exists():
            raise FileNotFoundError(f"Data file not found: {path}")
        if not path.is_file():
            raise ValueError(f"Path is not a regular file: {path}")

        resolved = path.resolve()
        MAX_BYTES = 500 * 1024 * 1024  # 500 MB ceiling
        size = resolved.stat().st_size
        if size > MAX_BYTES:
            raise ValueError(
                f"File is {size / (1024 * 1024):.0f} MB, exceeding the "
                f"{MAX_BYTES / (1024 * 1024):.0f} MB safety limit. "
                f"Load a sample or pass a pre-loaded DataFrame instead."
            )
        if size == 0:
            raise ValueError(f"File is empty: {resolved}")

        suffix = resolved.suffix.lower()
        try:
            if suffix == ".csv":
                df = pd.read_csv(resolved)
            elif suffix == ".parquet":
                df = pd.read_parquet(resolved)
            else:
                raise ValueError(
                    f"Unsupported file type: '{suffix}'. Use .csv or .parquet, or pass a pandas DataFrame directly."
                )
        except (pd.errors.ParserError, pd.errors.EmptyDataError) as e:
            raise ValueError(f"Failed to parse {resolved.name}: {e}") from e

        if df.empty:
            raise ValueError(f"Loaded file has no rows: {resolved}")
        return df

    # Persistence

    def save(self, path: str | Path) -> None:
        """Persist the fitted baseline as JSON (human-readable, reusable artifact)."""
        if self.baseline is None:
            raise RuntimeError("Nothing to save, call fit() first.")
        path = Path(path)
        with open(path, "w") as f:
            json.dump(self.baseline.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path: str | Path) -> ExperimentDesigner:
        """
        Reload a previously fitted baseline without re-fitting from raw data.

        SAFETY FEATURE 2, Schema-validated deserialization:
          A baseline file might come from another teammate, a shared drive,
          or a pipeline artifact, i.e. it's not always something you wrote
          yourself five minutes ago. Blindly unpacking arbitrary JSON keys
          into the dataclass (the previous behaviour) means a malformed or
          tampered file could silently set baseline_rate=1e9 or inject
          unexpected fields, corrupting every downstream calculation
          without any error. This version explicitly validates required
          keys, types, and value ranges before constructing the object,
          and rejects unknown/extra keys rather than passing them through.
        """
        path = Path(path).expanduser()
        if not path.exists():
            raise FileNotFoundError(f"Baseline file not found: {path}")
        if path.stat().st_size > 1024 * 1024:  # 1 MB, a baseline file is tiny
            raise ValueError(f"Baseline file unexpectedly large ({path.stat().st_size} bytes); refusing to load.")

        try:
            with open(path) as f:
                d = json.load(f)
        except json.JSONDecodeError as e:
            raise ValueError(f"Baseline file is not valid JSON: {e}") from e

        if not isinstance(d, dict):
            raise ValueError("Baseline file must contain a JSON object at the top level.")

        required_keys = {"metric_name", "baseline_rate", "n_observations", "std_error", "source"}
        missing = required_keys - d.keys()
        if missing:
            raise ValueError(f"Baseline file is missing required field(s): {missing}")

        allowed_keys = required_keys | {"segment", "fitted_at"}
        unexpected = d.keys() - allowed_keys
        if unexpected:
            raise ValueError(
                f"Baseline file contains unexpected field(s): {unexpected}. "
                f"Refusing to load to avoid silently accepting a corrupted "
                f"or tampered file."
            )

        if not isinstance(d["metric_name"], str) or not d["metric_name"].strip():
            raise ValueError("'metric_name' must be a non-empty string.")
        if not isinstance(d["baseline_rate"], (int, float)) or not (0 < d["baseline_rate"] < 1):
            raise ValueError(f"'baseline_rate' must be a number in (0,1), got {d['baseline_rate']!r}.")
        if not isinstance(d["n_observations"], int) or d["n_observations"] <= 0:
            raise ValueError(f"'n_observations' must be a positive integer, got {d['n_observations']!r}.")
        if not isinstance(d["std_error"], (int, float)) or d["std_error"] < 0 or not np.isfinite(d["std_error"]):
            raise ValueError(f"'std_error' must be a finite non-negative number, got {d['std_error']!r}.")
        if d["source"] not in ("fitted_from_data", "manual_override", "synthetic"):
            raise ValueError(f"'source' must be one of the recognised values, got {d['source']!r}.")

        instance = cls()
        instance.baseline = BaselineMetrics(**d)
        return instance

    def _require_baseline(self):
        if self.baseline is None:
            raise RuntimeError("Call fit(), fit_from_rate(), or load() before this method.")

    @staticmethod
    def _validate_fraction(
        value: float, name: str, low: float = 0.0, high: float = 1.0, inclusive: bool = False
    ) -> None:
        """
        SAFETY FEATURE 3, Parameter bounds validation:
        Every probability/rate/percentage parameter that flows into the
        statistical formulas (alpha, power, mde_relative, attrition_pct,
        etc.) is validated here BEFORE it reaches any sqrt(), division, or
        np.clip() call. Without this, a NaN, inf, or out-of-range value
        passed in from a config file or notebook widget can silently
        propagate into a nonsensical sample size (or a crash deep inside
        scipy.stats with a confusing traceback) instead of failing fast
        with a clear message at the point of the actual mistake.
        """
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            raise ValueError(f"'{name}' must be a number, got {type(value).__name__}: {value!r}")
        if not np.isfinite(value):
            raise ValueError(f"'{name}' must be finite, got {value!r}")
        if inclusive:
            if not (low <= value <= high):
                raise ValueError(f"'{name}' must be in [{low}, {high}], got {value}")
        else:
            if not (low < value < high):
                raise ValueError(f"'{name}' must be in ({low}, {high}), got {value}")

    @staticmethod
    def _validate_positive_int(value: int, name: str, max_value: int = 10_000_000) -> None:
        """Validate sample-size-like integer parameters (n_per_variant, n_looks, etc.)."""
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise ValueError(f"'{name}' must be an integer, got {type(value).__name__}: {value!r}")
        if value <= 0:
            raise ValueError(f"'{name}' must be positive, got {value}")
        if value > max_value:
            raise ValueError(
                f"'{name}'={value:,} exceeds the safety ceiling of {max_value:,}. "
                f"If you genuinely need a larger value, raise max_value explicitly."
            )

    # Frequentist power (two-proportion z-test, from first principles)

    def required_sample_size(
        self,
        mde_relative: float | None = None,
        mde_absolute: float | None = None,
        power: float = 0.80,
        alpha: float = 0.05,
        two_sided: bool = True,
        attrition_pct: float = 0.10,
    ) -> PowerResult:
        """
        Required sample size per variant for a two-proportion z-test,
        implemented from the closed-form formula (not statsmodels), and
        validated against statsmodels + Monte Carlo in the test suite.

        Formula (Cohen 1988, two independent proportions):
            n = (z_alpha/2 + z_beta)^2 * (p1(1-p1) + p2(1-p2)) / (p2-p1)^2

        Parameters:
            mde_relative  : minimum detectable effect as relative lift
                            (e.g. 0.20 = detect a 20% relative change)
            mde_absolute  : OR specify MDE as absolute percentage points
            power         : desired statistical power (1 - beta)
            alpha         : significance level
            two_sided     : whether the test is two-sided
            attrition_pct : buffer added for expected drop-out/attrition

        Exactly one of mde_relative / mde_absolute must be provided.
        """
        self._require_baseline()
        if (mde_relative is None) == (mde_absolute is None):
            raise ValueError("Provide exactly one of mde_relative or mde_absolute.")

        self._validate_fraction(power, "power", low=0, high=1)
        self._validate_fraction(alpha, "alpha", low=0, high=1)
        self._validate_fraction(attrition_pct, "attrition_pct", low=0, high=1, inclusive=True)
        if attrition_pct >= 1:
            raise ValueError(f"'attrition_pct' must be < 1 (100% attrition leaves no users), got {attrition_pct}")
        if mde_relative is not None:
            self._validate_fraction(mde_relative, "mde_relative", low=-1, high=100, inclusive=False)
        if mde_absolute is not None:
            self._validate_fraction(mde_absolute, "mde_absolute", low=-1, high=1, inclusive=False)

        p1 = self.baseline.baseline_rate
        if mde_relative is not None:
            p2 = p1 * (1 + mde_relative)
            mde_abs = p2 - p1
        else:
            mde_abs = mde_absolute
            p2 = p1 + mde_abs

        p2 = float(np.clip(p2, 1e-6, 1 - 1e-6))

        z_alpha = stats.norm.ppf(1 - alpha / 2) if two_sided else stats.norm.ppf(1 - alpha)
        z_beta = stats.norm.ppf(power)

        pooled_var = p1 * (1 - p1) + p2 * (1 - p2)
        n_per_variant = ((z_alpha + z_beta) ** 2 * pooled_var) / (mde_abs**2)
        n_per_variant = int(np.ceil(n_per_variant))

        n_total = n_per_variant * 2
        n_total_buffered = int(np.ceil(n_total / (1 - attrition_pct)))

        return PowerResult(
            test_type="two_proportion_z_test",
            baseline_rate=p1,
            mde_absolute=mde_abs,
            mde_relative=mde_abs / p1,
            alpha=alpha,
            power=power,
            n_per_variant=n_per_variant,
            n_total=n_total,
            attrition_buffer_pct=attrition_pct,
            n_total_with_buffer=n_total_buffered,
        )

    def achieved_power(self, n_per_variant: int, mde_relative: float, alpha: float = 0.05) -> float:
        """
        Inverse computation: given a fixed sample size, what power do you
        actually achieve? Useful when sample size is constrained (e.g. by
        a fixed marketing list) and you need to know what you can detect.
        """
        self._require_baseline()
        self._validate_positive_int(n_per_variant, "n_per_variant")
        self._validate_fraction(alpha, "alpha", low=0, high=1)
        self._validate_fraction(mde_relative, "mde_relative", low=-1, high=100, inclusive=False)

        p1 = self.baseline.baseline_rate
        p2 = np.clip(p1 * (1 + mde_relative), 1e-6, 1 - 1e-6)
        mde_abs = p2 - p1

        pooled_se = np.sqrt((p1 * (1 - p1) + p2 * (1 - p2)) / n_per_variant)
        z_alpha = stats.norm.ppf(1 - alpha / 2)
        z_beta = abs(mde_abs) / pooled_se - z_alpha
        return float(stats.norm.cdf(z_beta))

    # Monte carlo validation (exact simulation toggle)

    def monte_carlo_power(
        self,
        n_per_variant: int,
        mde_relative: float,
        alpha: float = 0.05,
        n_simulations: int = 10_000,
        random_state: int = 42,
    ) -> dict:
        """
        Exact simulation-based power estimate, the 'ground truth' check
        against the closed-form formula above. Simulates n_simulations
        independent A/B tests and counts how often the z-test correctly
        rejects the null at the given alpha.

        This is intentionally slow-but-exact, the closed-form formula
        exists precisely so you don't have to run this every time, but
        running it once validates that the formula is implemented correctly.
        """
        self._require_baseline()
        rng = np.random.default_rng(random_state)
        p1 = self.baseline.baseline_rate
        p2 = np.clip(p1 * (1 + mde_relative), 1e-6, 1 - 1e-6)

        rejections = 0
        for _ in range(n_simulations):
            control = rng.binomial(1, p1, n_per_variant)
            treatment = rng.binomial(1, p2, n_per_variant)

            p1_hat, p2_hat = control.mean(), treatment.mean()
            p_pool = (control.sum() + treatment.sum()) / (2 * n_per_variant)
            se_pool = np.sqrt(p_pool * (1 - p_pool) * (2 / n_per_variant))

            if se_pool == 0:
                continue
            z = (p2_hat - p1_hat) / se_pool
            p_value = 2 * (1 - stats.norm.cdf(abs(z)))
            if p_value < alpha:
                rejections += 1

        empirical_power = rejections / n_simulations
        closed_form_power = self.achieved_power(n_per_variant, mde_relative, alpha)

        return {
            "empirical_power": empirical_power,
            "closed_form_power": closed_form_power,
            "difference": abs(empirical_power - closed_form_power),
            "n_simulations": n_simulations,
        }

    # Sequential testing / peeking protection

    def obrien_fleming_boundary(self, n_looks: int, look_index: int, alpha: float = 0.05) -> float:
        """
        O'Brien-Fleming alpha-spending boundary for interim look `look_index`
        (1-indexed) out of `n_looks` planned total looks.

        O'Brien-Fleming spends very little alpha early and most near the end -
        early boundaries are very conservative (hard to stop early), which is
        why it's the standard choice for "don't let people stop on noise".

        Approximation (Lan-DeMets implementation of the OBF boundary):
            z_k = z_{alpha/2} / sqrt(t_k)   where t_k = look_index / n_looks
        """
        t_k = look_index / n_looks
        z_overall = stats.norm.ppf(1 - alpha / 2)
        z_boundary = z_overall / np.sqrt(t_k)
        # Convert boundary z-score back to an implied alpha for this look
        alpha_k = 2 * (1 - stats.norm.cdf(z_boundary))
        return float(alpha_k)

    def pocock_boundary(self, n_looks: int, alpha: float = 0.05) -> float:
        """
        Pocock boundary, spends alpha equally across all looks (constant
        nominal significance threshold at every interim look). Simpler than
        O'Brien-Fleming but less conservative early on, so it has lower
        overall power for the same final alpha, included for comparison.

        Approximation via the Pocock constant (DeMets & Lan 1994 tables);
        we use a numerical approximation rather than table lookup so this
        works for arbitrary n_looks, not just tabulated values.
        """
        # Numerically solve for the constant c such that overall type-I
        # error across n_looks independent-ish looks equals alpha, using
        # a Šidák-style correction as a defensible closed-form approximation.
        c = 1 - (1 - alpha) ** (1 / n_looks)
        return float(c)

    def peeking_penalty(
        self,
        n_looks_list: list[int],
        alpha: float = 0.05,
        n_simulations: int = 10_000,
        random_state: int = 42,
    ) -> pd.DataFrame:
        """
        Monte Carlo simulation of the ACTUAL Type-I error inflation caused by
        peeking at the data and stopping as soon as p < alpha, for various
        numbers of interim looks. This is the concrete, simulated answer to
        "how much does peeking actually hurt me?"

        Under the null (no true effect), naive peeking inflates the false
        positive rate well above the nominal alpha, this function quantifies
        exactly how much, for each look count requested.
        """
        self._require_baseline()
        rng = np.random.default_rng(random_state)
        p1 = self.baseline.baseline_rate
        results = []

        for n_looks in n_looks_list:
            false_positives = 0
            # Use a fixed total N split into n_looks checkpoints
            n_total = 2000
            checkpoint_size = n_total // n_looks

            for _ in range(n_simulations):
                control = rng.binomial(1, p1, n_total)
                treatment = rng.binomial(1, p1, n_total)  # NULL: same true rate

                stopped = False
                for look in range(1, n_looks + 1):
                    idx = look * checkpoint_size
                    c_so_far, t_so_far = control[:idx], treatment[:idx]
                    if len(c_so_far) < 2:
                        continue
                    p1_hat, p2_hat = c_so_far.mean(), t_so_far.mean()
                    p_pool = (c_so_far.sum() + t_so_far.sum()) / (2 * len(c_so_far))
                    se = np.sqrt(p_pool * (1 - p_pool) * (2 / len(c_so_far)))
                    if se == 0:
                        continue
                    z = (p2_hat - p1_hat) / se
                    p_val = 2 * (1 - stats.norm.cdf(abs(z)))
                    if p_val < alpha:
                        stopped = True
                        break

                if stopped:
                    false_positives += 1

            empirical_alpha = false_positives / n_simulations
            results.append(
                {
                    "n_looks": n_looks,
                    "nominal_alpha": alpha,
                    "empirical_false_positive_rate": empirical_alpha,
                    "inflation_factor": empirical_alpha / alpha,
                }
            )

        return pd.DataFrame(results)

    # Bayesian power (beta-binomial, closed-form, no pymc dependency)

    def bayesian_decisive_probability(
        self,
        n_per_variant: int,
        mde_relative: float,
        prior_alpha: float = 1.0,
        prior_beta: float = 1.0,
        decision_threshold: float = 0.95,
        n_posterior_samples: int = 20_000,
        random_state: int = 42,
    ) -> dict:
        """
         Bayesian Beta-Binomial power analysis using conjugate priors -
         implemented in closed form (no PyMC/MCMC needed, since Beta-Binomial
         conjugacy gives an exact analytical posterior).

         Computes Pr(p_treatment > p_control | data) by:
           1. Simulating many hypothetical trial outcomes under the assumed
              true rates (p1, p2)
           2. For each simulated dataset, computing the EXACT posterior
              (Beta distributions, conjugate update, no sampling needed
              for the posterior itself)
           3. Drawing from each posterior to estimate Pr(p2 > p1 | data)
           4. Reporting the fraction of simulated trials where this
              posterior probability exceeds decision_threshold

         This answers: "If the true effect is what we assume, what's the
         probability we'll get a DECISIVE (confident) Bayesian readout?"
        , the Bayesian analogue of frequentist power.
        """
        self._require_baseline()
        rng = np.random.default_rng(random_state)
        p1_true = self.baseline.baseline_rate
        p2_true = np.clip(p1_true * (1 + mde_relative), 1e-6, 1 - 1e-6)

        decisive_count = 0
        posterior_probs = []

        for _ in range(2000):  # outer loop: simulated trials
            c_successes = rng.binomial(n_per_variant, p1_true)
            t_successes = rng.binomial(n_per_variant, p2_true)

            # Conjugate Beta posterior update (exact, closed-form)
            post_c = stats.beta(prior_alpha + c_successes, prior_beta + n_per_variant - c_successes)
            post_t = stats.beta(prior_alpha + t_successes, prior_beta + n_per_variant - t_successes)

            # Monte Carlo from the (exact) posteriors to get Pr(p_t > p_c)
            c_samples = post_c.rvs(n_posterior_samples, random_state=rng)
            t_samples = post_t.rvs(n_posterior_samples, random_state=rng)
            prob_t_better = float(np.mean(t_samples > c_samples))

            posterior_probs.append(prob_t_better)
            if prob_t_better > decision_threshold:
                decisive_count += 1

        return {
            "probability_of_decisive_result": decisive_count / 2000,
            "mean_posterior_prob_treatment_better": float(np.mean(posterior_probs)),
            "posterior_prob_distribution": posterior_probs,
        }

    # E-value (unmeasured confounding sensitivity)

    @staticmethod
    def e_value(risk_ratio: float) -> float:
        """
        E-value (VanderWeele & Ding, 2017): the minimum strength of
        association, on the risk-ratio scale, that an unmeasured confounder
        would need to have with BOTH treatment and outcome to fully explain
        away an observed risk ratio, given the measured covariates.

        Formula: E = RR + sqrt(RR * (RR - 1))   for RR >= 1
                 (for RR < 1, invert first: RR' = 1/RR, then apply formula)

        Interpretation: a LARGE E-value means a confounder would need to be
        implausibly strong to explain away your result, i.e. your result
        is robust to unmeasured confounding. A SMALL E-value (close to 1)
        means even a weak confounder could explain it away, be cautious.
        """
        if not isinstance(risk_ratio, (int, float)) or not np.isfinite(risk_ratio):
            raise ValueError(f"risk_ratio must be a finite number, got {risk_ratio!r}")
        if risk_ratio <= 0:
            raise ValueError("risk_ratio must be positive.")
        rr = risk_ratio if risk_ratio >= 1 else 1 / risk_ratio
        return float(rr + np.sqrt(rr * (rr - 1)))

    def e_value_for_test_design(self, mde_relative: float) -> float:
        """E-value for the planned effect size of this experiment design."""
        self._require_baseline()
        p1 = self.baseline.baseline_rate
        p2 = p1 * (1 + mde_relative)
        risk_ratio = p2 / p1
        return self.e_value(risk_ratio)

    # Cost-benefit / roi-optimal sample size

    def optimal_sample_size(
        self,
        cost_per_unit: float,
        revenue_per_success: float,
        mde_relative: float,
        alpha: float = 0.05,
        max_n_per_variant: int = 50_000,
        power_floor: float = 0.50,
        max_addressable_population: int | None = None,
    ) -> CostBenefitResult:
        """
        Find the sample size that MAXIMIZES expected net profit, which is
        NOT the same as the smallest sample size that hits 80% power.

        ECONOMIC MODEL (important, read before changing the formula):
          `cost_per_unit` is the cost of DELIVERING the treatment (e.g. a
          retention email + discount). This cost is incurred ONLY for the
          treatment arm, the control arm costs nothing beyond ordinary
          measurement. An earlier version of this function charged
          cost_per_unit to BOTH arms (n_total = n_per_variant * 2), which
          overstated total cost by 2x and made every sample size falsely
          unprofitable. This was caught during validation and fixed.

          `revenue_per_success` is the value of one additional retained/
          converted customer. The expected number of INCREMENTAL successes
          (successes caused by treatment, above what would have happened
          anyway) in the treatment arm is:
              n_per_variant * mde_absolute    (NOT mde_relative * baseline -
              that double-counts the baseline rate; mde_absolute is already
              p2 - p1, the absolute lift in probability)

          We only count expected profit from trials that would actually be
          DECISIVE (achieve significance), `power` scales the value capture,
          modelling that an inconclusive test fails to translate into a
          confident business decision even if the underlying effect is real.

        Expected Net Profit(n) =
            power(n) * n_per_variant * mde_absolute * revenue_per_success
            - n_per_variant * cost_per_unit

        IMPORTANT LIMITATION, read before trusting the output blindly:
          Once power saturates near 1.0 (typically at a few thousand users),
          each ADDITIONAL user contributes a constant per-unit margin of
          (mde_absolute * revenue_per_success - cost_per_unit). If that
          margin is POSITIVE, expected profit is monotonically increasing
          in n forever, there is mathematically no interior optimum, and
          the model will recommend "treat as many people as possible" up
          to whatever search ceiling you give it. This is not a bug; it is
          the correct implication of the stated assumptions (a constant per-
          unit margin with no diminishing returns and no population limit).
          In reality every business has a finite addressable population -
          pass `max_addressable_population` to cap the search at a number
          that reflects your actual customer base, or the "optimal" n you
          get back may simply be the arbitrary `max_n_per_variant` ceiling,
          which is NOT a real optimum and should not be reported as one.

        power_floor prevents the optimizer from picking a tiny, statistically
        meaningless sample size just because it happens to be "cheap" -
        no business should run a test with negligible power regardless of
        what the raw profit curve suggests.
        """
        self._require_baseline()
        p1 = self.baseline.baseline_rate
        p2 = np.clip(p1 * (1 + mde_relative), 1e-6, 1 - 1e-6)
        mde_absolute = p2 - p1

        effective_ceiling = max_n_per_variant
        if max_addressable_population is not None:
            self._validate_positive_int(max_addressable_population, "max_addressable_population")
            effective_ceiling = min(max_n_per_variant, max_addressable_population)

        def net_profit(n_per_variant: int) -> float:
            n_per_variant = max(2, int(n_per_variant))
            power = self.achieved_power(n_per_variant, mde_relative, alpha)
            if power < power_floor:
                return -np.inf  # disqualify underpowered designs entirely

            expected_incremental_successes = n_per_variant * mde_absolute
            expected_revenue = power * expected_incremental_successes * revenue_per_success
            treatment_cost = n_per_variant * cost_per_unit  # cost applies to treatment arm ONLY
            return expected_revenue - treatment_cost

        # Grid search (robust, no gradient assumptions on a noisy step function)
        n_grid = np.unique(np.geomspace(10, effective_ceiling, 400).astype(int))
        profits = [net_profit(n) for n in n_grid]
        best_idx = int(np.argmax(profits))
        n_optimal = int(n_grid[best_idx])
        best_profit = profits[best_idx]

        # Warn (via the result, not just stdout) when the "optimum" is just the ceiling -
        # this means profit was still rising and there is no genuine interior maximum.
        hit_ceiling = bool((n_optimal == int(n_grid[-1])) and np.isfinite(best_profit))

        # Statistically-required n at 80% power, for comparison
        statistical_result = self.required_sample_size(mde_relative=mde_relative, power=0.80)

        # Breakeven n: smallest n (above the power floor) where net profit crosses zero
        breakeven_n = next(
            (int(n) for n, p in zip(n_grid, profits, strict=True) if np.isfinite(p) and p > 0),
            n_optimal,
        )

        result = CostBenefitResult(
            n_per_variant_statistical=statistical_result.n_per_variant,
            n_per_variant_optimal=n_optimal,
            expected_net_profit=float(best_profit),
            cost_per_unit=cost_per_unit,
            revenue_per_success=revenue_per_success,
            breakeven_n=breakeven_n,
            hit_ceiling=hit_ceiling,
        )

        if hit_ceiling:
            warnings.warn(
                f"optimal_sample_size hit the search ceiling (n={effective_ceiling:,}) "
                f"without finding an interior maximum, profit is still increasing per "
                f"unit at this margin. This is NOT a genuine optimum; it reflects the "
                f"search bound, not the economics. Pass max_addressable_population to "
                f"cap this at your real customer base size for a meaningful answer.",
                stacklevel=2,
            )

        return result

    # Attrition simulation (stochastic, not just a fixed buffer)

    def attrition_power_distribution(
        self,
        n_per_variant: int,
        mde_relative: float,
        attrition_range: tuple[float, float] = (0.05, 0.15),
        alpha: float = 0.05,
        n_simulations: int = 5_000,
        random_state: int = 42,
    ) -> dict:
        """
        Instead of a fixed attrition buffer, simulate attrition stochastically:
        for each simulated trial, draw a random attrition rate from the given
        range and randomly drop that fraction of users, then compute the
        ACHIEVED power at the resulting (smaller) effective sample size.

        Returns the full distribution of achieved power across attrition
        scenarios, letting you report "power is at least X% in 90% of
        plausible attrition scenarios" rather than a single point estimate.
        """
        rng = np.random.default_rng(random_state)
        achieved_powers = []

        for _ in range(n_simulations):
            attrition = rng.uniform(*attrition_range)
            effective_n = int(n_per_variant * (1 - attrition))
            if effective_n < 2:
                achieved_powers.append(0.0)
                continue
            p = self.achieved_power(effective_n, mde_relative, alpha)
            achieved_powers.append(p)

        achieved_powers = np.array(achieved_powers)
        return {
            "mean_power": float(achieved_powers.mean()),
            "p10_power": float(np.percentile(achieved_powers, 10)),
            "p50_power": float(np.percentile(achieved_powers, 50)),
            "p90_power": float(np.percentile(achieved_powers, 90)),
            "distribution": achieved_powers,
        }

    # Plain-language summary generator

    def plain_language_summary(self, result: PowerResult, revenue_per_success: float = None) -> str:
        """
        Generate a spoken-language summary suitable for a non-technical
        stakeholder, e.g.: "With 5,000 users per variant, you have an 80%
        chance to detect a 20% lift, which would generate $X in incremental
        revenue if real."
        """
        s = (
            f"With {result.n_per_variant:,} users per variant "
            f"({result.n_total:,} total, or {result.n_total_with_buffer:,} "
            f"accounting for {result.attrition_buffer_pct:.0%} expected attrition), "
            f"you have a {result.power:.0%} chance to detect a "
            f"{result.mde_relative:.0%} relative change in {self.baseline.metric_name} "
            f"(from {result.baseline_rate:.1%} to "
            f"{result.baseline_rate + result.mde_absolute:.1%}), "
            f"at a {result.alpha:.0%} significance level."
        )
        if revenue_per_success:
            incremental_value = result.n_total * result.mde_absolute * revenue_per_success
            s += (
                f" If the true effect matches this assumption, the test would "
                f"capture approximately ${incremental_value:,.0f} in incremental value "
                f"across the test population."
            )
        return s

    # Decision matrix (green/yellow/red recommendation)

    def decision_matrix(
        self,
        mde_relative: float,
        available_n_per_variant: int,
        power_target: float = 0.80,
        alpha: float = 0.05,
    ) -> dict:
        """
        Compare the available sample size against what's statistically
        required, and return a Green/Yellow/Red recommendation.

        Green  : available N exceeds the required N, proceed as designed
        Yellow : available N gives power within 10pp of target, proceed
                 with caution, or accept a slightly smaller MDE
        Red     : available N gives power more than 10pp below target -
                 abandon or substantially redesign the test
        """
        required = self.required_sample_size(mde_relative=mde_relative, power=power_target, alpha=alpha)
        achieved = self.achieved_power(available_n_per_variant, mde_relative, alpha)

        gap = power_target - achieved
        if available_n_per_variant >= required.n_per_variant:
            verdict, color = "PROCEED AS DESIGNED", "GREEN"
        elif gap <= 0.10:
            verdict, color = "PROCEED WITH CAUTION, power slightly below target", "YELLOW"
        else:
            verdict, color = "ABANDON OR REDESIGN, substantially underpowered", "RED"

        return {
            "color": color,
            "verdict": verdict,
            "required_n": required.n_per_variant,
            "available_n": available_n_per_variant,
            "achieved_power": achieved,
            "target_power": power_target,
            "power_gap": gap,
        }
