"""The sample size for a difference between two rates, and the ASOS archive's loader and its final checkpoints, which the
chapter 4 sizing examples read."""
import math
from pathlib import Path

import numpy as np
import pandas as pd
import tea_tasting as tt
from scipy import stats as sps
from statsmodels.stats.power import NormalIndPower

from lib import plans, stats, world

ASOS = Path(__file__).resolve().parents[1] / "data" / "asos" / "asos_digital_experiments_dataset.csv"
SERIES = ["experiment_id", "variant_id", "metric_id"]


def sample_size_rates(p_control, p_treat, alpha=0.05, power=0.80):
    """Users per arm to detect a difference between two rates, by the normal formula with binomial variances, pooled under the null.

    n = (z_{1-alpha/2} sqrt(2 pbar (1 - pbar)) + z_power sqrt(p1 (1 - p1) + p2 (1 - p2)))^2 / (p1 - p2)^2, rounded up,
    with pbar the mean of the two rates. The pooled variance is used under the null, the separate ones under the
    alternative, as in the textbook two-proportion formula.
    """
    pbar = (p_control + p_treat) / 2
    z_alpha = sps.norm.ppf(1 - alpha / 2)
    z_power = sps.norm.ppf(power)
    spread = z_alpha * math.sqrt(2 * pbar * (1 - pbar)) + z_power * math.sqrt(
        p_control * (1 - p_control) + p_treat * (1 - p_treat))
    return math.ceil(spread**2 / (p_treat - p_control)**2)


def load_asos(path=ASOS):
    """The ASOS Digital Experiments Dataset as shipped: one row per experiment, variant, metric and time point.

    Experiment IDs are read as text, so that an ID made only of digits keeps its own spelling.
    """
    return pd.read_csv(path, dtype={"experiment_id": str})


def asos_final(df):
    """The last time point of each series (experiment, variant, metric), one row per series, in key order.

    Each series is taken at its own final time point. Counts are not cumulative in every series (the treatment count
    falls at one time point in 8 of the 396), so no row is read as a running total. `has_control_variance` is False
    where the final row has no control variance; the caller skips and counts those series.
    """
    ordered = df.sort_values(SERIES + ["time_since_start"], kind="stable")
    final = ordered.groupby(SERIES, sort=True).tail(1).reset_index(drop=True)
    final["has_control_variance"] = final["variance_c"].notna()
    return final


def simulated_tests(control_pool, treatment_pool, n, rng, runs, alpha=0.05):
    """Treatment-minus-control estimates and p-values of `runs` simulated tests with n users per arm.

    Each test draws n users with replacement from each arm's pool of simulated outcomes: the control arm from the
    control column, the treatment arm from the treatment column. The draws are independent samples from the pool, so
    the spread of the estimates is the sampling spread of a test with n users per arm; the simulator's own randomness
    is fixed in the pool and does not change from run to run.
    """
    diffs = np.empty(runs)
    pvalues = np.empty(runs)
    for i in range(runs):
        control = control_pool[rng.integers(0, len(control_pool), n)]
        treatment = treatment_pool[rng.integers(0, len(treatment_pool), n)]
        est = stats.difference(control, treatment, alpha)
        diffs[i], pvalues[i] = est.diff, est.p
    return diffs, pvalues


WEEKDAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")


def experiment_pools(name):
    """The control and treatment pools of 14-day orders per user for the named experiment, one value per simulated user.

    The 14 test days are the days from 0 on; the pre-period is not part of any test.
    """
    run = world.run_experiment(name)
    test = run.days >= 0
    control = run.tables["control"].orders[:, test].sum(axis=1).astype(float)
    treatment = run.tables["treatment"].orders[:, test].sum(axis=1).astype(float)
    return control, treatment


def significant_tests(control_pool, treatment_pool, n, rng, runs, alpha=0.05):
    """How many of `runs` simulated tests with n users per arm come out significant at level alpha."""
    _, pvalues = simulated_tests(control_pool, treatment_pool, n, rng, runs, alpha)
    return np.count_nonzero(pvalues < alpha)


def wilson_interval(significant, runs):
    """The 95% Wilson score interval for the share of `runs` tests that are significant, as (low, high)."""
    return sps.binomtest(significant, runs).proportion_ci(confidence_level=0.95, method="wilson")


def pre_period_orders():
    """Orders per user per day over the 28-day pre-period, from the baseline users, before any test starts."""
    return world.simulate(world.make_users(), range(-28, 0))["baseline"].orders


def planning_halves(pre):
    """The order totals per user over 14 days, from the two 14-day halves of the pre-period, pooled into one array."""
    return np.concatenate([pre[:, :14].sum(axis=1), pre[:, 14:].sum(axis=1)]).astype(float)


def weekday_means(pre):
    """The mean orders per user per day for each weekday over the pre-period; column 0 of `pre` is a Monday."""
    return pre.mean(axis=0).reshape(4, 7).mean(axis=0)


def statsmodels_sample_size(delta, sd, alpha=0.05, power=0.80):
    """Users per arm to detect a difference delta in a mean with SD sd, by statsmodels' NormalIndPower, rounded up."""
    return math.ceil(NormalIndPower().solve_power(effect_size=delta / sd, alpha=alpha, power=power, ratio=1))


def arm_data(name):
    """One row per user with the user's arm and orders over the 14 test days, for the named experiment."""
    run = world.run_experiment(name)
    test = run.days >= 0
    return pd.DataFrame({"arm": run.labels, "orders": run.observed.orders[:, test].sum(axis=1).astype(float)})


def halves_as_arms(halves):
    """The pre-period halves split into two equal arms, one row per user, in the shape tea-tasting reads."""
    half_rows = len(halves) // 2
    return pd.DataFrame({"arm": [0] * half_rows + [1] * half_rows, "orders": halves})


def tea_tasting_detectable(data, n_obs=None):
    """The relative effect on orders per user that tea-tasting says `data` detects at 80% power, relative to its mean."""
    experiment = tt.Experiment(orders=tt.Mean("orders", n_obs=n_obs), variant="arm")
    solved = experiment.solve_power(data, parameter="rel_effect_size").to_pandas()
    return solved.loc[solved["metric"] == "orders", "rel_effect_size"].item()
