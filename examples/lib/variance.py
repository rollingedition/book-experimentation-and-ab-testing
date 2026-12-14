"""Variance reduction with measurements from before the test: CUPED, regression adjustment, CUPAC and stratification.

Arms are coded 0 for control and 1 for treatment wherever a function takes an arm vector. Every estimate is
treatment minus control, as in `stats.difference`, so its sign and its interval read the same way in every chapter.
"""
from dataclasses import dataclass

import numpy as np
import statsmodels.api as sm
from scipy import stats as sps

from lib.stats import Estimate


def _centre_within(values, arm):
    """Each value minus its own arm's mean."""
    values = np.asarray(values, dtype=float)
    arm = np.asarray(arm)
    out = values.copy()
    for a in np.unique(arm):
        out[arm == a] -= values[arm == a].mean()
    return out


def cuped_theta(y, x, arm=None):
    """The CUPED coefficient: cov(x, y) / var(x), with sample (ddof=1) moments.

    Without `arm`, the moments are over the values given. With `arm`, each arm is centred on its own means first, so
    theta is the pooled within-arm slope and the difference between arms can't leak into it. The book uses that form.
    """
    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float)
    if arm is not None:
        y, x = _centre_within(y, arm), _centre_within(x, arm)
    return float(np.cov(x, y, ddof=1)[0, 1] / np.var(x, ddof=1))


def cuped_adjust(y, x, theta):
    """The adjusted outcome y - theta * (x - mean(x)), with x centred on its mean over all users: the overall mean of y
    is kept, and each arm's mean moves by theta times its covariate gap."""
    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float)
    return y - theta * (x - x.mean())


def regression_adjust(y, arm, covariates):
    """Treatment effect from OLS of y on the arm and centred covariates, with HC1 robust standard errors.

    The fitted form is y = a + b * treatment + c' * (covariates - their mean): no interaction, so one slope c is shared
    by both arms. The coefficient b is the effect; it equals the CUPED difference with the pooled within-arm theta.
    """
    y = np.asarray(y, dtype=float)
    arm = np.asarray(arm, dtype=float)
    x = np.asarray(covariates, dtype=float)
    x = x.reshape(len(y), -1)
    design = np.column_stack([np.ones(len(y)), arm, x - x.mean(axis=0)])
    fit = sm.OLS(y, design).fit(cov_type="HC1")
    z = sps.norm.ppf(0.975)
    diff, se = float(fit.params[1]), float(fit.bse[1])
    return Estimate(diff, se, diff - z * se, diff + z * se, float(fit.pvalues[1]),
                    int((arm == 0).sum()), int((arm == 1).sum()))


@dataclass(frozen=True)
class Predictor:
    """A linear predictor: an intercept and one coefficient per feature column."""

    coef: np.ndarray

    def predict(self, features):
        """The predicted value for each row of `features` (an n by k array of the same columns the fit used)."""
        features = np.asarray(features, dtype=float).reshape(len(features), -1)
        return np.column_stack([np.ones(len(features)), features]) @ self.coef


def cupac_fit(features, y):
    """Least-squares predictor of y from the features, fitted on history only.

    Pass the earlier window's features and outcome (for this book, days -56 to -29). The fit never sees test data, so
    the predictions can serve as a covariate for the test outcome without a bias from the outcome itself.
    """
    features = np.asarray(features, dtype=float).reshape(len(y), -1)
    design = np.column_stack([np.ones(len(features)), features])
    coef = np.linalg.lstsq(design, np.asarray(y, dtype=float), rcond=None)[0]
    return Predictor(coef)


def stratified_difference(y, arm, strata):
    """Post-stratified difference: each stratum's treatment-minus-control means, weighted by the stratum's share of
    users.

    Every stratum must hold users in both arms. The variance adds each stratum's two arm variances, weighted by the
    square of its share, so the interval is the one a stratum-by-stratum sum gives.
    """
    y = np.asarray(y, dtype=float)
    arm = np.asarray(arm)
    strata = np.asarray(strata)
    n = len(y)
    diff, var = 0.0, 0.0
    for s in np.unique(strata):
        in_s = strata == s
        a, b = y[in_s & (arm == 0)], y[in_s & (arm == 1)]
        if len(a) < 2 or len(b) < 2:
            raise ValueError(f"stratum {s!r} needs at least two users in each arm")
        w = in_s.sum() / n
        diff += w * (b.mean() - a.mean())
        var += w * w * (a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    se = float(np.sqrt(var))
    z = sps.norm.ppf(0.975)
    p = 2 * sps.norm.sf(abs(diff / se))
    return Estimate(float(diff), se, float(diff - z * se), float(diff + z * se), float(p),
                    int((arm == 0).sum()), int((arm == 1).sum()))


def cupac_features(table, users):
    """Per user over the table's days: orders, sessions, basket cents in thousands, and new-user, city and platform
    columns.

    Orders are in on purpose: the predictor is fitted to the next window's orders, so the lagged outcome is its
    strongest feature. Only pre-test tables go in; the test's outcome and the arm are never features.
    """
    cols = [table.orders.sum(axis=1), table.sessions.sum(axis=1), table.cents.sum(axis=1) / 1000, users.is_new,
            users.city == 1, users.city == 2, users.platform == 1, users.platform == 2]
    return np.column_stack(cols).astype(float)


def in_sample_share(y, predicted):
    """The share of y's variance a prediction explains, in sample: 1 - SSE / SST. Print it labelled in-sample."""
    y = np.asarray(y, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    return float(1 - ((y - predicted) ** 2).sum() / ((y - y.mean()) ** 2).sum())
