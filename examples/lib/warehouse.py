"""The CUPED estimate from per-arm sums alone, computed in DuckDB SQL (chapter 6).

These per-arm sums are all that the estimate needs: with them, the count, the means, the variances and the covariance of
each arm are exact, so the adjusted estimate and its interval come out the same as from the user-level values. Sums of
integers are exact in DuckDB (SUM of a BIGINT square returns HUGEINT). The within-arm sums of squares and
cross-products are exact fractions; theta and the variances are floats.
"""
from fractions import Fraction
import math

import pandas as pd
from scipy import stats as sps

from lib.stats import Estimate

ARM_SUMS_SQL = """
SELECT arm, COUNT(*) AS n, SUM(y) AS sum_y, SUM(x) AS sum_x,
       SUM(y * y) AS sum_yy, SUM(x * x) AS sum_xx, SUM(x * y) AS sum_xy
FROM trial
GROUP BY arm
ORDER BY arm
"""


def arm_sums(con, table):
    """Per-arm n, sums of y and x, sums of squares and the cross-product, from a DuckDB connection.

    `table` is a DataFrame with a text column `arm` and integer columns `y` (the outcome) and `x` (the covariate).
    Returns one row per arm, sorted by arm name, with values as exact Python integers.
    """
    frame = table[["arm", "y", "x"]].astype({"y": "int64", "x": "int64"})
    con.register("trial", frame)
    rows = con.execute(ARM_SUMS_SQL).fetchall()
    con.unregister("trial")
    return pd.DataFrame(rows, columns=["arm", "n", "sum_y", "sum_x", "sum_yy", "sum_xx", "sum_xy"]).set_index("arm")


def estimate_from_sums(sums):
    """The CUPED estimate (treatment minus control) from `arm_sums` output, with its normal interval.

    The coefficient is the pooled within-arm theta, sum of the arms' cross-products over sum of their x-variances.
    The control arm is the first arm in sorted order; the adjusted variance of each arm is that of y - theta * x.
    """
    if len(sums) != 2:
        raise ValueError("estimate_from_sums needs exactly two arms")
    arms = list(sums.index)
    centred = {}
    for arm in arms:
        row = sums.loc[arm]
        n = int(row["n"])
        sy, sx = Fraction(int(row["sum_y"])), Fraction(int(row["sum_x"]))
        # Within-arm sums of squares and cross-product, centred on the arm's mean, kept exact as fractions.
        centred[arm] = {
            "n": n,
            "yy": Fraction(int(row["sum_yy"])) - sy * sy / n,
            "xx": Fraction(int(row["sum_xx"])) - sx * sx / n,
            "xy": Fraction(int(row["sum_xy"])) - sx * sy / n,
            "mean_y": float(sy / n),
            "mean_x": float(sx / n),
        }
    theta = float(sum(c["xy"] for c in centred.values()) / sum(c["xx"] for c in centred.values()))
    control, treatment = centred[arms[0]], centred[arms[1]]
    adjusted = {}
    for arm, c in centred.items():
        ss = float(c["yy"]) - 2 * theta * float(c["xy"]) + theta * theta * float(c["xx"])
        adjusted[arm] = {"mean": c["mean_y"] - theta * c["mean_x"], "var": ss / (c["n"] - 1)}
    a, b = adjusted[arms[0]], adjusted[arms[1]]
    diff = b["mean"] - a["mean"]
    se = math.sqrt(a["var"] / control["n"] + b["var"] / treatment["n"])
    z = sps.norm.ppf(0.975)
    p = 2 * sps.norm.sf(abs(diff / se))
    return Estimate(diff, se, diff - z * se, diff + z * se, p, control["n"], treatment["n"])
