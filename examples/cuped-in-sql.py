"""The CUPED estimate computed from per-arm sums in DuckDB SQL, beside the same estimate computed in Python.

The warehouse returns each arm's count, sums of the outcome and covariate, and their squares and cross-product; those
sums are enough to rebuild the adjusted difference and its interval exactly. The two estimates agree to the digits.
"""
import lib  # first: fixes threads and seeds before any numerical library loads

import duckdb
import pandas as pd

from lib import stats, variance, warehouse, world

run = world.run_experiment("free-delivery-threshold")
test, pre = run.days >= 0, run.days < 0
arm = (run.labels == "treatment").astype(int)  # 0 for control, 1 for treatment
y = run.observed.orders[:, test].sum(axis=1).astype("int64")  # integer orders over the 14 test days
x = run.observed.orders[:, pre].sum(axis=1).astype("int64")  # integer orders in the 28 days before the test
table = pd.DataFrame({"arm": run.labels, "y": y, "x": x})

con = duckdb.connect()  # an in-memory DuckDB database; nothing is written to disk
sums = warehouse.arm_sums(con, table)
sql = warehouse.estimate_from_sums(sums)
print(f"treatment sum of orders in the test, exact: {int(sums.loc['treatment', 'sum_y']):,}")
print(f"SQL CUPED difference: {sql.diff:+.3f} orders per user, interval [{sql.low:.3f}, {sql.high:.3f}], "
      f"n = {sql.n_a + sql.n_b:,}")

# The same estimate from the user-level values in Python, with the within-arm theta.
theta = variance.cuped_theta(y, x, arm=arm)
adjusted = variance.cuped_adjust(y, x, theta)
python = stats.difference(adjusted[arm == 0], adjusted[arm == 1])
print(f"Python CUPED difference: {python.diff:+.3f} orders per user, interval [{python.low:.3f}, {python.high:.3f}], "
      f"n = {python.n_a + python.n_b:,}")
assert abs(sql.diff - python.diff) < 1e-9 and abs(sql.se - python.se) < 1e-9  # sums give the same numbers
