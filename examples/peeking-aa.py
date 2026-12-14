"""Looking at an A/A test every day and stopping at the first "win": the false-win share, against the share at the end.

The two arms have the same app, so every significant result is a false win. The test is Normal paths from the
covariance of the users' running totals in an aa-split run; the shortcut is checked against full-user resamples.
"""
import lib  # first: fixes threads and seeds before any numerical library loads
import numpy as np

from lib import plans, power, sequential as sq, world

RUNS, N = 2_000, 20_000  # tests, and users per arm
Z = 1.959964             # two-sided 5% critical value of a fixed test

run = world.run_experiment("aa-split")
test = run.days >= 0
orders = run.observed.orders[:, test].astype(float)
cov, means = sq.cumulative_model(orders[run.labels == "control"], orders[run.labels == "treatment"])

truth = plans.load_truth("aa-split")["truth"]["orders_per_user"]["relative"]
print(f"true effect (simulator), relative: {truth:+.1%}")  # no change was planted
print(f"variance of a user's 14-day orders: {orders.sum(axis=1).var():.3f}")
print(f"sum of the 14 daily variances: {orders.var(axis=0).sum():.3f}")

z = sq.peek_aa(cov, N, RUNS, world.stream("example/peeking-aa"))  # tests x 14 daily looks
end = np.abs(z[:, -1]) >= Z
any_day = (np.abs(z) >= Z).any(axis=1)
print(f"false wins at the end, day 14: {sq.share_text(int(end.sum()), RUNS)}")
print(f"false wins at any of 14 daily looks: {sq.share_text(int(any_day.sum()), RUNS)}")

# The shortcut against full-user tests: 200 resamples of this run's users, with each look's sample variances.
check = sq.resample_z(orders, N, 200, world.stream("example/peeking-aa/check"))
check_end = int((np.abs(check[:, -1]) >= Z).sum())
check_any = int((np.abs(check) >= Z).any(axis=1).sum())
print(f"full-user check, false wins at the end, day 14: {sq.share_text(check_end, 200)}")
print(f"full-user check, false wins at any daily look: {sq.share_text(check_any, 200)}")
low, high = power.wilson_interval(check_end, 200)
assert low <= end.mean() <= high  # the shortcut's end share lies within the full-user check's interval
low_any, high_any = power.wilson_interval(check_any, 200)
assert low_any <= any_day.mean() <= high_any  # and so does its any-look share
