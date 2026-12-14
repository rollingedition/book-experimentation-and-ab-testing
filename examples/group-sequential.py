"""A test read at three planned looks, with alpha spent across them: boundaries, false wins, power and stopping days.

The looks are days 3, 6 and 14, chosen from the test's information so that they sit near one third, two thirds and
the end. Each look's spend comes from a spending function (`sequential.spent`), and simulation finds the boundary that
spends it (`sequential.boundaries`). Paths are Normal, as in peeking-aa.
"""
import lib  # first: fixes threads and seeds before any numerical library loads
import numpy as np

from lib import sequential as sq, world

RUNS, N, EFFECT = 2_000, 25_000, 0.05   # tests, users per arm, and the planted relative effect (chapter 4's MDE)
LOOK_DAYS = (3, 6, 14)                  # planned looks, 1-based days
looks = [day - 1 for day in LOOK_DAYS]

run = world.run_experiment("aa-split")  # the covariance of users' running totals comes from a simulated arm
test = run.days >= 0
orders = run.observed.orders[:, test].astype(float)
cov, means = sq.cumulative_model(orders[run.labels == "control"], orders[run.labels == "treatment"])
info, corr = sq.information_fractions(cov, means, looks), sq.look_corr(cov, looks)

print(f"users per arm: {N:,}")
print("information at each look, share of the last: " + ", ".join(f"{t:.3f}" for t in info))
print("information at each look if every day added the same, share of the last: " + ", ".join(f"{d / 14:.3f}" for d in LOOK_DAYS))
obf = sq.boundaries(corr, info, "obrien-fleming")
pocock = sq.boundaries(corr, info, "pocock")
print("boundary, O'Brien-Fleming-type spending: " + ", ".join(f"{c:.3f}" for c in obf))
print("boundary, Pocock-type spending: " + ", ".join(f"{c:.3f}" for c in pocock))
print(f"boundary at the last look, O'Brien-Fleming-type: {obf[-1]:.3f}")

rng = world.stream("example/group-sequential")
aa = sq.peek_aa(cov, N, RUNS, rng)[:, looks]
first_aa = sq.first_look(np.abs(aa) >= obf)
print("true effect (simulator), relative, A/A: +0.0%")
print(f"false wins, any of 3 looks, spending: {sq.share_text(int((first_aa >= 0).sum()), RUNS)}")

alt = sq.peek_aa(cov, N, RUNS, rng, effect=EFFECT, means=means)  # days 1 to 14 for the fixed test
first = sq.first_look(np.abs(alt[:, looks]) >= obf)
print(f"true effect (simulator), relative, power runs: +{EFFECT:.1%}")
print(f"power, any of 3 looks: {sq.share_text(int((first >= 0).sum()), RUNS)}")
print(f"power, fixed test at day 14: {sq.share_text(int((np.abs(alt[:, -1]) >= 1.96).sum()), RUNS)}")
print(f"stopping day, runs that stop early or at day 14: {sq.mean_text(sq.stopping_day(first, looks, 14))}")

se_rel = np.sqrt(2 * cov[-1, -1] / N) / means[-1]   # the end-of-test standard error, relative to control's mean
print(f"half-width at day 14, relative, last planned look's boundary: +/-{obf[-1] * se_rel:.3f} (n = {N:,} per arm)")
print(f"half-width at day 14, relative, fixed test: +/-{1.96 * se_rel:.3f} (n = {N:,} per arm)")
