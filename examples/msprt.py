"""An always-valid test: a mixture likelihood ratio read at every day, and its confidence sequence.

The ratio mixes the relative effect over a Normal prior with scale TAU, the planned 5% effect. Reading it on every day
and stopping at the first day it reaches 20 (1 / 0.05) keeps the chance of a false win under 5%, however often it is
read, by Ville's inequality. Paths are Normal, as in peeking-aa.
"""
import lib  # first: fixes threads and seeds before any numerical library loads
import numpy as np

from lib import sequential as sq, world

RUNS, N, EFFECT, TAU = 2_000, 25_000, 0.05, 0.05   # tests, users per arm, planted effect, prior scale (relative)
THRESHOLD = np.log(1 / 0.05)                        # reject when the mixture ratio reaches 1 / alpha
TAUS = (0.02, 0.03, 0.05, 0.08)                     # prior scales tried, relative

run = world.run_experiment("aa-split")  # the covariance of users' running totals comes from a simulated arm
test = run.days >= 0
orders = run.observed.orders[:, test].astype(float)
cov, means = sq.cumulative_model(orders[run.labels == "control"], orders[run.labels == "treatment"])

rng = world.stream("example/msprt")
logl_aa = sq.log_mixture_lr(cov, means, N, sq.differences(cov, N, RUNS, rng), TAU)
false_wins = (logl_aa >= THRESHOLD).any(axis=1)
print(f"mixture prior scale (tau), relative: {TAU:.1%}")
print("true effect (simulator), relative, A/A: +0.0%")
print(f"false wins, any of 14 daily looks: {sq.share_text(int(false_wins.sum()), RUNS)}")

alt = sq.differences(cov, N, RUNS, rng, effect=EFFECT, means=means)
logl = sq.log_mixture_lr(cov, means, N, alt, TAU)
detected = (logl >= THRESHOLD).any(axis=1)
print(f"true effect (simulator), relative, power runs: +{EFFECT:.1%}")
print(f"detected, any of 14 daily looks: {sq.share_text(int(detected.sum()), RUNS)}")
stop = np.argmax(logl >= THRESHOLD, axis=1) + 1  # first day at the threshold; argmax is 0 where none is
stop = np.where(detected, stop, 14)
print(f"stopping day, runs that stop early or at day 14: {sq.mean_text(stop)}")
sweep = [(sq.log_mixture_lr(cov, means, N, alt, tau) >= THRESHOLD).any(axis=1) for tau in TAUS]
print("prior scales tried (tau), relative: " + ", ".join(f"{tau:.1%}" for tau in TAUS))
print(f"detected at each prior scale tried, share and 95% interval: {sq.share_intervals_text([int(d.sum()) for d in sweep], RUNS)}; n = {RUNS:,} runs each")
print(f"z the mixture needs at day 14, at the prior scale used: {sq.mixture_z_boundary(cov, means, N, TAU, 14):.2f}")

low, high = sq.confidence_sequence(cov, means, N, alt, TAU)
print(f"half-width of the confidence sequence at day 14, relative: +/-{(high[:, -1] - low[:, -1]).mean() / 2:.3f} "
      f"(mean over {RUNS:,} runs, n = {N:,} per arm)")
