"""A Beta-binomial posterior for the share of users who order on reorder-button, beside the normal-approximation interval.

Each arm's share has a uniform Beta prior, so its posterior is Beta(1 + ordered, 1 + not ordered). The difference of the
two posteriors is drawn, and read as an interval, a chance to beat control and an expected loss.
"""
import lib  # first: fixes threads and seeds before any numerical library loads
from dataclasses import replace

import numpy as np

from lib import assign, bayes, metrics, plans, stats, world

run = world.run_experiment("reorder-button")
test = run.days >= 0
window = replace(run.observed, orders=run.observed.orders[:, test])
ordered = metrics.user_sums(window, "orders", ["control", "treatment"])
ordered = {arm: (values > 0).astype(float) for arm, values in ordered.items()}  # one 0/1 per user: ordered in the test
counts = [len(ordered["control"]), len(ordered["treatment"])]
srm_chi2, srm_p = assign.srm_chi_square(counts, [0.5, 0.5])
print(f"split check (SRM), p: {srm_p:.3f}")
assert srm_p >= 0.001  # the assigned split matches the plan, so the arms are compared as randomised
print(f"n: {counts[0]:,} control, {counts[1]:,} treatment")

rng = world.stream("example/beta-binomial")
control = bayes.beta_draws(bayes.beta_posterior(ordered["control"].sum(), counts[0]), rng)
treated = bayes.beta_draws(bayes.beta_posterior(ordered["treatment"].sum(), counts[1]), rng)
est = stats.difference(ordered["control"], ordered["treatment"])  # treatment minus control, normal approximation
truth = world.expected_difference("reorder-button", "users_ordering")
print(f"true effect (simulator), absolute: {truth:+.3f} share of users")
print(f"control share: {ordered['control'].mean():.3f}; treatment share: {ordered['treatment'].mean():.3f}")
print(f"difference, normal approximation: {est.diff:+.3f}, 95% interval [{est.low:.3f}, {est.high:.3f}]")
low, high = bayes.interval(treated - control)
print(f"difference, posterior: {np.mean(treated - control):+.3f}, 95% interval [{low:.3f}, {high:.3f}]")
print(f"chance the treatment beats control: {bayes.chance_to_beat(treated, control):.3f}")
loss = bayes.expected_loss(treated, control)
print(f"expected loss of choosing the treatment, users per 100,000: {100_000 * loss:.2f}")
