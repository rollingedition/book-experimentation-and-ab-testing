"""Analyse one reorder-button run with tea-tasting and with this book's own Welch function: the same numbers.

tea-tasting is a library for experiment analysis. Its Mean metric gives the difference, its interval and its p-value
for the same run. The book's stats.welch gives the same three numbers from scipy. Both are printed, and the example
asserts that they agree to the third decimal. The point is that the three pairs of printed lines match, which the
example asserts.
"""
import lib  # first: fixes threads and seeds before any numerical library loads
from dataclasses import replace

import numpy as np
import pandas as pd
import tea_tasting as tt

from lib import metrics, stats, world


def p_text(p):
    """The p-value as the book prints it: three decimals, or "< 0.001" below that."""
    return f"{p:.3f}" if p >= 0.001 else "< 0.001"


run = world.run_experiment("reorder-button")
test = run.days >= 0  # the 14 test days
# One row per user: the arm they were assigned and their completed orders over the test.
window = replace(run.observed, orders=run.observed.orders[:, test])
data = pd.DataFrame({"variant": np.asarray(window.arm, dtype=str), "orders": window.orders.sum(axis=1)})

experiment = tt.Experiment(orders=tt.Mean("orders"))  # Welch's t test by default
result = experiment.analyze(data, control="control")["orders"]
per_user = metrics.orders_per_user(window, ["control", "treatment"])
book = stats.welch(per_user["control"], per_user["treatment"])

print(f"tea-tasting effect: {result.effect_size:+.3f} orders per user")
print(f"tea-tasting 95% interval: [{result.effect_size_ci_lower:.3f}, {result.effect_size_ci_upper:.3f}]")
print(f"tea-tasting p-value: {p_text(result.pvalue)}")
print(f"book's Welch effect: {book.diff:+.3f} orders per user")
print(f"book's Welch 95% interval: [{book.low:.3f}, {book.high:.3f}]")
print(f"book's Welch p-value: {p_text(book.p)}")
print(f"n: {book.n_a:,} control, {book.n_b:,} treatment")

# tea-tasting and the book's function agree to the printed digits: the same effect, interval ends and p-value.
assert f"{result.effect_size:.3f}" == f"{book.diff:.3f}"
assert f"{result.effect_size_ci_lower:.3f}" == f"{book.low:.3f}"
assert f"{result.effect_size_ci_upper:.3f}" == f"{book.high:.3f}"
assert p_text(result.pvalue) == p_text(book.p)
