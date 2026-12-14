"""Compare orders per user between the two arms of the reorder-button test: the difference, its 95% interval and p-value.

The interval and p-value come from the normal approximation in lib.stats.difference. scipy's Welch t-test is printed
beside them as a check. The simulator's true effect is printed last and is never used by the analysis.
"""
import lib  # first: fixes threads and seeds before any numerical library loads
from dataclasses import replace

from scipy import stats as sps

from lib import metrics, plans, stats, world


def p_text(p):
    """The p-value as the book prints it: three decimals, or "< 0.001" below that."""
    return f"{p:.3f}" if p >= 0.001 else "< 0.001"


run = world.run_experiment("reorder-button")
test = run.days >= 0  # the 14 test days
# orders_per_user sums every day in the table it is given, so the history days are dropped first.
window = replace(run.observed, orders=run.observed.orders[:, test])
per_user = metrics.orders_per_user(window, ["control", "treatment"])
control, treatment = per_user["control"], per_user["treatment"]

est = stats.difference(control, treatment)  # treatment minus control
welch = sps.ttest_ind(treatment, control, equal_var=False)  # Welch: unequal variances, as the standard error assumes

print(f"control orders per user: {control.mean():.3f}")
print(f"treatment orders per user: {treatment.mean():.3f}")
print(f"difference: {est.diff:+.3f} orders per user")
print(f"relative difference: {est.diff / control.mean():+.1%}")
print(f"95% interval: [{est.low:.3f}, {est.high:.3f}]")
print(f"n: {est.n_a:,} control, {est.n_b:,} treatment")
print(f"p-value: {p_text(est.p)}")
print(f"scipy p-value (Welch): {p_text(welch.pvalue)}")
assert abs(est.p - welch.pvalue) < 0.01  # the normal approximation agrees with scipy at this size

# The planted truth: model expectations over the test, computed by the simulator, not estimated from the draws.
truth_control, truth_treatment = world.expected_means("reorder-button", "orders_per_user")
true_diff = world.expected_difference("reorder-button", "orders_per_user")
true_rel = true_diff / truth_control
print(f"true effect (simulator): {true_diff:+.3f} orders per user")
print(f"true effect (simulator), relative: {true_rel:+.1%}")
# The planted multiplier (plan truth.toml) and the model expectation agree to a tenth of a point.
assert abs(true_rel - plans.load_truth("reorder-button")["truth"]["orders_per_user"]["relative"]) < 0.001
