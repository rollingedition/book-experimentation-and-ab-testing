"""An A/A test: the two arms get the same app, so the planted difference is zero and any estimate is noise.

The lines are those of compare-orders, run on the aa-split experiment. The interval should include zero about
95% of the time over repeated splits; one split shows one draw.
"""
import lib  # first: fixes threads and seeds before any numerical library loads
from dataclasses import replace

from scipy import stats as sps

from lib import metrics, plans, stats, world


def p_text(p):
    """The p-value as the book prints it: three decimals, or "< 0.001" below that."""
    return f"{p:.3f}" if p >= 0.001 else "< 0.001"


run = world.run_experiment("aa-split")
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

# No change was planted, so the model expectations of the two arms are equal.
truth_control, truth_treatment = world.expected_means("aa-split", "orders_per_user")
true_diff = world.expected_difference("aa-split", "orders_per_user")
true_rel = true_diff / truth_control
print(f"true effect (simulator): {true_diff:+.3f} orders per user")
print(f"true effect (simulator), relative: {true_rel:+.1%}")
# The planted relative effect (plan truth.toml) is zero, and the model expectation agrees to a tenth of a point.
assert abs(true_rel - plans.load_truth("aa-split")["truth"]["orders_per_user"]["relative"]) < 0.001
