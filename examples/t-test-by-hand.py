"""Welch's t-test for the reorder-button difference, worked by hand from each arm's mean and variance.

The standard error adds the two arms' variances of their means, the degrees of freedom come from the Welch-Satterthwaite
formula, and the interval and p-value come from the t distribution. scipy's ttest_ind(equal_var=False) is printed
beside them as a check, and the normal approximation from chapter 1 as a second one. The prose rests on the difference,
its 95% interval and the p-value.
"""
import lib  # first: fixes threads and seeds before any numerical library loads
import math
from dataclasses import replace

from scipy import stats as sps

from lib import metrics, stats, world


def p_text(p):
    """The p-value as the book prints it: three decimals, or "< 0.001" below that."""
    return f"{p:.3f}" if p >= 0.001 else "< 0.001"


run = world.run_experiment("reorder-button")
test = run.days >= 0  # the 14 test days
# orders_per_user sums every day in the table it is given, so the history days are dropped first.
window = replace(run.observed, orders=run.observed.orders[:, test])
per_user = metrics.orders_per_user(window, ["control", "treatment"])
control, treatment = per_user["control"], per_user["treatment"]

# By hand: each arm's variance of its mean, the sample variance over the arm's size.
n_c, n_t = len(control), len(treatment)
var_c = control.var(ddof=1) / n_c
var_t = treatment.var(ddof=1) / n_t
diff = treatment.mean() - control.mean()
se = math.sqrt(var_c + var_t)                                  # standard error of the difference
t = diff / se                                                  # Welch t statistic
df = (var_c + var_t) ** 2 / (var_c**2 / (n_c - 1) + var_t**2 / (n_t - 1))  # Welch-Satterthwaite degrees of freedom
crit = sps.t.ppf(0.975, df)                                    # the t value that leaves 2.5% in each tail
low, high = diff - crit * se, diff + crit * se
p = 2 * sps.t.sf(abs(t), df)                                   # two-sided tail area beyond the observed t

# The same test from two other routes, for checking.
welch = sps.ttest_ind(treatment, control, equal_var=False)
normal = stats.difference(control, treatment)                   # chapter 1's normal approximation
assert abs(t - welch.statistic) < 1e-9 and abs(p - welch.pvalue) < 1e-9
assert abs(low - normal.low) < 0.0005 and abs(high - normal.high) < 0.0005  # the same interval to the printed digit

print(f"control mean: {control.mean():.3f}")
print(f"treatment mean: {treatment.mean():.3f}")
print(f"control n: {n_c:,}")
print(f"treatment n: {n_t:,}")
print(f"difference: {diff:+.3f} orders per user")
print(f"standard error: {se:.3f} orders per user")
print(f"t statistic: {t:.2f}")
print(f"degrees of freedom: {df:,.1f}")
print(f"difference 95% interval: [{low:.3f}, {high:.3f}]")
print(f"p-value: {p_text(p)}")
print(f"scipy t statistic: {welch.statistic:.2f}")
print(f"scipy p-value (Welch): {p_text(welch.pvalue)}")
print(f"normal approximation p-value: {p_text(normal.p)}")
