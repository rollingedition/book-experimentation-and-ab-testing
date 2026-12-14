"""The same CUPED adjustment three ways: this book's regression code, statsmodels, and tea-tasting's covariate option.

All three fit y = a + b * treatment + c * (covariate - its mean), with no interaction, so one slope serves both arms;
b is the effect. The HC1 robust standard errors are the regression's; tea-tasting fits its own covariate slope.
They should agree to three decimals, and the assertions check that they do.
"""
import lib  # first: fixes threads and seeds before any numerical library loads

import pandas as pd
import statsmodels.formula.api as smf
import tea_tasting as tt

from lib import variance, world

run = world.run_experiment("free-delivery-threshold")
test, pre = run.days >= 0, run.days < 0
arm = (run.labels == "treatment").astype(int)  # 0 for control, 1 for treatment
y = run.observed.orders[:, test].sum(axis=1).astype(float)  # orders over the 14 test days
x = run.observed.orders[:, pre].sum(axis=1).astype(float)  # orders over the 28 days before the test
n = len(y)

book = variance.regression_adjust(y, arm, x)  # this book's code: OLS with HC1 standard errors
frame = pd.DataFrame({"orders": y, "treatment": arm, "covariate": x - x.mean()})
fit = smf.ols("orders ~ treatment + covariate", data=frame).fit(cov_type="HC1")  # statsmodels, formula form
low, high = fit.conf_int().loc["treatment"]
# tea-tasting's Mean with a covariate: its own CUPED fit, on a frame with one row per user and the arm as text.
users = pd.DataFrame({"variant": run.labels, "orders": y, "orders_pre_28d": x})
result = tt.Experiment(orders=tt.Mean("orders", covariate="orders_pre_28d")).analyze(users, control="control")
tea = result["orders"]

print(f"book's regression code, diff: {book.diff:+.3f} orders per user, interval [{book.low:.3f}, {book.high:.3f}], "
      f"n = {n:,}")
print(f"statsmodels OLS, diff: {fit.params['treatment']:+.3f} orders per user, interval [{low:.3f}, {high:.3f}], "
      f"n = {n:,}")
print(f"tea-tasting Mean with covariate, diff: {tea.effect_size:+.3f} orders per user, interval "
      f"[{tea.effect_size_ci_lower:.3f}, {tea.effect_size_ci_upper:.3f}], n = {n:,}")
# The book's code and statsmodels fit the same design, so they agree to rounding error.
assert abs(book.diff - fit.params["treatment"]) < 1e-9
assert abs(book.high - high) < 1e-6
# tea-tasting differs in the sixth decimal: it fits its slope over both arms pooled, without centring each arm first.
assert abs(book.diff - tea.effect_size) < 0.0005
