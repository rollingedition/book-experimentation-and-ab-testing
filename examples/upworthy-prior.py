"""A prior for test effects from the Upworthy tests the flags left in, and the shrinkage it gives the largest raw effects.

Each test contributes one contrast: its second arm's click-through rate minus its first arm's, by position; a test's other arms are not used. Tests with
an uneven impressions split (p < 0.001) are dropped first. The prior is Normal, fitted by the method of moments, and
each test's raw effect is pulled toward it by its own standard error. Effects are in percentage points; tests are named
by ID only.
"""
import lib  # first: fixes threads and seeds before any numerical library loads
import numpy as np

from lib import archives, bayes, sequential as sq

df = archives.load_upworthy()
c = bayes.upworthy_contrasts(df)
keep = ~c["flagged"]
effect, se, ids = 100 * c["effect"][keep], 100 * c["se"][keep], c["test_id"][keep]  # percentage points
print(f"tests with two or more arms: {len(c['test_id']):,}")
print(f"tests with exactly two arms: {int((df.groupby('test_id').arm_index.nunique() == 2).sum()):,}")
print(f"flagged for an uneven split, p < 0.001, dropped: {int(c['flagged'].sum()):,}")
print(f"tests used for the prior: {len(effect):,}")

mu, tau2 = bayes.fit_normal_prior(effect, se)
print(f"prior mean, points of click-through rate: {mu:+.2f}")
print(f"prior spread (SD), points: {np.sqrt(tau2):.2f}")
median_se = float(np.median(se))
print(f"median standard error of a test's contrast, points: {median_se:.2f}")
print(f"weight on a test's own estimate, median standard error: {tau2 / (tau2 + median_se**2):.2f}")

shrunk = bayes.shrink(effect, se, mu, tau2)
order = np.lexsort((ids, -effect))  # largest raw effect first; ties by test ID
for i in order[:10]:
    print(f"test {ids[i]}: raw {effect[i]:+.2f}, shrunk {shrunk[i]:+.2f}")

top = order[: int(np.ceil(0.01 * len(effect)))]
print(f"raw minus shrunk, top 1%, points: {sq.mean_text(effect[top] - shrunk[top], places=2)}")
