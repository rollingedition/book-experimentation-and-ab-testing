"""Count the Upworthy archive's tests whose impressions split unevenly across arms, by the month each was first seen, at
p < 0.001 against an equal split. The equal split is the book's assumption, not a fact the archive records, so each test
is checked by hand and again with scipy's chisquare, which assumes equal counts by default."""
import lib  # first: fixes threads and seeds before any numerical library loads
import numpy as np
from scipy import stats as sps

from lib import archives
from lib.figures import ACCENT, INK, new_figure, save

LINE = 0.001
WINDOW = ("2013-06", "2014-01")  # the months where most flags fall, from the table below

df = archives.load_upworthy()
by_month = archives.upworthy_srm_by_month(df, p_flag=LINE)
tests, flagged = int(by_month["tests"].sum()), int(by_month["flagged"].sum())
window = by_month[by_month["month"].between(*WINDOW)]
print(f"tests: {tests:,}")
print(f"flagged at p < 0.001: {flagged:,} of {tests:,} tested ({flagged / tests:.1%})")
print(f"expected by chance at p < 0.001: {tests * LINE:.1f}")
print(f"flagged, first seen {WINDOW[0]} to {WINDOW[1]}: {int(window['flagged'].sum()):,}")

# Every test by hand, then scipy's chisquare, which must agree on each. The flagged ones are kept for the checks.
flags = []  # (p, test ID, impressions by arm)
for test_id, arms in df.groupby("test_id", sort=True):
    imp = arms["impressions"].to_numpy(dtype=float)
    expected = imp.sum() / len(imp)  # the equal split
    chi2 = float(((imp - expected) ** 2 / expected).sum())
    p = float(sps.chi2.sf(chi2, len(imp) - 1))
    stat, p_scipy = sps.chisquare(imp)  # scipy's default: equal expected counts
    assert abs(stat - chi2) < 1e-6 * max(1.0, chi2) and abs(p_scipy - p) < 1e-9
    if p < LINE:
        flags.append((p, test_id, imp))
assert len(flags) == flagged  # the by-hand count matches the table

# The flagged test with the smallest p, by test ID only, with its impressions in arm order.
p, test_id, imp = min(flags, key=lambda f: (f[0], f[1]))
print(f"flagged test with the smallest p: {test_id}")
for index, count in enumerate(imp):
    print(f"{test_id}, arm {index}: {int(count):,} impressions")

# The months with the most flags, most first, ties by month.
for row in by_month.sort_values(["flagged", "month"], ascending=[False, True]).head(2).itertuples():
    print(f"most flags, {row.month}: {int(row.flagged):,} of {int(row.tests):,} tested")

fig, ax = new_figure()
colours = [ACCENT if WINDOW[0] <= m <= WINDOW[1] else INK for m in by_month["month"]]
ax.bar(np.arange(len(by_month)), by_month["share"], color=colours)
ax.set_xticks(np.arange(len(by_month)), by_month["month"], rotation=90)
ax.set_ylabel("share of tests flagged")
ax.set_xlabel("month first seen")
save(fig, "flagged-tests-by-month")
