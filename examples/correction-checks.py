"""The twenty p-values of one simulated readout, adjusted by hand and checked against scipy and statsmodels.

Bonferroni, Holm and Benjamini-Hochberg are each written out here for the sorted p-values, then unsorted; the lib
versions, scipy's false_discovery_control and statsmodels' multipletests must give the same numbers. The figure
draws the sorted p-values beside each correction's threshold.
"""
import lib  # first: fixes threads and seeds before any numerical library loads
import numpy as np
from scipy import stats as sps
from statsmodels.stats.multitest import multipletests

from lib import corrections as c, world
from lib.figures import ACCENT, INK, MUTED, new_figure, save

ALPHA = 0.05
readout = c.twenty_metric_readout(world.stream("example/correction-checks"))
c.split_check(readout.labels, c.ARMS, c.SHARES)
p = np.array([est.p for est in c.readout_estimates(readout)])
m = len(p)

# By hand, on the sorted p-values: Bonferroni multiplies by m; Holm and BH take running extremes of the scaled values.
order = np.argsort(p)
ps, ranks = p[order], np.arange(1, m + 1)
bonf = np.minimum(1, m * ps)
holm_hand = np.minimum(1, np.maximum.accumulate((m - ranks + 1) * ps))
bh_hand = np.minimum(1, np.minimum.accumulate(((m / ranks) * ps)[::-1])[::-1])
lib_version = {"bonferroni": c.bonferroni, "holm": c.holm, "bh": c.benjamini_hochberg}
by_hand = {}
for name, adjusted in (("bonferroni", bonf), ("holm", holm_hand), ("bh", bh_hand)):
    by_hand[name] = np.empty(m)
    by_hand[name][order] = adjusted
    assert np.allclose(by_hand[name], lib_version[name](p))  # the same numbers from lib
assert np.allclose(by_hand["bh"], sps.false_discovery_control(p, method="bh"))
assert np.allclose(by_hand["bonferroni"], multipletests(p, method="bonferroni")[1])
assert np.allclose(by_hand["holm"], multipletests(p, method="holm")[1])
print(f"metrics: {m}, smallest p-value on: {c.NAMES[int(np.argmin(p))]}")
print("checks: by hand = lib = scipy/statsmodels for Bonferroni, Holm and Benjamini-Hochberg")
for name, label in (("none", "uncorrected"), ("bonferroni", "Bonferroni"), ("holm", "Holm"), ("bh", "BH")):
    print(f"significant at {ALPHA:.0%}, {label}: {int(c.reject(p, name, ALPHA).sum())} of {m}")

# The figure: sorted p-values against each method's threshold for the rank (Bonferroni flat, Holm stepped, BH a line).
fig, ax = new_figure()
ax.plot(ranks, ps, "o", color=INK, label="p-value, sorted")
ax.axhline(ALPHA / m, color=MUTED, linestyle="--", linewidth=1, label="Bonferroni: 0.05 / m")
ax.plot(ranks, ALPHA / (m - ranks + 1), color=ACCENT, linewidth=1.5, label="Holm: 0.05 / (m - rank + 1)")
ax.plot(ranks, ALPHA * ranks / m, color=MUTED, linestyle=":", linewidth=1.5, label="BH: 0.05 × rank / m")
ax.set(xlabel="rank of the p-value", ylabel="p-value", yscale="log", ylim=(1e-11, 1), xticks=ranks[::2])
ax.legend(loc="lower right", fontsize=8)
save(fig, "p-values-against-thresholds")
