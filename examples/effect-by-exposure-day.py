"""Home-feed's effect on orders per user, by day since each user's first exposure and by calendar day, against the truth.

The 56-day test gives 30,000 established users their first look on day 0 and 10,000 lapsed users on days 0 to 6. Each
day's effect is the treatment mean minus the control mean of that day's completed orders, as a share of control's mean.
The days-since-exposure lines carry the point: each day's interval is wider than the truth's whole fall.
"""
import lib  # first: fixes threads and seeds before any numerical library loads

import numpy as np

from lib import designs, world
from lib.figures import ACCENT, INK, new_figure, save

NAME = "home-feed"
SHOW = 28  # days 0 to 27 after exposure, and calendar days 0 to 27
run = world.run_experiment(NAME)
pop = run.population
control, treated = world.EXPERIMENTS[NAME].arms
designs.split_gate(run.labels, (control, treated), (0.5, 0.5))

# Truth: expected completed orders per user on days 0 to 33 (a user first exposed on day 6 reaches day 33 at offset 27).
truth_days = np.arange(34)
expected = designs.expected_by_day(NAME, pop.users, pop.first_exposure, truth_days)
orders = run.observed.orders.T  # (days, users), days -28 to 55
zeros = np.zeros(len(pop.first_exposure), dtype=np.int64)
offsets = np.arange(SHOW)
series = {}
for label, first in (("days since exposure", pop.first_exposure), ("calendar day", zeros)):
    est = designs.column_relatives(designs.at_offsets(orders, run.days, first, offsets), run.labels, control, treated)
    truth = designs.truth_at_offsets(expected, truth_days, first, offsets, control, treated)
    designs.print_effects(label, est, truth)
    series[label] = (est, truth)
assert series["days since exposure"][1][0] > series["days since exposure"][1][-1], "novelty decays in the planted truth"

fig, (left, right) = new_figure(columns=2)
for ax, (label, (est, truth)) in zip((left, right), series.items()):
    rels = np.array([r.rel for r in est])
    lows = np.array([r.low for r in est])
    highs = np.array([r.high for r in est])
    ax.errorbar(offsets, rels, yerr=[rels - lows, highs - rels], fmt="o", ms=3, color=ACCENT, ecolor=ACCENT, lw=0.8)
    ax.plot(offsets, truth, color=INK, linestyle="--", label="true effect (simulator)")
    ax.axhline(0, color=INK, lw=0.6)
    ax.set_xlabel(label)
left.set_ylabel("orders per user, relative to control")
right.legend(loc="upper right")
save(fig, "effect-by-days-since-exposure")
