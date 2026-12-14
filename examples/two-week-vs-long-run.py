"""Home-feed's two-week estimate against the 8-week estimate and the planted long-run effect, in relative orders per user.

Each user's two weeks run from their own first exposure (days 0 to 13 after it); the 8-week window is the whole 56-day
test. The long-run truth is the planted effect after the novelty has faded; each window's own truth is printed beside it.
The two-week line, beside its window's truth and the long run's, carries the point.
"""
import lib  # first: fixes threads and seeds before any numerical library loads

import numpy as np

from lib import designs, plans, world

NAME = "home-feed"
run = world.run_experiment(NAME)
pop = run.population
control, treated = world.EXPERIMENTS[NAME].arms
designs.split_gate(run.labels, (control, treated), (0.5, 0.5))

days = np.arange(56)
expected = designs.expected_by_day(NAME, pop.users, pop.first_exposure, days)
orders = run.observed.orders.T  # (days, users), days -28 to 55
zeros = np.zeros(len(pop.first_exposure), dtype=np.int64)
windows = {
    "two weeks from exposure": (pop.first_exposure, 0, 14),
    "8 weeks (all 56 test days)": (zeros, 0, 56),
}
long_run = plans.load_truth(NAME)["truth"]["orders_per_user"]["long_run_relative"]
print(f"true effect (simulator), long run: {designs.pct(long_run)}")

estimates = {}
window_truths = []
for label, (first, start, length) in windows.items():
    values = designs.in_window(orders, run.days, first, start, length)
    r = designs.relative(values[run.labels == control], values[run.labels == treated])
    truth = designs.truth_relative(
        designs.in_window(expected[control], days, first, start, length),
        designs.in_window(expected[treated], days, first, start, length))
    estimates[label] = r
    window_truths.append(truth)
    print(f"{label}: {designs.relative_text(r)}; true effect (simulator), this window: {designs.pct(truth)}")

# The two-week window's planted truth sits above the long run: novelty is still in it. One run's interval is wider
# than that gap, so the estimate alone does not show it.
assert window_truths[0] > long_run, "novelty is in the two-week window's truth"
