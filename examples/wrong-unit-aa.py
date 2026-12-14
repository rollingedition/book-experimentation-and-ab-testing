"""A/A splits randomised by user, analysed per user and per session: the false wins at 5% for each analysis unit.

The users are aa-split's population over its 14 test days. Each of 4,000 splits gives every user a seeded coin flip
for its arm. Each split then tests orders per session twice: per user, by the delta method on each user's order and
session sums, with users as the units; and per session, with sessions treated as independent. The metric and the
splits are the same, so the difference between the two analyses is the unit.
"""
import itertools
import lib  # first: fixes threads and seeds before any numerical library loads

import numpy as np
from statsmodels.stats.proportion import proportion_confint

from lib import metrics, stats, world

SPLITS = 4_000
ARMS = ("control", "treatment")
run = world.run_experiment("aa-split")
test = metrics.window(run.observed, run.days >= 0)  # the 14 test days
orders = test.orders.sum(axis=1).astype(float)  # per user, over the test days
sessions = test.sessions.sum(axis=1).astype(float)  # every order sits inside one of the user's sessions (plan 3.2)
print(f"users per split: {len(run.population.users):,}, sessions per user: {sessions.mean():.1f}")
print(f"true effect (simulator), orders per session: {world.expected_difference('aa-split', 'orders_per_session'):+.4f}")

# A seeded draw per user stands in for the hash here. An A/A split only needs users assigned independently of their
# behaviour, and chapter 3 showed the hash does that, so a fair coin from the example's own stream does the same.
splits = metrics.random_user_splits(len(run.population.users), SPLITS, world.stream("example/wrong-unit-aa"))
first = next(splits)  # split 0 is also the check below

# The check: split 0's per-session rows, analysed as sessions, give the same p-value as the per-user sums do.
rows, _, flags = world.session_rows(test, world.stream("example/wrong-unit-aa/session-rows"))
session_est = stats.difference(flags[~first[rows]], flags[first[rows]])
sums_p, _ = metrics.session_test(orders, sessions, ~first, first)
assert abs(session_est.p - sums_p) < 1e-9 and flags.sum() == orders.sum()

false_user = false_session = 0
variance_ratios = []
for treated in itertools.chain([first], splits):
    control = ~treated
    by_user = metrics.ratio({"control": orders[control], "treatment": orders[treated]},
                            {"control": sessions[control], "treatment": sessions[treated]}, ARMS)
    session_p, session_se = metrics.session_test(orders, sessions, control, treated)
    false_user += by_user.p < 0.05
    false_session += session_p < 0.05
    variance_ratios.append(by_user.se ** 2 / session_se ** 2)

for label, count in (("analysed per user", false_user), ("analysed per session", false_session)):
    low, high = proportion_confint(count, SPLITS, alpha=0.05, method="wilson")
    print(f"{label}: {1000 * count / SPLITS:.0f} false wins per 1,000 splits, "
          f"95% Wilson interval [{1000 * low:.0f}, {1000 * high:.0f}] per 1,000, n = {SPLITS:,} splits")
    if label == "analysed per user":
        user_low, user_high = low, high

ratios = np.asarray(variance_ratios)
mean, spread = ratios.mean(), 1.96 * ratios.std(ddof=1) / np.sqrt(SPLITS)
print(f"variance ratio, per-user (delta method) over per-session: {mean:.4f}, mean over n = {SPLITS:,} splits, "
      f"95% interval [{mean - spread:.4f}, {mean + spread:.4f}]")
assert user_low <= 0.05 <= user_high  # a 5% test's false-win rate sits in the per-user interval
