"""Effects in segments of one A/A run, over 500 random splits of its users: one segment named before the data
against a search through fifteen segments, uncorrected and with Holm.

The run's two arms are the same in distribution, so every segment is null. Each split is a fair coin per user
(metrics.random_user_splits); the outcome of every user is the run's own, so no outcome is simulated again.
"""
import lib  # first: fixes threads and seeds before any numerical library loads
import numpy as np

from lib import corrections as c, metrics, segments, world

SPLITS = 500
run = world.run_experiment("aa-split")
c.split_check(run.observed.arm, ("control", "treatment"), (0.5, 0.5))  # the split gate on the run's own arms
orders = metrics.window(run.observed, run.days >= 0).orders.sum(axis=1)  # per-user orders over the 14 test days

names, membership = segments.standard_segments(run.population.users)
pre = names.index("new users")  # named before the data, so tested once at 5%
splits = np.array(list(metrics.random_user_splits(len(orders), SPLITS, world.stream("example/segment-search"))))
found = segments.search_findings(orders, splits, membership, pre)
print(f"segments searched: {len(names)}; named before the data: {names[pre]}")
print("true effect (simulator): none in any segment (A/A run)")
print(c.share_line(f"named segment significant at 5%, {SPLITS} splits", found["pre"]))
print(c.share_line(f"any of {len(names)} segments significant, uncorrected, {SPLITS} splits", found["raw"]))
print(c.share_line(f"any of {len(names)} segments significant, Holm, {SPLITS} splits", found["holm"]))
