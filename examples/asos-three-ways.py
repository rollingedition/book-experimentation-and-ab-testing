"""The ASOS Digital Experiments series read three ways: at every checkpoint, at three planned looks, and always-valid.

Each series is read at its own checkpoints (cumulative counts and means), and the rule flags it at the first checkpoint
that crosses. Series whose treatment count falls, or that lack a variance, are skipped and counted. The figure shows
one series that the peeking rule flags and the final test does not.
"""
import lib  # first: fixes threads and seeds before any numerical library loads
import numpy as np

from lib import power, sequential as sq
from lib.figures import ACCENT, INK, MUTED, new_figure, save

raw = power.load_asos()
rows, skipped = sq.replay_asos(raw)
print(f"series in the archive: {len(power.asos_final(raw))}")
print(f"series used: {len(rows)}")
print(f"experiments behind the series used: {rows.experiment_id.nunique()}")
for reason, count in skipped.items():
    print(f"series skipped, {reason}: {count}")

rules = {"peeking, every checkpoint": "peek", "three planned looks": "planned", "always-valid mixture": "msprt"}
for label, col in rules.items():
    flagged = rows[col].notna()
    print(f"flagged by {label}: {flagged.sum()} of {len(rows)} ({flagged.mean():.1%}); "
          f"median day of the first flag: {rows.loc[flagged, col].median():.1f}")
print(f"flagged by the final test alone: {int(rows.end.sum())} of {len(rows)} ({rows.end.mean():.1%})")

# The figure: the first series, by ID, that peeking flags and the final test does not.
pick = rows[rows.peek.notna() & (rows.end == 0)].iloc[0]
key = (pick.experiment_id, pick.variant_id, pick.metric_id)
time, z, logl = sq.asos_series_path(raw, key)
print(f"figure series: experiment {pick.experiment_id}, variant {pick.variant_id}, metric {pick.metric_id}")
print(f"figure series, highest mixture ratio: {np.exp(logl).max():.1f}")
fig, (top, bottom) = new_figure(rows=2)
top.plot(time, z, color=ACCENT, label="z-statistic at each checkpoint")
top.axhline(1.96, color=MUTED, linestyle="--", label="fixed 5% test")
top.axhline(-1.96, color=MUTED, linestyle="--")
top.set_ylabel("z")
top.legend(loc="upper left")
bottom.plot(time, np.exp(logl), color=INK, label="mixture likelihood ratio")
bottom.axhline(20, color=MUTED, linestyle="--", label="reject at 1/α = 20")
bottom.set_ylabel("ratio")
bottom.set_yscale("log")
bottom.set_xlabel("days since the test started")
bottom.legend(loc="upper left")
save(fig, "asos-series-and-sequence")
