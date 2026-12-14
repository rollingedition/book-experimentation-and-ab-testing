"""The four unnamed ASOS metrics: each comparison's per-user variance at its final time point, and the users per arm a
1% lift needs at 80% power from that variance.

Every series (experiment, variant, metric) is read at its own last time point, because counts are not cumulative in
every series. Series whose final row has no control variance are skipped and counted; the datasheet's own count of
missing variances is not used here.
"""
import lib  # first: fixes threads and seeds before any numerical library loads
import numpy as np

from lib import power, stats

SERIES = ["experiment_id", "variant_id", "metric_id"]


def treatments(frame):
    """The number of distinct experiment-variant pairs in a frame: each pair is one treatment."""
    return frame[["experiment_id", "variant_id"]].drop_duplicates().shape[0]


raw = power.load_asos()
final = power.asos_final(raw)

print(f"series (experiment, variant, metric): {len(final):,}")
print(f"treatments (experiment and variant): {treatments(final)}")

# Missing variances at any time point, against the final time point alone.
missing_any = raw[raw.variance_c.isna() | raw.variance_t.isna()]
print(f"series with a missing variance at some time point: {len(missing_any[SERIES].drop_duplicates())} "
      f"({treatments(missing_any)} treatments)")
skipped = final[~final.has_control_variance]
print(f"series skipped, no control variance at the final time point: {len(skipped)} ({treatments(skipped)} treatments)")
assert set(map(tuple, skipped[SERIES].to_numpy())) <= set(map(tuple, missing_any[SERIES].to_numpy()))

# Treatment counts fall at one time point in some series, so the final time point is not a sum of the rows above it.
ordered = raw.sort_values(SERIES + ["time_since_start"], kind="stable")
falls = ordered.groupby(SERIES)["count_t"].diff() < 0
print(f"series where the treatment count falls at a time point: {len(ordered.loc[falls, SERIES].drop_duplicates())}")

kept = final[final.has_control_variance].copy()
print(f"series used: {len(kept):,}")

# A 1% lift is 1% of the control mean, and the SD is the square root of the control's per-user variance.
kept["users_per_arm"] = [stats.sample_size_means(0.01 * mean, np.sqrt(var))
                         for mean, var in zip(kept.mean_c, kept.variance_c)]
for metric, rows in kept.groupby("metric_id"):
    print(f"metric {metric}, median per-user variance over {len(rows)} series: {rows.variance_c.median():,.3f}")
    print(f"metric {metric}, median users per arm for a 1% lift at 80% power: {int(np.median(rows.users_per_arm)):,}")
