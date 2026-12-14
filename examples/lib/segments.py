"""Segments of users, and each segment's effect over many splits of one run (chapter 8).

Each segment is a set of users (a row of `membership`). An effect is the treated arm's mean minus the control arm's
mean within the segment, with a normal interval; the splits are arrays of True (treated) and False per user, so one
run's outcomes can be read under many splits without simulating again.
"""
import numpy as np
from scipy import stats as sps

from lib import corrections, world

CHUNK = 100  # splits per matrix product, to bound memory


def standard_segments(users):
    """Fifteen segments of the users: the three cities, the three platforms, new and returning users, office and
    other users, and five activity quintiles. Returns (names, membership), membership an (n users, 15) bool array."""
    columns, names = [], []
    for i, city in enumerate(world.CITIES):
        columns.append(users.city == i)
        names.append(f"city {city}")
    for i, platform in enumerate(world.PLATFORMS):
        columns.append(users.platform == i)
        names.append(f"platform {platform}")
    for label, flag in (("new users", users.is_new), ("returning users", ~users.is_new),
                        ("office users", users.is_office), ("other users", ~users.is_office)):
        columns.append(flag)
        names.append(label)
    quintile = np.digitize(users.activity, np.quantile(users.activity, [0.2, 0.4, 0.6, 0.8]))
    for k in range(5):
        columns.append(quintile == k)
        names.append(f"activity quintile {k + 1}")
    return tuple(names), np.column_stack(columns)


def segment_effects(y, treated, membership):
    """Treated minus control within each segment, for each split: returns (diff, se, p), each (splits, segments).

    `y` is one value per user, `treated` a (splits, users) bool array and `membership` a (users, segments) bool array.
    The p-values are two-sided and normal (delta-free: the difference of two means).
    """
    y = np.asarray(y, dtype=float)
    t = np.asarray(treated, dtype=float)
    m = np.asarray(membership, dtype=float)
    n_seg = m.sum(axis=0)
    total = y @ m
    total_sq = (y * y) @ m
    n1 = t @ m
    s1 = (t * y) @ m
    ss1 = (t * y * y) @ m
    n0 = n_seg - n1
    s0 = total - s1
    ss0 = total_sq - ss1
    mean1, mean0 = s1 / n1, s0 / n0
    var1 = (ss1 - n1 * mean1 ** 2) / (n1 - 1)
    var0 = (ss0 - n0 * mean0 ** 2) / (n0 - 1)
    diff = mean1 - mean0
    se = np.sqrt(var1 / n1 + var0 / n0)
    return diff, se, 2 * sps.norm.sf(np.abs(diff / se))


def search_findings(y, splits, membership, pre, alpha=0.05):
    """Whether each split shows at least one significant segment, in three readings, as {name: bool array per split}.

    "pre" is the index of the one segment named before the data (its own test at alpha). "raw" is any of the
    segments at alpha without correction; "holm" is any after Holm's correction across the segments of that split.
    """
    splits = np.asarray(splits, dtype=bool)
    out = {"pre": [], "raw": [], "holm": []}
    for start in range(0, len(splits), CHUNK):
        _, _, p = segment_effects(y, splits[start:start + CHUNK], membership)
        out["pre"].append(p[:, pre] <= alpha)
        out["raw"].append((p <= alpha).any(axis=1))
        out["holm"].append(corrections.reject(p, "holm", alpha).any(axis=1))
    return {key: np.concatenate(values) for key, values in out.items()}
