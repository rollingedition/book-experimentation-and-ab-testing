"""Assigning units to arms by hashing their IDs.

A unit's arm depends only on its ID and the experiment's salt, so the same user gets the same arm on every
run, on every machine, and whatever else is simulated beside it. Python's built-in string hashing is not used: it
changes from one process to the next.
"""
import hashlib

import numpy as np
from scipy import stats as sps


def bucket(unit_id, salt, buckets=10_000):
    """Return the bucket (0 to buckets - 1) of a unit under a salt.

    The bucket is the first eight bytes of SHA-256 over "salt:unit_id", read as a big-endian integer and taken
    modulo `buckets`. The salt keeps two experiments on the same users from splitting them in the same way.
    """
    digest = hashlib.sha256(f"{salt}:{unit_id}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % buckets


def assign_arms(unit_ids, salt, arms, shares):
    """Return the arm name for each unit ID, by hashing it into buckets.

    `shares` gives each arm's fraction and must sum to 1. Each arm takes a contiguous run of buckets, with the
    cut points rounded so the last arm ends exactly at the last bucket.
    """
    if len(arms) != len(shares):
        raise ValueError("arms and shares must have the same length")
    if abs(sum(shares) - 1.0) > 1e-12:
        raise ValueError("shares must sum to 1")
    buckets = 10_000
    cuts = np.round(np.cumsum(shares) * buckets)
    cuts[-1] = buckets
    values = np.fromiter((bucket(u, salt, buckets) for u in unit_ids), dtype=np.int64)
    # side="right": a bucket equal to a cut point belongs to the next arm, so each arm's range is half-open.
    index = np.searchsorted(cuts, values, side="right")
    return np.asarray(arms)[index]


def layer_salt(layer, experiment):
    """Return the salt that every experiment in a layer hashes its units with.

    Experiments in one layer stay apart only because each takes its own range of the layer's buckets (see
    `layer_ranges`). An experiment in another layer has another salt, so its arms are independent of this layer's.
    `experiment` is accepted for the caller's clarity and is deliberately ignored: the salt depends on the layer
    alone, because naming the experiment in the salt would let each experiment in a layer overlap the others.
    """
    if not layer or not experiment:
        raise ValueError("a layer and an experiment name are both needed")
    return f"layer:{layer}"


def layer_ranges(shares, buckets=10_000):
    """Return one half-open (start, stop) bucket range per experiment in a layer, contiguous from 0 and sized by share.

    The cut points are rounded as `assign_arms` rounds its cuts. The shares may sum to less than 1, since a layer
    need not use all its buckets, but not to more.
    """
    if sum(shares) > 1 + 1e-12:
        raise ValueError("a layer's shares must sum to at most 1")
    cuts = np.round(np.cumsum(shares) * buckets).astype(int)
    starts = [0] + cuts[:-1].tolist()
    return [(int(start), int(stop)) for start, stop in zip(starts, cuts.tolist())]


def srm_chi_square(counts, shares):
    """Return (chi-square, p) for observed arm counts against the planned shares (the SRM test).

    The expected count of each arm is the total times its share. The p-value is from the chi-square distribution
    with one degree of freedom fewer than there are arms.
    """
    counts = np.asarray(counts, dtype=float)
    shares = np.asarray(shares, dtype=float)
    if len(counts) != len(shares):
        raise ValueError("counts and shares must have the same length")
    expected = counts.sum() * shares
    chi2 = float(((counts - expected) ** 2 / expected).sum())
    return chi2, float(sps.chi2.sf(chi2, len(counts) - 1))
