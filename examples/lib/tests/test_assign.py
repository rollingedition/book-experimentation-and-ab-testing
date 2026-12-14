"""Hash assignment: stable, near 50/50, and the same whatever the process's hash seed."""
import os
import subprocess
import sys

import lib  # noqa: F401
import numpy as np

from lib import assign

HERE = os.path.dirname(os.path.abspath(__file__))


def test_split_is_near_even_for_40000_ids():
    """Each arm within 1% of 20,000 for 40,000 IDs under the reorder-button salt (plan 7.5)."""
    ids = [f"u-{i:06d}" for i in range(40_000)]
    arms = assign.assign_arms(ids, "reorder-button", ("control", "treatment"), (0.5, 0.5))
    counts = {a: int(np.sum(arms == a)) for a in ("control", "treatment")}
    assert all(abs(c - 20_000) < 200 for c in counts.values()), counts


def test_three_arm_split_follows_shares():
    ids = [f"u-{i:06d}" for i in range(30_000)]
    arms = assign.assign_arms(ids, "three-variants", ("control", "banner_a", "banner_b"), (1 / 3, 1 / 3, 1 / 3))
    for a in ("control", "banner_a", "banner_b"):
        assert abs(np.mean(arms == a) - 1 / 3) < 0.01


def test_assignment_is_stable_under_hash_seeds():
    """The arms for 5,000 IDs are identical under PYTHONHASHSEED 0 and 1."""
    code = ("import lib, hashlib; from lib import assign;"
            "ids=[f'u-{i:06d}' for i in range(5000)];"
            "a=assign.assign_arms(ids,'reorder-button',('control','treatment'),(0.5,0.5));"
            "print(hashlib.sha256(''.join(a).encode()).hexdigest())")
    digests = set()
    for seed in ("0", "1"):
        env = dict(os.environ, PYTHONHASHSEED=seed, PYTHONPATH=os.path.dirname(os.path.dirname(HERE)))
        out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
        digests.add(out.stdout.strip())
    assert len(digests) == 1


def test_bucket_is_in_range_and_salt_dependent():
    values = [assign.bucket(f"u-{i:06d}", "a") for i in range(1000)]
    assert min(values) >= 0 and max(values) < 10_000
    assert values != [assign.bucket(f"u-{i:06d}", "b") for i in range(1000)]
