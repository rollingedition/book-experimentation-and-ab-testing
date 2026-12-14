"""Runs in a child process: prints a digest of simulator and assignment output, for the determinism tests."""
import sys

import lib  # noqa: F401  (first, as every example does)
import hashlib

import numpy as np

from lib import assign, world

chunks = []
table = world.simulate(world.make_users(2_000), range(-3, 14))["baseline"]
for field in ("placed", "orders", "sessions", "cents", "minutes"):
    chunks.append(np.ascontiguousarray(getattr(table, field)).tobytes())
run = world.run_experiment("reorder-button")
chunks.append(np.ascontiguousarray(run.observed.orders).tobytes())
chunks.append(",".join(sorted(assign.assign_arms(run.population.users.ids[:5000], "reorder-button",
                                                  ("control", "treatment"), (0.5, 0.5)))).encode())
digest = hashlib.sha256(b"".join(chunks)).hexdigest()
sys.stdout.write(digest + "\n")
