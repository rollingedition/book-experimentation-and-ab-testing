"""Simulate two weeks of the reorder-button test and count users, sessions and orders in each arm.

Both arms draw from the same random numbers for every user and day, so each user's two potential outcomes differ only
by the planted change. Only the 14 test days (0 to 13) are counted; the 28 days before them are history that the
analysis will use later.
"""
import lib  # first: fixes threads and seeds before any numerical library loads
from lib import world

run = world.run_experiment("reorder-button")
observed = run.observed
test = run.days >= 0  # the test days; the negative days are history

print(f"test days: {int(test.sum())}")
for arm in sorted(set(observed.arm.tolist())):
    rows = observed.arm == arm
    print(f"{arm} users: {int(rows.sum()):,}")
    print(f"{arm} sessions: {int(observed.sessions[rows][:, test].sum()):,}")
    # Sessions per user, so the arms can be compared when their sizes differ.
    print(f"{arm} sessions per user: {int(observed.sessions[rows][:, test].sum()) / int(rows.sum()):.3f}")
    print(f"{arm} orders: {int(observed.orders[rows][:, test].sum()):,}")
