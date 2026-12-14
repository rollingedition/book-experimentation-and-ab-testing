"""In session-split the arm is chosen per session, so most users see both arms: this counts the users whose sessions fall
in each. Each session's arm comes from the hash of its own ID, so one user's sessions scatter across both arms, which is
why a session-level split cannot be read as a user-level test."""
import lib  # first: fixes threads and seeds before any numerical library loads
import numpy as np

from lib import assign, world

run = world.run_experiment("session-split")
users = run.population.users
in_test = run.days >= 0                                              # the 14 test days
sessions = run.observed.sessions[:, in_test].sum(axis=1).astype(np.int64)  # sessions per user in the test

# One ID per session, "u-000042/s3" for a user's third session. The owner of each session is its user's row.
owner = np.repeat(np.arange(len(users)), sessions)
# Each session's number within its user's sessions, from 1.
number = np.arange(owner.size) - np.repeat(np.cumsum(sessions) - sessions, sessions) + 1
session_ids = [f"{uid}/s{k}" for uid, k in zip(users.ids[owner], number)]
arms = assign.assign_arms(session_ids, "session-split", ["control", "treatment"], [0.5, 0.5])

# A user sees an arm when at least one of their sessions falls in it.
sees_control = np.bincount(owner[arms == "control"], minlength=len(users)) > 0
sees_treatment = np.bincount(owner[arms == "treatment"], minlength=len(users)) > 0
both = sees_control & sees_treatment

print(f"users: {len(users):,}")
print(f"sessions in the test: {owner.size:,}")
print(f"users who see both arms: {both.mean():.1%} ({int(both.sum()):,} of {len(users):,})")
multi = sessions >= 2
print(f"users with two or more sessions: {int(multi.sum()):,}")
print(f"share of those who see both arms: {both[multi].mean():.1%}")
