"""Split the reorder-button users into arms by hashing their IDs, and check that a second run gives the same arms.

The salt, the arm names and the shares come from the experiment's plan. The first user's arm is checked against
its bucket, so the printed split can be read back to the rule that made it.
"""
import lib  # first: fixes threads and seeds before any numerical library loads
from lib import assign, plans, world

plan = plans.load_plan("reorder-button")
users = world.population("reorder-button").users.ids  # the experiment's 40,000 users, sorted by ID
arms = assign.assign_arms(users, plan["hash_salt"], plan["arms"], plan["shares"])
again = assign.assign_arms(users, plan["hash_salt"], plan["arms"], plan["shares"])  # a second run, same inputs

print(f"users: {len(users):,}")
for arm in plan["arms"]:
    count = int((arms == arm).sum())
    print(f"{arm} users: {count:,} ({count / len(users):.1%})")

# The first arm takes the lower buckets: with shares 0.5 and 0.5 of 10,000 buckets, buckets 0 to 4,999 are control.
first = users[0]
bucket = assign.bucket(first, plan["hash_salt"])
print(f"first user's bucket: {bucket:,} of 10,000")
assert arms[0] == ("control" if bucket < 5_000 else "treatment")

changed = int((arms != again).sum())
print(f"users whose arm changed on a second run: {changed}")
assert changed == 0
