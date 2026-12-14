"""Hash the 40,000 reorder-button users into arms with three salts, then change the salt mid-test: about half the users
move to the other arm. The split is balanced for every salt, and a salt changed while a test runs reassigns users, so
the plan fixes it before the test starts. Then two layers: experiments in one layer take separate bucket ranges of
one salt, so no user is in both; two layers with their own salts split the same users independently."""
import lib  # first: fixes threads and seeds before any numerical library loads
import numpy as np

from lib import assign, plans, world

plan = plans.load_plan("reorder-button")
users = world.population("reorder-button").users.ids  # the experiment's 40,000 users, sorted by ID
original = plan["hash_salt"]                          # the salt in the plan: "reorder-button"
other_salts = ["reorder-button-2", "reorder-button-3"]  # two more salts, to see the balance hold for any salt

print(f"users: {len(users):,}")
arms_by_salt = {}
for salt in [original] + other_salts:
    arms = assign.assign_arms(users, salt, plan["arms"], plan["shares"])
    arms_by_salt[salt] = arms
    for arm in plan["arms"]:
        count = int((arms == arm).sum())
        print(f"salt {salt}, {arm} users: {count:,} ({count / len(users):.1%})")

# Each arm takes a run of the 10,000 buckets: control takes buckets 0 to 4,999 at a 50/50 split. A change of salt
# moves every user to a new bucket, so about half of them land in the other arm.
moved = (arms_by_salt[original] != arms_by_salt[other_salts[0]])
share_moved = moved.mean()
print(f"users whose arm changes when the salt changes: {share_moved:.1%} ({int(moved.sum()):,} of {len(users):,})")
# Two independent salts put users into the same arm half the time by chance, so the changed share sits near one half.
assert 0.45 < share_moved < 0.55

# One layer, two experiments: each takes its own range of the layer's buckets, so no user is in both.
layer = "checkout"
ranges = assign.layer_ranges([0.25, 0.25])
buckets = np.array([assign.bucket(uid, assign.layer_salt(layer, "payment-form-test")) for uid in users])
in_range = [(buckets >= start) & (buckets < stop) for start, stop in ranges]
for name, inside in zip(["payment-form test", "delivery-slot test"], in_range):
    print(f"checkout layer, {name} users: {int(inside.sum()):,}")
print(f"checkout layer, users in both: {int((in_range[0] & in_range[1]).sum())}")
assert not (in_range[0] & in_range[1]).any()

# Two layers, each split 50/50 on its own salt: a checkout-layer treatment user is in ranking's treatment at chance.
checkout = assign.assign_arms(users, assign.layer_salt("checkout", "payment-form-test"),
                              ["control", "treatment"], [0.5, 0.5])
ranking = assign.assign_arms(users, assign.layer_salt("ranking", "list-order-test"),
                             ["control", "treatment"], [0.5, 0.5])
both = (checkout == "treatment") & (ranking == "treatment")
overlap = both.sum() / (checkout == "treatment").sum()
print(f"checkout treatment users also in ranking treatment: {overlap:.1%} "
      f"({int(both.sum()):,} of {int((checkout == 'treatment').sum()):,})")
assert 0.45 < overlap < 0.55
