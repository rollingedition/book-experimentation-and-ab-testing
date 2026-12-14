"""Ramp new-checkout to 1%, 5% and 50% of users and check each step's exposed split against its share. The steps are
nested, since each threshold cuts the same hash buckets from the top, so the 50% step is the test's treatment arm. A
crash on Android 4.12 removes treated users' exposure. The split check fires only at the 50% step, where the drift is
too large to be chance; at 1% and 5% the cell count shows the crash instead, as the treated Android 4.12 users with
the lowest exposure, at every step."""
import lib  # first: fixes threads and seeds before any numerical library loads
import numpy as np

from lib import assign, plans, world

run = world.run_experiment("new-checkout")
users = run.population.users
salt = plans.load_plan("new-checkout")["hash_salt"]
buckets = np.array([assign.bucket(uid, salt) for uid in users.ids])     # each user's bucket, 0 to 9,999
platform = np.asarray(users.platform)
version = np.asarray(users.version)
crash = (platform == world.PLATFORMS.index("Android")) & (version == "4.12")

in_test = run.days >= 0
# Each arm's own potential outcomes: the treatment table holds the crash, the control table does not.
exposed_treatment = run.tables["treatment"].sessions[:, in_test].sum(axis=1) > 0
exposed_control = run.tables["control"].sessions[:, in_test].sum(axis=1) > 0
cells = sorted({(int(p), str(v)) for p, v in zip(platform, version)})  # platform and app version, as find-the-crash counts

for share in (0.01, 0.05, 0.50):
    # The nested threshold: users at or above the cut are treated, so the 50% step is the test's treatment buckets.
    treated = buckets >= 10_000 - round(share * 10_000)
    treated_exposed = int((treated & exposed_treatment).sum())
    control_exposed = int((~treated & exposed_control).sum())
    chi2, p = assign.srm_chi_square([treated_exposed, control_exposed], [share, 1 - share])
    label = f"{share:.0%} step"
    print(f"{label}, treated users: {int(treated.sum()):,}")
    print(f"{label}, treated users missing exposure: {int((treated & ~exposed_treatment).sum()):,}")
    print(f"{label}, crashing users among them: {int((treated & crash).sum()):,}")
    print(f"{label}, untreated users exposed: {control_exposed:,}")
    print(f"{label}, exposed split chi-square: {chi2:.2f}")
    print(f"{label}, exposed split p-value: {p:.3f}" if p >= 0.001 else f"{label}, exposed split p-value: < 0.001")
    fires = p < 0.001
    print(f"{label}, rule fires: {'yes' if fires else 'no'}")
    # Among treated users, the platform and app version cell with the lowest share exposed, and its counts.
    shares = {}
    for p_code, v in cells:
        cell = treated & (platform == p_code) & (version == v)
        if cell.any():
            shares[(p_code, v)] = (int((cell & exposed_treatment).sum()), int(cell.sum()))
    low = min(shares, key=lambda k: shares[k][0] / shares[k][1])
    name = world.PLATFORMS[low[0]] if low[1] == world.PLATFORMS[low[0]] else f"{world.PLATFORMS[low[0]]} {low[1]}"
    seen, n = shares[low]
    print(f"{label}, treated cell with the lowest exposure: {name}, {seen:,} of {n:,} exposed")
    assert (name, seen) == ("Android 4.12", 0)
    assert fires == (share >= 0.50)
