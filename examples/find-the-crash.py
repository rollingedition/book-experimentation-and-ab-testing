"""Count new-checkout's assigned and exposed users by platform, app version and arm, to find where the missing exposures
come from. A crash before exposure is logged leaves no session in the test, so the affected users drop out of the
exposed count with no error; the cell with the deficit is the treatment arm's crashing cell."""
import lib  # first: fixes threads and seeds before any numerical library loads
import numpy as np

from lib import world

run = world.run_experiment("new-checkout")
users = run.population.users
in_test = run.days >= 0                                  # the 14 test days
exposed = run.observed.sessions[:, in_test].sum(axis=1) > 0  # first session in the test logs the exposure
arms = np.asarray(run.observed.arm)

rows = []
for p, platform in enumerate(world.PLATFORMS):  # platform codes are indexes into PLATFORMS
    for version in sorted(set(users.version[users.platform == p].tolist())):
        for arm in ("control", "treatment"):
            cell = (users.platform == p) & (users.version == version) & (arms == arm)
            rows.append((platform, version, arm, int(cell.sum()), int((cell & exposed).sum())))

for platform, version, arm, assigned, seen in rows:
    # The web platform has one version, named like the platform: print it once.
    cell_name = platform if version == platform else f"{platform} {version}"
    print(f"{cell_name}, {arm}: assigned {assigned:,}, exposed {seen:,}, missing {assigned - seen:,}")

# The deficit: the treatment arm of Android 4.12 is the only cell that loses users to a crash; the others lose only
# the users with no sessions in the test at all, a few in each arm.
missing = {(platform, version, arm): assigned - seen for platform, version, arm, assigned, seen in rows}
worst = max(missing, key=missing.get)
assert worst == ("Android", "4.12", "treatment")
crash_assigned = next(a for p, v, arm, a, _ in rows if (p, v, arm) == worst)
crash_seen = next(s for p, v, arm, _, s in rows if (p, v, arm) == worst)
print(f"cell with the deficit: Android 4.12, treatment, exposed {crash_seen / crash_assigned:.1%} of assigned")
