"""A chi-square test of each arm's count against the planned split: first by hand on reorder-button's assigned split
(chapter 1's 19,912 against 20,088), then on the exposed users of two experiments. The book's line for a mismatch is
p < 0.001, a sign of a broken split rather than a finding about the product."""
import lib  # first: fixes threads and seeds before any numerical library loads
from scipy import stats as sps

from lib import assign, plans, world

LINE = 0.001  # the book's SRM line


def p_text(p):
    """The p-value as the book prints it: three decimals, or "< 0.001" below that."""
    return f"{p:.3f}" if p >= LINE else "< 0.001"


# reorder-button: the split chapter 1 showed, 19,912 against 20,088. The planned split is 50/50.
plan = plans.load_plan("reorder-button")
users = world.population("reorder-button").users.ids
arms = assign.assign_arms(users, plan["hash_salt"], plan["arms"], plan["shares"])
counts = [int((arms == arm).sum()) for arm in plan["arms"]]
shares = plan["shares"]

# By hand: each arm's expected count is the total times its share, and the statistic adds up the squared gaps.
total = sum(counts)
expected = [total * s for s in shares]
gaps = [(o - e) ** 2 / e for o, e in zip(counts, expected)]
chi2 = sum(gaps)
print(f"reorder-button assigned: control {counts[0]:,}, treatment {counts[1]:,}")
print(f"reorder-button expected per arm: {expected[0]:,.1f}")
print(f"reorder-button chi-square: {chi2:.2f}")
print(f"reorder-button p-value: {p_text(sps.chi2.sf(chi2, len(counts) - 1))}")

# scipy's chisquare gives the same statistic when the expected counts are passed, so the equal split is explicit.
scipy_stat, scipy_p = sps.chisquare(counts, f_exp=expected)
assert abs(scipy_stat - chi2) < 1e-9
lib_chi2, lib_p = assign.srm_chi_square(counts, shares)
assert abs(lib_chi2 - chi2) < 1e-9
assert LINE < lib_p  # not a mismatch: the 19,912 against 20,088 gap is chance at this size

# The exposed split: users with at least one logged session in the test. An A/A test is sound by construction, so
# its exposed split should pass; new-checkout's exposed split is where a crash that removes exposure would show.
for name in ("aa-split", "new-checkout"):
    run = world.run_experiment(name)
    in_test = run.days >= 0                      # the 14 test days, not the 28-day history
    sessions = run.observed.sessions[:, in_test].sum(axis=1)
    exposed = sessions > 0                       # exposure is logged at a user's first session in the test
    labels = run.observed.arm
    control = int(((labels == "control") & exposed).sum())
    treatment = int(((labels == "treatment") & exposed).sum())
    chi2_e, p_e = assign.srm_chi_square([control, treatment], [0.5, 0.5])
    print(f"{name} exposed: control {control:,}, treatment {treatment:,}")
    print(f"{name} exposed chi-square: {chi2_e:.2f}")
    print(f"{name} exposed p-value: {p_text(p_e)}")
    if name == "aa-split":
        assert LINE < p_e
