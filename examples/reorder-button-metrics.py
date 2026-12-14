"""The three kinds of metric on chapter 1's reorder-button test, per arm over its 14 test days, and their difference.

Sessions per user is a mean, basket cents per order is a ratio, and users ordering is a rate. Each is printed with its
kind and n, then the difference between the arms with its 95% interval, and the simulator's true difference.
"""
import lib  # first: fixes threads and seeds before any numerical library loads

from lib import metrics, stats, world


def show(value, cents):
    """A signed number for a printed line: whole cents for money (unsigned when it rounds to zero), three decimals
    otherwise."""
    if not cents:
        return f"{value:+.3f}"
    whole = round(value)
    return f"{whole:+,d} cents" if whole else "0 cents"


run = world.run_experiment("reorder-button")
test = metrics.window(run.observed, run.days >= 0)  # the 14 test days; the 28 history days are dropped
arms = ("control", "treatment")

for name, kind in (("sessions_per_user", "mean"), ("basket_cents_per_order", "ratio"), ("users_ordering", "rate")):
    spec = metrics.METRICS[name]
    cents = spec.unit == "cents per order"
    assert spec.kind == kind
    num, den = metrics.metric_sums(test, spec, arms)  # per-user sums; a rate counts users with any order
    for arm in arms:
        value = num[arm].sum() / den[arm].sum()  # the ratio of sums, the same for all three kinds
        if cents:
            print(f"{arm} {name} ({kind}): {round(value):,} cents")  # money is printed as whole cents
        else:
            print(f"{arm} {name} ({kind}): {value:.3f}")
        print(f"{arm} n: {len(num[arm]):,} users")
    # The difference, treatment minus control: the ratio by the delta method, the others by the difference of
    # per-user values (a mean's denominator is one per user, and a rate's values are 0 or 1).
    if kind == "ratio":
        est = metrics.ratio(num, den, arms)
    else:
        est = stats.difference(num[arms[0]] / den[arms[0]], num[arms[1]] / den[arms[1]])
    print(f"difference {name} ({kind}): {show(est.diff, cents)}, 95% interval [{show(est.low, cents)}, "
          f"{show(est.high, cents)}], n = {est.n_a:,} and {est.n_b:,} users")
    # The simulator's planted difference in expectation, for these users; every metric here has one.
    print(f"true effect (simulator), {name}: {show(world.expected_difference('reorder-button', name), cents)}")
