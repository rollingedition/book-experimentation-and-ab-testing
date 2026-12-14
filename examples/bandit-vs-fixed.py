"""Batched Thompson sampling against a fixed 50/50 split: 20 daily batches of 2,000 users, 1,000 repetitions of each
schedule, with the true rates and with no effect.

The rates are an ordering rate on each arm, with treatment ten per cent higher; the no-effect scenario gives both arms
the control rate. The schedules are simulated from the binomial counts of each day's batch, not from one user at a time.
The bandit's interval is the naive (Wald) one, read after its adaptive allocation. The Open Bandit Dataset is cited in
the text and is not shipped here.
"""
import lib  # first: fixes threads and seeds before any numerical library loads

from lib import bandits, corrections as c, world

RATES = (0.200, 0.220)  # control, treatment: the true ordering rate on each arm
RATES_NULL = (0.200, 0.200)  # no effect: both arms at the control rate
REPS = 1_000
TRUE_DIFF = RATES[1] - RATES[0]
THOMPSON = "batched Thompson sampling"
print(f"true effect (simulator), treatment minus control, rate: {TRUE_DIFF:+.3f}")
print(f"true rates: control {RATES[0]:.3f}, treatment {RATES[1]:.3f}")

designs = {
    THOMPSON: bandits.thompson_batches(RATES, world.stream("example/bandit-vs-fixed/thompson"), REPS),
    "fixed split": bandits.fixed_split(RATES, world.stream("example/bandit-vs-fixed/fixed"), REPS),
}
null = {  # the same two designs with no effect, on their own streams
    THOMPSON: bandits.thompson_batches(RATES_NULL, world.stream("example/bandit-vs-fixed/thompson-null"), REPS),
    "fixed split": bandits.fixed_split(RATES_NULL, world.stream("example/bandit-vs-fixed/fixed-null"), REPS),
}
assert all(d["users"].min() == d["users"].max() == 40_000 for d in designs.values())  # the same users under each
for design, result in designs.items():
    for key, label, fmt, unit in (("lost", "orders lost against the better arm", "{:.1f}", " orders"),
                                  ("bias", "bias of the final estimate", "{:.4f}", " (rate)"),
                                  ("width", "width of its naive (Wald) 95% interval", "{:.4f}", " (rate)"),
                                  ("share_b", "share of users on treatment", "{:.1%}", "")):
        mean, low, high = c.mean_interval(result[key])
        print(f"{design}, {label}: {fmt.format(mean)}{unit} (95% interval {fmt.format(low)} to {fmt.format(high)}, "
              f"{REPS:,} repetitions)")
bias_share = c.mean_interval(designs[THOMPSON]["bias"] / TRUE_DIFF)  # the bias as a share of the true difference
print(f"{THOMPSON}, bias as share of the true difference: {bias_share[0]:.1%} (95% interval {bias_share[1]:.1%} to "
      f"{bias_share[2]:.1%}, {REPS:,} repetitions)")
print(c.share_line(f"{THOMPSON}, no effect, naive interval excludes zero in {REPS:,} repetitions",
                   null[THOMPSON]["excludes"]))
print(c.share_line(f"fixed split, no effect, interval excludes zero in {REPS:,} repetitions",
                   null["fixed split"]["excludes"]))
