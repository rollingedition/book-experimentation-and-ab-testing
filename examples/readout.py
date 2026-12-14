"""The free-delivery test, read once after day 13: the split check, the primary (adjusted and unadjusted), the three
guardrails as non-inferiority tests at the plan's margins, and the plan's decision rule. The decision uses the adjusted
primary: the plan's four covariates, read with chapter 6's regression adjustment.
"""
import lib  # first: fixes threads and seeds before any numerical library loads

from lib import corrections, metrics, plans, readout as r, stats, world

plan = plans.load_plan("free-delivery-threshold")
run = world.run_experiment("free-delivery-threshold")
r.gate(run.labels, r.ARMS, plan["shares"])  # the split check comes before any estimate
for line in r.balance_lines(r.covariates(run), run.labels == r.ARMS[1]):
    print(line)

test = run.days >= 0  # the 14 test days; the history days are dropped
y = r.window_totals(run.observed, "orders", test)  # each user's orders over the test
raw = stats.difference(r.arm_values(y, run.labels, r.ARMS[0]), r.arm_values(y, run.labels, r.ARMS[1]))
print(r.diff_text("primary, unadjusted, orders per user", raw))
primary = r.adjusted(y, run.labels, r.covariates(run))
print(r.diff_text("primary, adjusted on the plan's four covariates, orders per user", primary))
print(f"primary interval above zero: {'yes' if primary.low > 0 else 'no'}")

lines, passes = r.guardrail_lines(metrics.window(run.observed, test), plan)
print("\n".join(lines))
word = r.decide(primary, passes)
assert word == corrections.decision_rule(primary.diff, primary.low > 0, passes)  # one rule, in two places
print(f"decision by the plan's rule: {word}")

# The truth comes after the decision, labelled as the simulator's.
t_diff, t_rel = r.truth("free-delivery-threshold", "orders_per_user")
r.print_truth("primary, orders per user", t_diff, t_rel)
