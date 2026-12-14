"""Chapter 1's reorder-button test read against its two guardrails, by non-inferiority at the plan's margins.

Each guardrail passes when the upper end of its 95% interval for treatment minus control sits below the margin fixed in
the plan: a one-sided test at 2.5%. The primary's condition is chapter 1's readout (its interval excludes zero). The
decision is the plan's rule as written, applied to this run; the example also asserts that a clear primary with a
failed guardrail gives stop.
"""
import lib  # first: fixes threads and seeds before any numerical library loads

from lib import corrections as c, metrics, plans, stats, world

plan = plans.load_plan("reorder-button")
arms = ("control", "treatment")
run = world.run_experiment("reorder-button")
window = metrics.window(run.observed, run.days >= 0)  # the 14 test days; the history days are dropped
c.split_check(run.observed.arm, arms, plan["shares"])  # the split gate comes before any estimate

# The primary, as chapter 1 read it: the difference in orders per user and whether its interval excludes zero.
orders = metrics.orders_per_user(window, arms)
primary = stats.difference(orders["control"], orders["treatment"])
primary_clear = primary.low > 0
print(f"primary, orders per user: {primary.diff:+.3f} [{primary.low:+.3f}, {primary.high:+.3f}], "
      f"n {primary.n_a:,} and {primary.n_b:,}")
print(f"primary interval above zero: {'yes' if primary_clear else 'no'}")
print(f"true effect (simulator), orders_per_user: {world.expected_difference('reorder-button', 'orders_per_user'):+.3f}"
      " orders per user")

# Each guardrail: its estimate and interval from the delta method, its truth, its margin, and its upper end against it.
guardrails_pass = []
for name in plan["guardrail_metrics"]:
    unit = metrics.METRICS[name].unit
    num, den = metrics.metric_sums(window, metrics.METRICS[name], arms)
    est = metrics.ratio(num, den, arms)
    margin = plan["guardrail_margins"][name]
    passes = est.high < margin
    guardrails_pass.append(passes)
    print(f"{name}: {est.diff:+.4f} [{est.low:+.4f}, {est.high:+.4f}], n {est.n_a:,} and {est.n_b:,}")
    truth = world.expected_difference("reorder-button", name)
    print(f"{name}, true effect (simulator): {truth:+.4f} {unit}")
    print(f"{name}, margin (plan): {margin:.4f} {unit}")
    print(f"{name}, upper end of 95% interval (one-sided 2.5% test): {est.high:+.4f} {unit}")
    print(f"{name}, passes non-inferiority: {'yes' if passes else 'no'}")

# The plan's rule as written, in corrections.decision_rule; a clear primary with a failed guardrail falls to stop.
decision = c.decision_rule(primary.diff, primary_clear, guardrails_pass)
print(f"decision by the plan's rule: {decision}")
failed = c.decision_rule(primary.diff, True, [False])
assert failed == "stop"
print(f"decision if the primary is clear and a guardrail fails: {failed}")
