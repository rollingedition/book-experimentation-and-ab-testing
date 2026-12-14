"""A test of three arms: banner_a and banner_b each against control, with Holm-adjusted p-values and Bonferroni intervals.

The three arms are equal shares of the users, the book's assumption for a test of this kind; the plan's shares say
so, and the split check below tests them. Each variant's Holm-adjusted p-value is the decision. Each interval is a
Bonferroni interval at 97.5%, the level of one comparison in a family of two, and it is printed beside the decision.
"""
import lib  # first: fixes threads and seeds before any numerical library loads

from lib import corrections as c, metrics, plans, stats, world

plan = plans.load_plan("three-variants")
arms = tuple(plan["arms"])
run = world.run_experiment("three-variants")
window = metrics.window(run.observed, run.days >= 0)  # the 14 test days
c.split_check(run.observed.arm, arms, plan["shares"])  # the split gate, over three arms

per_user = metrics.orders_per_user(window, arms)
variants = ("banner_a", "banner_b")
estimates = [stats.difference(per_user["control"], per_user[v]) for v in variants]  # variant minus control
adjusted_p = c.holm([e.p for e in estimates])  # Holm's adjusted p-values, one per comparison
low, high = c.bonferroni_interval([e.diff for e in estimates], [e.se for e in estimates], m=len(variants))
for i, (variant, est) in enumerate(zip(variants, estimates)):
    truth = world.expected_difference("three-variants", "orders_per_user", arm=variant)
    print(f"{variant} minus control, orders per user: {est.diff:+.3f} [{low[i]:+.3f}, {high[i]:+.3f}] "
          f"(97.5% Bonferroni interval), n {est.n_a:,} and {est.n_b:,}")
    p = adjusted_p[i]
    print(f"{variant}, Holm-adjusted p: {p:.3f}" if p >= 0.001 else f"{variant}, Holm-adjusted p: < 0.001")
    print(f"true effect (simulator), {variant} minus control: {truth:+.3f} orders per user")
