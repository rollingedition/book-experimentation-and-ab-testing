"""The substitution model read on the users whom a stock-out reaches and on every assigned user, each beside its own truth; the two rescale lines show which dilution holds. The simulator decides the trigger from what each user would do without the model, for users in both arms, so the trigger is fixed before assignment and both arms share it.
"""
import lib  # first: fixes threads and seeds before any numerical library loads

import numpy as np

from lib import plans, readout as r, world

plan = plans.load_plan("substitution-model")
run = world.run_experiment("substitution-model")
trigger = world.stockout_trigger(run.population.users, np.arange(0, 14))  # at least one test-window stock-out

r.gate(run.labels, r.ARMS, plan["shares"])
r.gate(run.labels[trigger], r.ARMS, plan["shares"], subset="triggered users")
print(r.share_text("triggered users", trigger))

reads = r.triggered_and_all(run, trigger)
for key, label in (("triggered", "triggered users"), ("all", "all assigned users, diluted")):
    est, rel = reads[key]
    print(r.diff_text(f"{label}, orders per user", est))
    print(r.rel_text(f"{label}, relative", rel))

reassigned = r.triggered_reassignments(run, trigger, world.stream("example/triggered-vs-all/reassign"))
for line in r.reassign_lines(reassigned, reads["triggered"][0]):
    print(line)

# Each truth is over the same users as its estimate.
t_diff, t_rel, t_control = r.triggered_truth(run, trigger)
r.print_truth("triggered users", t_diff, t_rel, base=f"of the triggered control mean ({t_control:.3f})")
a_diff, a_rel = r.truth("substitution-model", "orders_per_user")
a_control = world.expected_means("substitution-model", "orders_per_user")[0]
r.print_truth("all assigned users", a_diff, a_rel, base=f"of the expected control mean ({a_control:.3f})")

# A per-user mean's absolute effect rescales by the share; its relative effect does not, because the base changes.
print(f"rescale of the absolute effect, triggered share times triggered truth: {trigger.mean() * t_diff:+.3f} orders per user")
print(f"naive rescale of the relative effect, triggered share times triggered relative truth (not an estimate): "
      f"{trigger.mean() * t_rel:+.1%}")
