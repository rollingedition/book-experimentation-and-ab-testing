"""A new top-1 model is compared offline on held-out logged stock-outs, then online with the same run as
`triggered-vs-all`, beside its offline gain. The offline cases are drawn at the planned accuracies, so the offline numbers check that draw and measure no model.
"""
import lib  # first: fixes threads and seeds before any numerical library loads

import numpy as np

from lib import designs, plans, readout as r, world

RATES = {"incumbent": 0.41, "new model": 0.52}  # the accuracies that the simulated held-out cases are drawn at, not measured ones
CASES = 5_000

hits = r.offline_accuracy(world.stream("example/offline-vs-online"), RATES, CASES)
for name, flags in hits.items():
    print(r.share_text(f"{name}, top-1 correct on held-out stock-outs", flags))
gain = designs.relative(hits["incumbent"].astype(float), hits["new model"].astype(float))
print(r.rel_text("offline gain, relative", gain))

# The online side: the same run as triggered-vs-all, with its split check before any estimate.
run = world.run_experiment("substitution-model")
trigger = world.stockout_trigger(run.population.users, np.arange(0, 14))
r.gate(run.labels, r.ARMS, plans.load_plan("substitution-model")["shares"])
reads = r.triggered_and_all(run, trigger)
print(r.rel_text("online, triggered users, relative", reads["triggered"][1]))
print(r.rel_text("online, all assigned users, diluted, relative", reads["all"][1]))
t_diff, t_rel, t_control = r.triggered_truth(run, trigger)
r.print_truth("triggered users", t_diff, t_rel, base=f"of the triggered control mean ({t_control:.3f})")
a_diff, a_rel = r.truth("substitution-model", "orders_per_user")
r.print_truth("all assigned users", a_diff, a_rel)
