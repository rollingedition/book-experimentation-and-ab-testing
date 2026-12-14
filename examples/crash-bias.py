"""Three estimates of new-checkout's effect on orders per user: exposed users only, all assigned users, and the users who
did not crash. The exposed-only comparison loses treatment's crashed users while control keeps the users who would have crashed,
so its arms hold different users; the simulator's truths are printed beside the samples to check them."""
import lib  # first: fixes threads and seeds before any numerical library loads
import numpy as np

from lib import plans, stats, world

EXPERIMENT = "new-checkout"
run = world.run_experiment(EXPERIMENT)
users = run.population.users
in_test = run.days >= 0                                      # the 14 test days
orders = run.observed.orders[:, in_test].sum(axis=1)         # completed orders per user in the test
sessions = run.observed.sessions[:, in_test].sum(axis=1)
exposed = sessions > 0                                       # exposure is logged at the first session in the test
arms = np.asarray(run.observed.arm)
control, treatment = arms == "control", arms == "treatment"
# Android 4.12 users crash under treatment; the mask marks them in both arms, so the non-crash comparison drops
# control's would-have-crashed users too.
crash = (users.platform == world.PLATFORMS.index("Android")) & (users.version == "4.12")
noncrash = ~crash


def relative_line(label, a, b):
    """Print the relative effect of b over a, with its 95% interval and the two group sizes."""
    est = stats.difference(a, b)
    base = a.mean()
    print(f"{label}: {est.diff / base:+.1%}, 95% interval [{est.low / base:+.1%}, {est.high / base:+.1%}], "
          f"n = {est.n_a:,} control, {est.n_b:,} treatment")


# Exposed users only: treatment loses its crashed users; control keeps the users who would have crashed.
relative_line("naive estimate, exposed users",
              orders[control & exposed].astype(float), orders[treatment & exposed].astype(float))
# All assigned users, crashes included: a crash leaves its users with no orders, so they count as zeros.
relative_line("intent-to-treat estimate, assigned users",
              orders[control].astype(float), orders[treatment].astype(float))
# The users who could open the checkout, in both arms: the effect of the change itself.
relative_line("non-crash estimate, users who did not crash",
              orders[control & noncrash].astype(float), orders[treatment & noncrash].astype(float))

# The model's expected means over the same users. Only these lines read the simulator's planted effect.
truth_c, truth_t = world.expected_means(EXPERIMENT, "orders_per_user")
truth_itt = truth_t / truth_c - 1
nc_users = users.take(np.flatnonzero(noncrash))
nc_c, nc_t = world.expected_means(EXPERIMENT, "orders_per_user", users=nc_users)
truth_nc = nc_t / nc_c - 1
print(f"true effect (simulator), intent-to-treat: {truth_itt:+.1%}")
print(f"true effect (simulator), non-crash users: {truth_nc:+.1%}")
# Treatment's exposed users are its non-crash users, less the few with no session, who drop out of both arms alike;
# control's exposed users are nearly all its users. So this is the expected value of the exposed-only contrast, not
# the effect of anything.
print(f"expected value (simulator), exposed-only contrast: {nc_t / truth_c - 1:+.1%}")

# The planted non-crash effect is stored; the intent-to-treat truth is derived from the sampled population, so it is not.
truth = plans.load_truth(EXPERIMENT)["truth"]
assert abs(truth_nc - truth["orders_per_user"]["relative"]) < 0.001
