"""Simulator tests: determinism, stream independence, truths, common random numbers and the stream registry."""
import os
import re
import subprocess
import sys

import lib  # noqa: F401
import numpy as np
import pytest

from lib import world

HERE = os.path.dirname(os.path.abspath(__file__))
LIB = os.path.dirname(HERE)


def _run_child(hash_seed):
    env = dict(os.environ, PYTHONHASHSEED=str(hash_seed), OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2")
    env["PYTHONPATH"] = os.path.dirname(LIB)
    out = subprocess.run([sys.executable, "-W", "error", os.path.join(HERE, "_child.py")], env=env,
                         capture_output=True, text=True, check=True)
    return out.stdout.strip()


def test_same_numbers_in_separate_processes_and_hash_seeds():
    """The same digest in two fresh processes, under PYTHONHASHSEED 0 and 1."""
    digests = {_run_child(0), _run_child(1), _run_child(0)}
    assert len(digests) == 1


def test_streams_are_unique_names():
    """No two stream names share a spawn key (plan 3.2): the registry is the list of names the simulator uses."""
    import hashlib
    names = world.stream_names()
    keys = [int.from_bytes(hashlib.sha256(n.encode()).digest()[:4], "big") for n in names]
    assert len(set(names)) == len(names)
    assert len(set(keys)) == len(keys)


def test_experiment_alone_equals_beside_another():
    """reorder-button's numbers are the same whether or not free-delivery-threshold is simulated first."""
    alone = world.run_experiment("reorder-button").observed.orders
    world.run_experiment("free-delivery-threshold")
    beside = world.run_experiment("reorder-button").observed.orders
    assert np.array_equal(alone, beside)


def test_true_effect_is_mean_of_per_user_differences():
    """expected_difference equals the mean over users of each user's expected (treatment minus control)."""
    users = world.population("reorder-button").users
    days = np.arange(14)
    arms = {a.name: a for a in world._arms_for("reorder-button", users, days, np.zeros(len(users), np.int64))}
    per_user = (world._expected(users, days, arms["treatment"])["completed"]
                - world._expected(users, days, arms["control"])["completed"])
    assert world.expected_difference("reorder-button", "orders_per_user") == pytest.approx(per_user.mean(), rel=1e-12)


def test_planted_relative_truth_is_five_percent():
    """Orders per user rise by exactly the planted 5% in expectation (same penalty in both arms)."""
    control, treated = world.expected_means("reorder-button", "orders_per_user")
    assert treated / control - 1 == pytest.approx(0.05, abs=1e-9)


def test_realised_difference_is_within_noise_of_truth():
    """The simulated per-user differences average to the truth, within four standard errors."""
    run = world.run_experiment("reorder-button")
    o = run.observed
    ctrl = o.orders[run.labels == "control"][:, 28:].sum(1)
    trt = o.orders[run.labels == "treatment"][:, 28:].sum(1)
    se = np.sqrt(ctrl.var(ddof=1) / len(ctrl) + trt.var(ddof=1) / len(trt))
    truth = world.expected_difference("reorder-button", "orders_per_user")
    assert abs(trt.mean() - ctrl.mean() - truth) < 4 * se


def test_common_random_numbers_never_reduce_orders():
    """A higher order rate gives at least as many orders for every user-day (the Poisson quantile is monotone)."""
    users = world.make_users(5_000)
    tables = world.simulate(users, range(0, 14), arms=(world._flat_arm("a", 5_000, 1.0),
                                                       world._flat_arm("b", 5_000, 1.05)))
    assert np.all(tables["b"].placed >= tables["a"].placed)


def test_poisson_quantile_matches_scipy():
    """The simulator's Poisson quantile is scipy's inverse cdf, except where the cdf hits u exactly."""
    from scipy import stats as sps
    rng = np.random.default_rng(3)
    u = rng.random(200_000)
    lam = rng.gamma(0.5, 0.1, 200_000) * 14
    ours = world._poisson_quantile(u, lam)
    theirs = np.maximum(sps.poisson.ppf(u, lam), 0)
    assert np.mean(ours == theirs) > 0.9999


def test_no_user_day_exceeds_the_order_slots():
    """Every user-day in the full population fits the basket slots (MAX_ORDER_SLOTS)."""
    table = world.simulate(world.make_users(), range(0, 7))["baseline"]
    assert table.placed.max() <= world.MAX_ORDER_SLOTS


def test_crashing_users_have_no_sessions_in_treatment():
    """New-checkout's Android 4.12 treatment users log no sessions and place no orders in the test (plan 3.4)."""
    run = world.run_experiment("new-checkout")
    users = run.population.users
    crash = (users.platform == 1) & (users.version == "4.12")
    trt = run.labels == "treatment"
    assert crash[trt].any()
    assert run.tables["treatment"].sessions[crash & trt][:, 28:].sum() == 0
    assert run.tables["treatment"].placed[crash & trt][:, 28:].sum() == 0


def test_no_hash_builtin_or_global_random_in_simulator_code():
    """The simulator and assignment code never use hash(), numpy's global random functions or the random module."""
    banned = re.compile(r"(?<![\w.])hash\(|numpy\.random\.(?!Generator|PCG64|SeedSequence)|np\.random\.(?!Generator|PCG64|SeedSequence)|^import random|^from random ")
    for name in ("world.py", "assign.py", "stats.py", "metrics.py"):
        with open(os.path.join(LIB, name), encoding="utf-8") as handle:
            for number, line in enumerate(handle, 1):
                code = line.split("#")[0]
                assert not banned.search(code), f"{name}:{number}: {line.strip()}"


def test_session_rows_flags_match_completed_orders_per_user_day():
    """Every user-day's completed orders land in exactly that many of its sessions (plan 3.2, chapter 5)."""
    users = world.make_users().take(np.arange(2000))
    table = world.simulate(users, range(3))["baseline"]
    row, day, flag = world.session_rows(table, world.stream("test/session-rows"))
    per_user_day = np.bincount(row * 3 + day, weights=flag, minlength=2000 * 3).reshape(2000, 3)
    assert np.array_equal(per_user_day, table.orders)
    assert len(row) == int(table.sessions.sum())


_HISTORY_FIELDS = ("placed", "cancelled", "orders", "sessions", "cents", "minutes", "hour")


@pytest.mark.parametrize("experiment", sorted(world.EXPERIMENTS))
def test_history_is_identical_across_arms(experiment):
    """Before an experiment starts, every per-user quantity is the same under every arm (plan 3.4).

    Orders, sessions, cents, cancellations, delivery minutes and hours are compared on every history day, for
    the experiment's own population (the full population, with its assignment, for scenario worlds).
    """
    spec = world.EXPERIMENTS[experiment]
    pop = world.population(experiment)
    days = np.arange(-world.PRE_DAYS, spec.days)
    history = days < 0
    if spec.scenario:
        full = world.make_users()
        labels = world.assign_arms(pop.users.ids, spec.hash_salt, spec.arms, spec.shares)
        assignment = np.zeros(world.N_USERS, dtype=np.int64)
        assignment[pop.users.uidx] = [spec.arms.index(label) for label in labels]
        arms = world._arms_for(experiment, full, days, np.zeros(world.N_USERS, dtype=np.int64))
        tables = world.simulate(full, days, arms, world.Scenario(assignment, arms))
    else:
        arms = world._arms_for(experiment, pop.users, days, pop.first_exposure)
        tables = world.simulate(pop.users, days, arms)
    first, *rest = tables.values()
    for other in rest:
        for field in _HISTORY_FIELDS:
            a = getattr(first, field)[:, history]
            b = getattr(other, field)[:, history]
            assert np.array_equal(a, b), f"{experiment}: {field} differs before the start"
