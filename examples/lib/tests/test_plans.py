"""Sizing: each population's minimum detectable effect under chapter 4's formula, and the plan files when present."""
import os

import lib  # noqa: F401
import numpy as np
import pytest

from lib import plans, stats, world

ROOT = plans.ROOT


@pytest.fixture(scope="module")
def history_sd():
    """The per-user standard deviation of 14-day orders in the 28-day pre-period, and its mean."""
    pre = world.simulate(world.make_users(), range(-28, 0))["baseline"].orders
    halves = np.concatenate([pre[:, 0:14].sum(1), pre[:, 14:28].sum(1)]).astype(float)
    return halves.std(ddof=1), halves.mean()


@pytest.mark.parametrize("name,arms", [("free-delivery-threshold", 2), ("three-variants", 3)])
def test_planned_sizes_give_five_percent_mde(name, arms, history_sd):
    """The two decision tests' populations give 5% (within 0.1 point) at 80% power under the formula."""
    sd, mean = history_sd
    alpha = 0.05 if arms == 2 else 0.025
    per_arm = world.EXPERIMENTS[name].population_size / arms
    rel = stats.mde_means(per_arm, sd, alpha, 0.80) / mean
    assert abs(rel - 0.05) < 0.001, rel


@pytest.mark.parametrize("name", [n for n in world.EXPERIMENTS if n not in ("reorder-button",)])
def test_plan_file_agrees_with_population_when_present(name, history_sd):
    """When experiments/NAME/plan.toml exists, its MDE and population_size agree with the formula to 0.1 point."""
    path = os.path.join(ROOT, "experiments", name, "plan.toml")
    if not os.path.exists(path):
        pytest.skip("plan.toml not written yet")
    plan = plans.load_plan(name)
    assert plan["population_size"] == world.EXPERIMENTS[name].population_size
    if plan["sizing"] == "none":
        # Not sized (plan 11, decision 5): the plan states no MDE and no power, and that is what this checks.
        assert "minimum_detectable_effect_relative" not in plan
        assert "power" not in plan
        return
    sd, mean = history_sd
    arms = len(plan["arms"])
    alpha = plan["alpha"]
    rel = stats.mde_means(plan["population_size"] / arms, sd, alpha, plan["power"]) / mean
    assert abs(rel - plan["minimum_detectable_effect_relative"]) < 0.001, rel
