"""Batched bandit allocation against a fixed split, simulated for chapter 8 (users arrive in daily batches).

Each arm's rate is a Bernoulli probability (an ordering rate, say). The bandit gives each day's batch to arm B with
the posterior probability that B is better, from a uniform Beta prior: batched Thompson sampling, which updates the
posterior once a day. The fixed split gives half of each batch to each arm. Every repetition is one run of the whole
schedule, and each returns whether its naive (Wald) 95% interval excludes zero.
"""
import numpy as np

from lib import bayes


def _run(rates, rng, reps, days, batch, adaptive, draws):
    p_a, p_b = rates
    n = np.zeros((reps, 2))        # users per arm so far
    conv = np.zeros((reps, 2))     # completed orders per arm so far
    lost = np.zeros(reps)          # expected orders lost against always showing the better arm
    for _ in range(days):
        if adaptive:
            # Each arm's posterior is chapter 7's beta_posterior; the batch goes to B with the share of posterior
            # draws in which B's rate is the larger.
            a_a, b_a = bayes.beta_posterior(conv[:, :1], n[:, :1])
            a_b, b_b = bayes.beta_posterior(conv[:, 1:], n[:, 1:])
            a_draws = rng.beta(a_a, b_a, size=(reps, draws))
            b_draws = rng.beta(a_b, b_b, size=(reps, draws))
            to_b = rng.binomial(batch, (b_draws > a_draws).mean(axis=1))
        else:
            to_b = np.full(reps, batch // 2)
        to_a = batch - to_b
        n[:, 0] += to_a
        n[:, 1] += to_b
        conv[:, 0] += rng.binomial(to_a, p_a)
        conv[:, 1] += rng.binomial(to_b, p_b)
        lost += to_a * max(p_b - p_a, 0.0) + to_b * max(p_a - p_b, 0.0)
    rate = conv / n
    diff = rate[:, 1] - rate[:, 0]                       # final estimate: B minus A, in rate units
    se = np.sqrt((rate * (1 - rate) / n).sum(axis=1))
    return {"lost": lost, "bias": diff - (p_b - p_a), "width": 2 * 1.96 * se, "share_b": n[:, 1] / n.sum(axis=1),
            "users": n.sum(axis=1), "excludes": np.abs(diff) > 1.96 * se}


def thompson_batches(rates, rng, reps, days=20, batch=2_000, draws=1_000):
    """Batched Thompson sampling over `days` daily batches, `reps` repetitions. Returns a dict of (reps,) arrays: "lost"
    (expected orders lost), "bias" and "width" of the final B-minus-A estimate, "share_b", "users", and "excludes"
    (True where the naive 95% interval excludes zero)."""
    return _run(rates, rng, reps, days, batch, True, draws)


def fixed_split(rates, rng, reps, days=20, batch=2_000):
    """The same schedule with a fixed 50/50 split, returned in the same form as `thompson_batches`."""
    return _run(rates, rng, reps, days, batch, False, 0)
