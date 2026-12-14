"""The readout a decision is made from (chapter 10): the split check, the primary with its interval and n, the guardrails
as non-inferiority tests, and the plan's decision rule; plus the triggered and diluted reads of a feature that runs on
some users, and the offline check beside it.

Every estimate is treatment minus control, as in `stats.difference`. A relative effect is that difference over the
control mean (`designs.relative`), so its interval treats the control mean as fixed.
"""
import numpy as np

from lib import assign, designs, metrics, power, stats, variance, world

ARMS = ("control", "treatment")
COVARIATE_NAMES = ("orders_pre_28d", "sessions_pre_28d", "city Harbour", "city Hill", "platform Android",
                   "platform web")


def gate(labels, arms, shares, subset=None):
    """Print the arm counts and the split check (SRM) line for the users analysed, and assert the split is not broken.

    `subset` names a subset of the users (such as "triggered users") and is added to both lines. Returns p.
    """
    labels = np.asarray(labels)
    counts = [int((labels == arm).sum()) for arm in arms]
    _, p = assign.srm_chi_square(counts, shares)
    tag = f", {subset}" if subset else ""
    print(f"users per arm{tag}: " + ", ".join(f"{arm} {n:,}" for arm, n in zip(arms, counts)))
    print(f"split check (SRM), p{tag}: {designs.p_text(p)}")
    assert p >= designs.LINE, "the split is broken: fix the assignment before reading any estimate"
    return p


def share_text(label, flags):
    """A share of users with its 95% Wilson interval: label, count, n and share, as the book prints a count."""
    flags = np.asarray(flags, dtype=bool)
    k, n = int(flags.sum()), len(flags)
    low, high = power.wilson_interval(k, n)
    return f"{label}: {k:,} of {n:,} ({k / n:.1%}, [{low:.1%}, {high:.1%}])"


def diff_text(label, est):
    """One absolute estimate with its interval and the two arm sizes, on one line."""
    return f"{label}: {est.diff:+.3f} [{est.low:+.3f}, {est.high:+.3f}], n {est.n_a:,} and {est.n_b:,}"


def rel_text(label, rel):
    """One relative estimate with its interval and the two arm sizes, on one line."""
    return f"{label}: {designs.relative_text(rel)}"


def arm_values(values, labels, arm, mask=None):
    """The values of one arm, optionally only where `mask` is true (for example, the triggered users)."""
    keep = np.asarray(labels) == arm
    if mask is not None:
        keep = keep & np.asarray(mask, dtype=bool)
    return np.asarray(values, dtype=float)[keep]


def window_totals(table, column, mask):
    """Each user's total of one DailyTable column over the days where `mask` is true (here, the test days)."""
    return getattr(metrics.window(table, mask), column).sum(axis=1).astype(float)


def truth(experiment, metric, users=None):
    """Truth only (the simulator): the expected difference and relative difference of a metric over the users."""
    control, treated = world.expected_means(experiment, metric, users=users)
    return treated - control, treated / control - 1


def print_truth(label, diff, rel, base="of the expected control mean"):
    """The simulator's computed effect, labelled as the book labels every truth. `base` names the control mean the
    relative effect is over: the expected control mean for all assigned users, and the triggered control mean (see
    `triggered_truth`) for the triggered users."""
    print(f"true effect (simulator), {label}: {diff:+.3f} orders per user, {rel:+.1%} {base}")


def triggered_truth(run, trigger, column="orders"):
    """Truth only: the triggered users' effect from both arms' potential outcomes over the test days, which the simulator
    keeps for every user under each arm. The relative effect is over the triggered control mean of those outcomes,
    not the expected one: the trigger is chosen on control's own draws. Returns (diff, rel, control mean)."""
    mask = np.asarray(trigger, dtype=bool)
    control = window_totals(run.tables["control"], column, run.days >= 0)[mask].mean()
    treated = window_totals(run.tables["treatment"], column, run.days >= 0)[mask].mean()
    return treated - control, treated / control - 1, control


def triggered_reassignments(run, trigger, rng, draws=200, column="orders"):
    """The triggered difference (treatment minus control) over `draws` re-assignments of the same users. Labels are
    shuffled over every user, keeping the arm counts, and each user's outcome is their potential outcome under the arm
    they land in. The trigger and the outcomes stay fixed, so no new simulation runs."""
    mask = np.asarray(trigger, dtype=bool)
    y0 = window_totals(run.tables["control"], column, run.days >= 0)
    y1 = window_totals(run.tables["treatment"], column, run.days >= 0)
    out = np.empty(draws)
    for i in range(draws):
        treat = rng.permutation(np.asarray(run.labels) == ARMS[1])
        out[i] = y1[treat & mask].mean() - y0[~treat & mask].mean()
    return out


def reassign_lines(values, est):
    """The re-assignment summary: the mean with its 95% interval for the mean, the SD and n, then this run's triggered
    estimate in SDs from that mean."""
    values = np.asarray(values, dtype=float)
    n, mean, sd = len(values), values.mean(), values.std(ddof=1)
    half = 1.96 * sd / np.sqrt(n)
    return [
        f"triggered estimate over {n} re-assignments: mean {mean:+.3f} orders per user "
        f"(95% interval [{mean - half:+.3f}, {mean + half:+.3f}] for the mean), SD {sd:.3f}, n = {n}",
        f"this run's triggered estimate, in SDs from that mean: {(est.diff - mean) / sd:+.1f}",
    ]


def triggered_and_all(run, trigger, column="orders"):
    """A feature that runs on the triggered users, read two ways over the test days: on those users alone, and on
    every assigned user (the diluted read). Returns {"triggered": (Estimate, Relative), "all": (Estimate, Relative)}.
    """
    totals = window_totals(run.observed, column, run.days >= 0)
    everyone = np.ones(len(totals), dtype=bool)
    out = {}
    for key, mask in (("triggered", np.asarray(trigger, dtype=bool)), ("all", everyone)):
        a = arm_values(totals, run.labels, ARMS[0], mask)
        b = arm_values(totals, run.labels, ARMS[1], mask)
        out[key] = (stats.difference(a, b), designs.relative(a, b))
    return out


def offline_accuracy(rng, rates, cases):
    """Top-1 hits on `cases` held-out stock-outs, one boolean array per model, drawn independently at each rate.

    The rates are the accuracies the cases are drawn at: the printed accuracies check the draw, they do not measure
    a model.
    """
    return {name: rng.random(cases) < rate for name, rate in rates.items()}


def covariates(run):
    """The plan's four covariates per user, from the 28 days before the test: orders, sessions, and city and platform
    indicators coded as chapter 6's `cupac_features` codes them (North and iOS are the baseline)."""
    pre = run.days < 0
    users = run.population.users
    cols = [run.observed.orders[:, pre].sum(axis=1), run.observed.sessions[:, pre].sum(axis=1),
            users.city == 1, users.city == 2, users.platform == 1, users.platform == 2]
    return np.column_stack(cols).astype(float)


def balance_lines(X, treated):
    """One line per covariate: the standardised difference, treatment minus control, over the pooled SD."""
    treated = np.asarray(treated, dtype=bool)
    t, c = X[treated], X[~treated]
    sd = np.sqrt((t.var(axis=0, ddof=1) + c.var(axis=0, ddof=1)) / 2)
    smd = (t.mean(axis=0) - c.mean(axis=0)) / sd
    return [f"covariate balance, {name} (standardised difference): {v:+.3f}"
            for name, v in zip(COVARIATE_NAMES, smd)]


def adjusted(y, labels, X):
    """The regression-adjusted difference on the plan's covariates (variance.regression_adjust, HC1 interval)."""
    treated = (np.asarray(labels) == ARMS[1]).astype(float)
    return variance.regression_adjust(y, treated, X)


def guardrail_lines(window, plan):
    """Each guardrail as a non-inferiority test at the plan's margin, as lines, and whether each passes.

    A margin named by the metric (an absolute margin) passes when the upper end of the interval is below it: harm is
    an increase. A margin named `<metric>_relative` passes when the lower end of the relative effect is above it: harm
    is a fall. Returns (lines, passes).
    """
    lines, passes = [], []
    for name in plan["guardrail_metrics"]:
        num, den = metrics.metric_sums(window, metrics.METRICS[name], ARMS)
        if name in plan["guardrail_margins"]:
            est = metrics.ratio(num, den, ARMS)
            margin = plan["guardrail_margins"][name]
            ok = est.high < margin
            lines.append(diff_text(name, est))
            lines.append(f"{name}, margin (plan): {margin:+.3f} {metrics.METRICS[name].unit}")
            lines.append(f"{name}, upper end below margin: {'yes' if ok else 'no'}")
        else:
            # The relative interval treats the control mean as fixed (designs.relative).
            margin = plan["guardrail_margins"][f"{name}_relative"]
            rel = designs.relative(num[ARMS[0]], num[ARMS[1]])
            ok = rel.low > margin
            lines.append(rel_text(f"{name}, relative", rel))
            lines.append(f"{name}, margin (plan): {margin:+.1%} relative")
            lines.append(f"{name}, lower end above margin: {'yes' if ok else 'no'}")
        passes.append(ok)
    return lines, passes


def decide(primary, guardrails_pass):
    """The plan's decision rule as written: ship if the primary's interval is above zero and every guardrail passes;
    iterate if the primary is positive but its interval includes zero; stop otherwise (including a clear primary with
    a failing guardrail)."""
    if primary.low > 0:
        return "ship" if all(guardrails_pass) else "stop"
    return "iterate" if primary.diff > 0 else "stop"
