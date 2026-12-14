"""Chapter 10's lib additions: the split gate, the decision rule, the regression adjustment against CUPED, the balance
and guardrail lines, the triggered and diluted reads on a known effect, and the offline draw."""
import lib  # noqa: F401
import numpy as np
import pytest

from lib import readout as r, stats, variance, world


def _est(diff, low, high):
    return stats.Estimate(diff, (high - low) / 3.92, low, high, 0.5, 1000, 1000)


def test_gate_prints_the_line_and_passes_a_planned_split(capsys):
    """A split as planned prints the SRM line with p near one and returns it."""
    labels = np.array(["control"] * 500 + ["treatment"] * 500)
    p = r.gate(labels, ("control", "treatment"), [0.5, 0.5])
    out = capsys.readouterr().out
    assert p == pytest.approx(1.0)
    assert "split check (SRM), p: 1.000" in out


def test_gate_names_the_subset_and_asserts_on_a_broken_split(capsys):
    """The subset is named on both lines, and a split far from plan stops the example."""
    labels = np.array(["control"] * 900 + ["treatment"] * 100)
    with pytest.raises(AssertionError):
        r.gate(labels, ("control", "treatment"), [0.5, 0.5], subset="triggered users")
    assert "split check (SRM), p, triggered users: < 0.001" in capsys.readouterr().out


@pytest.mark.parametrize("low, diff, passes, expected", [
    (0.01, 0.03, [True, True], "ship"),
    (0.01, 0.03, [True, False], "stop"),       # a clear primary with a failing guardrail is not a ship, and not iterate
    (-0.01, 0.02, [True, True], "iterate"),
    (-0.01, 0.02, [False, True], "iterate"),   # guardrails do not decide an iterate
    (-0.01, -0.02, [True, True], "stop"),
])
def test_decision_rule_as_the_plan_writes_it(low, diff, passes, expected):
    """Ship needs a primary above zero and every guardrail; iterate needs a positive primary whose interval includes
    zero; anything else is stop."""
    primary = _est(diff, low, diff + (diff - low))
    assert r.decide(primary, passes) == expected


def test_adjusted_equals_cuped_with_the_pooled_theta():
    """With one covariate, the regression coefficient equals the CUPED difference with the pooled within-arm theta."""
    rng = np.random.default_rng(3)
    n = 4000
    arm = rng.random(n) < 0.5
    x = rng.normal(5, 2, n)
    y = 0.4 * arm + 1.5 * x + rng.normal(0, 3, n)
    labels = np.where(arm, "treatment", "control")
    theta = variance.cuped_theta(y, x, arm=arm.astype(int))
    adj = variance.cuped_adjust(y, x, theta)
    cuped = adj[arm].mean() - adj[~arm].mean()
    assert r.adjusted(y, labels, x.reshape(-1, 1)).diff == pytest.approx(cuped, rel=1e-9)


def test_adjusted_recovers_the_effect_and_narrows_the_interval():
    """On a covariate that predicts the outcome, the adjusted estimate is near the planted effect with a narrower
    interval than the unadjusted one."""
    rng = np.random.default_rng(4)
    n = 6000
    arm = rng.random(n) < 0.5
    x = rng.normal(0, 1, n)
    y = 0.3 * arm + 2.0 * x + rng.normal(0, 1, n)
    labels = np.where(arm, "treatment", "control")
    raw = stats.difference(y[~arm], y[arm])
    est = r.adjusted(y, labels, x.reshape(-1, 1))
    assert abs(est.diff - 0.3) < 4 * est.se
    assert est.se < 0.6 * raw.se


def test_balance_is_zero_for_identical_groups_and_signed_otherwise():
    """Groups with the same values have a standardised difference of zero; a treated group one unit higher in a
    column with pooled SD 0.5 reads +2.0."""
    v = np.arange(200) % 4
    X = np.column_stack([v, v, v, v, v, v]).astype(float)
    treated = (np.arange(200) // 4) % 2 == 0
    lines = r.balance_lines(X, treated)
    assert len(lines) == 6
    assert all(abs(float(line.split(": ")[-1])) < 1e-9 for line in lines)
    shift = np.arange(200) % 2 * 1.0                     # a column alternating 0, 1 inside each group
    X2 = np.column_stack([shift + treated, shift, shift, shift, shift, shift])
    sd = np.sqrt((X2[treated, 0].var(ddof=1) + X2[~treated, 0].var(ddof=1)) / 2)
    assert float(r.balance_lines(X2, treated)[0].split(": ")[-1]) == pytest.approx(1.0 / sd, abs=0.001)


def test_share_text_counts_the_share_and_its_interval():
    """One share prints as count, n, share and a Wilson interval, with the count in thousands separators."""
    text = r.share_text("triggered users", np.array([True] * 2 + [False] * 2))
    assert text.startswith("triggered users: 2 of 4 (50.0%, [")


def _table(orders, arm, **columns):
    """A DailyTable with the given per-user-day orders; other columns default to orders, and days are test days."""
    n, days = orders.shape
    zeros = np.zeros((n, days), dtype=np.int64)
    fields = dict(placed=orders, cancelled=zeros, orders=orders, sessions=orders, cents=zeros, minutes=zeros,
                  hour=zeros)
    fields.update(columns)
    return world.DailyTable(days=np.arange(days), uidx=np.arange(n), arm=arm, **fields)


class _Run:
    """The attributes of a Run that the readout functions read."""

    def __init__(self, table, labels):
        self.observed = table
        self.labels = labels
        self.days = table.days


def test_triggered_effect_and_its_dilution_on_a_known_effect():
    """The treatment adds one order to the triggered half only: the triggered estimate is one order per user and the
    diluted estimate over everyone is half of it."""
    rng = np.random.default_rng(5)
    n = 4000
    labels = np.where(rng.random(n) < 0.5, "treatment", "control")
    trig = np.arange(n) % 2 == 0
    base = rng.integers(0, 3, size=(n, 1))
    orders = base + ((labels == "treatment") & trig)[:, None].astype(np.int64)
    reads = r.triggered_and_all(_Run(_table(orders, labels), labels), trig)
    assert reads["triggered"][0].diff == pytest.approx(1.0, abs=0.15)
    assert reads["all"][0].diff == pytest.approx(0.5, abs=0.08)
    assert reads["triggered"][1].rel > reads["all"][1].rel


def test_guardrail_lines_read_harm_in_the_right_direction():
    """No effect passes both guardrails; a revenue fall of 10% fails its relative margin of -2%."""
    rng = np.random.default_rng(6)
    n = 20_000
    labels = np.where(rng.random(n) < 0.5, "treatment", "control")
    orders = rng.integers(1, 3, size=(n, 3))
    minutes = orders * rng.integers(15, 25, size=(n, 3))
    cents = orders * rng.integers(2000, 3000, size=(n, 3))
    plan = {"guardrail_metrics": ["delivery_minutes_per_order", "revenue_cents_per_user"],
            "guardrail_margins": {"delivery_minutes_per_order": 1.0, "revenue_cents_per_user_relative": -0.02}}
    _, passes = r.guardrail_lines(_table(orders, labels, minutes=minutes, cents=cents), plan)
    assert passes == [True, True]
    falling = np.where((labels == "treatment")[:, None], cents * 0.9, cents).astype(np.int64)
    _, passes_down = r.guardrail_lines(_table(orders, labels, minutes=minutes, cents=falling), plan)
    assert passes_down == [True, False]


def test_offline_draws_hit_the_planned_rates_on_their_own_stream():
    """The held-out draws land near each planned rate, and the same stream gives the same draws."""
    rates = {"incumbent": 0.41, "new model": 0.52}
    a = r.offline_accuracy(world.stream("example/offline-vs-online"), rates, 200_000)
    b = r.offline_accuracy(world.stream("example/offline-vs-online"), rates, 200_000)
    for name, rate in rates.items():
        assert abs(a[name].mean() - rate) < 0.005
        assert np.array_equal(a[name], b[name])


class _Potential:
    """The attributes of a Run that the truth and re-assignment functions read: both arms' potential outcomes."""

    def __init__(self, control, treatment, labels, days):
        self.tables = {"control": control, "treatment": treatment}
        self.labels = labels
        self.days = days


def test_triggered_truth_is_over_the_triggered_users_and_their_control_mean():
    """A planted +1 on the triggered users only: the truth is one order per user, and the relative truth is over the
    triggered control mean of the potential outcomes, not an expected one."""
    rng = np.random.default_rng(7)
    n = 4000
    trig = np.arange(n) % 3 == 0
    y0 = rng.integers(0, 4, size=(n, 2))
    run = _Potential(_table(y0, "control"), _table(y0 + trig[:, None] * np.array([1, 0]), "treatment"), np.array(["control"] * n), np.arange(2))
    diff, rel, control = r.triggered_truth(run, trig)
    assert diff == pytest.approx(1.0)
    assert control == pytest.approx(y0[trig].sum(axis=1).mean())
    assert rel == pytest.approx(1.0 / control)


def test_reassignments_are_reproducible_and_zero_without_an_effect():
    """The same stream gives the same draws; with identical potential outcomes every re-assignment reads zero."""
    rng = np.random.default_rng(8)
    n = 3000
    trig = rng.random(n) < 0.3
    labels = np.where(rng.random(n) < 0.5, "treatment", "control")
    y0 = np.full((n, 2), 2)
    same = _Potential(_table(y0, "control"), _table(y0, "treatment"), labels, np.arange(2))
    assert np.all(r.triggered_reassignments(same, trig, np.random.default_rng(1), draws=20) == 0.0)
    y0 = rng.integers(0, 4, size=(n, 2))
    effect = _Potential(_table(y0, "control"), _table(y0 + np.array([1, 0]), "treatment"), labels, np.arange(2))
    a = r.triggered_reassignments(effect, trig, np.random.default_rng(2), draws=200)
    b = r.triggered_reassignments(effect, trig, np.random.default_rng(2), draws=200)
    assert a.shape == (200,)
    assert np.array_equal(a, b)
    assert a.mean() == pytest.approx(1.0, abs=4 * a.std(ddof=1) / np.sqrt(200))


def test_reassign_lines_state_the_mean_interval_and_the_run_in_sds():
    """The summary prints the mean with its interval for the mean, the SD and n = 200; a run two SDs above the mean
    reads +2.0 SDs."""
    values = np.array([-1.0, 1.0] * 100)
    sd = values.std(ddof=1)
    head, tail = r.reassign_lines(values, _est(2 * sd, 0.0, 4 * sd))
    assert head.startswith("triggered estimate over 200 re-assignments: mean +0.000 orders per user")
    assert "(95% interval [-" in head and "for the mean), SD " in head and head.endswith("n = 200")
    assert tail == "this run's triggered estimate, in SDs from that mean: +2.0"
