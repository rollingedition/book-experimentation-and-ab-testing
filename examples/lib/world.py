"""The simulated business: its users, their daily orders, sessions and baskets, the courier model, and the
experiments the book plants in it.

Every random number comes from a named stream (`stream`), derived from ROOT_SEED and the stream's name, so the
same numbers come out in any process, under any hash seed, and whether or not another experiment is simulated
first. Money is in integer cents. Per-user-day uniforms are shared by every arm (common random numbers), so
a higher order rate gives the same or more orders for every user.

Two things the book's analysis code must never read: the truth functions (`expected_means`,
`expected_difference`, `global_worlds`). They are for the lines that print what was planted.
"""
import functools
import hashlib
import math
from dataclasses import dataclass, fields
from typing import Callable, Optional

import numpy as np
from scipy import stats as sps

from lib.assign import assign_arms

ROOT_SEED = 20261213
N_USERS = 150_000

CITIES = ("North", "Harbour", "Hill")
CITY_SHARE = (0.40, 0.35, 0.25)
CITY_MULT = np.array([1.00, 0.95, 1.10])
PLATFORMS = ("iOS", "Android", "web")
PLATFORM_SHARE = (0.52, 0.38, 0.10)
PLATFORM_MULT = np.array([1.00, 0.90, 0.80])
VERSIONS = {
    "iOS": (("5.9", 0.30), ("6.0", 0.70)),
    "Android": (("4.12", 0.10), ("4.13", 0.30), ("4.14", 0.60)),  # 4.12 is the version whose treatment crashes
    "web": (("web", 1.00),),
}
NEW_SHARE = 0.15
NEW_MULT = 0.60
OFFICE_SHARE = 0.003
BASE_RATE_SHAPE, BASE_RATE_SCALE = 0.5, 0.10  # G_i: the user's base orders per day
ACTIVITY_SHAPE, ACTIVITY_SCALE = 2.0, 0.5     # A_i: drives browsing sessions
SESSION_RATE = 1.5
SEASON = np.array([0.95, 0.95, 0.98, 1.02, 1.12, 1.18, 0.80])  # Monday first; day 0 is a Monday
HOUR_WEIGHTS = np.array([
    0.010, 0.005, 0.003, 0.002, 0.002, 0.004, 0.012, 0.030, 0.050, 0.060, 0.065, 0.080,
    0.090, 0.075, 0.050, 0.045, 0.050, 0.065, 0.085, 0.090, 0.070, 0.050, 0.030, 0.015,
])
HOUR_W = HOUR_WEIGHTS / HOUR_WEIGHTS.sum()
HOUR_CDF = np.cumsum(HOUR_W)
BASKET_LOG_MEAN = math.log(2400)     # median basket 2,400 cents before the per-user location
BASKET_LOG_LOC_SD = 0.25             # per-user location spread
BASKET_SIGMA = 0.45                  # per-order spread
BASKET_MIN = 100
OFFICE_BASKET = 20_000               # office orders cost 20,000 x (1 + Lomax(2.5)) cents
OFFICE_TAIL_SHAPE = 2.5
MAX_ORDER_SLOTS = 12                 # basket draws per user-day; the test asserts no user-day needs more
STOCKOUT_PER_ORDER = 0.10
HISTORY_DAYS = 56
PRE_DAYS = 28                        # the pre-period used for covariates and for eligibility

# Couriers per city and hour band (peak, day, night). Hours 11-13 and 17-20 are peak; 23 and 0-7 are night.
# The plan's starting counts (120/70/25 and so on) left the day and night bands above load 1.5. These counts are
# set so that no hour's expected load on an average day exceeds 0.85 in its band (plan 3.3, prober's change).
PEAK_HOURS = (11, 12, 13, 17, 18, 19, 20)
NIGHT_HOURS = (23, 0, 1, 2, 3, 4, 5, 6, 7)
BAND = np.array([0 if h in PEAK_HOURS else 2 if h in NIGHT_HOURS else 1 for h in range(24)])
COURIERS = np.array([[136, 98, 46], [114, 82, 38], [94, 68, 32]])   # rows: cities
COURIERS_BY_HOUR = COURIERS[:, BAND]                                 # (3, 24)
DELAY_FREE_MINUTES = 22.0
DELAY_PER_MINUTE = 0.01
BASE_MINUTES = 18.0
MINUTES_PER_LOAD2 = 14.0
LOAD_CAP = 2.5
CANCEL_FREE_MINUTES = 28.0
CANCEL_RAMP_MINUTES = 20.0
CANCEL_CAP = 0.5
HOME_FEED_LONG_RUN = 0.04            # the home-feed curve (plan 3.4)
HOME_FEED_NOVELTY = 0.08
HOME_FEED_NOVELTY_HALF_LIFE = 4.0
HOME_FEED_LEARN_HALF_LIFE = 6.0


def stream(name):
    """Return the numpy Generator for a named stream.

    The stream's spawn key is the first four bytes of SHA-256 over the name. Names are of the form
    "scope/table/field", for example "world/users/city" or "exp/reorder-button/population".
    """
    key = int.from_bytes(hashlib.sha256(name.encode("utf-8")).digest()[:4], "big")
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(ROOT_SEED, spawn_key=(key,))))


# ---------------------------------------------------------------------------------------------------------------
# Users
# ---------------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Users:
    """The users of a simulation, one row each.

    `uidx` is the row in the full population (0 to N_USERS - 1); every per-day draw is indexed by it, so a user's
    numbers don't depend on which other users are simulated. `rate` is r_i, the user's base orders per day before
    season, penalty and any experiment. `basket_mu` is the log of the user's basket location.
    """

    uidx: np.ndarray
    city: np.ndarray
    platform: np.ndarray
    version: np.ndarray
    is_new: np.ndarray
    signup_week: np.ndarray
    is_office: np.ndarray
    office_rank: np.ndarray
    activity: np.ndarray
    rate: np.ndarray
    basket_mu: np.ndarray

    def __len__(self):
        return len(self.uidx)

    @property
    def ids(self):
        """The user IDs, "u-000042" style, as an object array."""
        return np.array([f"u-{i:06d}" for i in self.uidx], dtype=object)

    def take(self, rows):
        """Return the users at the given rows of this set, as a new Users."""
        return Users(**{f.name: getattr(self, f.name)[rows] for f in fields(self)})


def _categorical(u, shares):
    """Map uniforms to category indices with the given shares (cumulative inverse CDF)."""
    cum = np.cumsum(shares)
    return np.minimum(np.searchsorted(cum, u, side="right"), len(shares) - 1)


@functools.lru_cache(maxsize=1)
def _population():
    """Draw every user of the full population, once."""
    n = N_USERS
    city = _categorical(stream("world/users/city").random(n), CITY_SHARE)
    platform = _categorical(stream("world/users/platform").random(n), PLATFORM_SHARE)
    u_version = stream("world/users/version").random(n)
    version = np.empty(n, dtype=object)
    for p, platform_name in enumerate(PLATFORMS):
        rows = platform == p
        labels, shares = zip(*VERSIONS[platform_name])
        version[rows] = np.array(labels, dtype=object)[_categorical(u_version[rows], shares)]
    is_new = stream("world/users/is_new").random(n) < NEW_SHARE
    signup = np.where(
        is_new,
        stream("world/users/signup_new").integers(-4, 0, n),           # weeks -4 to -1
        stream("world/users/signup_established").integers(-60, -4, n),  # weeks -60 to -5
    )
    is_office = stream("world/users/office").random(n) < OFFICE_SHARE
    office_rank = np.where(is_office, np.cumsum(is_office) - 1, -1)
    base = stream("world/users/base_rate").gamma(BASE_RATE_SHAPE, BASE_RATE_SCALE, n)
    activity = stream("world/users/activity").gamma(ACTIVITY_SHAPE, ACTIVITY_SCALE, n)
    basket_mu = BASKET_LOG_MEAN + stream("world/users/basket_location").normal(0.0, BASKET_LOG_LOC_SD, n)
    rate = base * CITY_MULT[city] * PLATFORM_MULT[platform] * np.where(is_new, NEW_MULT, 1.0)
    return Users(
        uidx=np.arange(n), city=city, platform=platform, version=version, is_new=is_new,
        signup_week=signup.astype(np.int64), is_office=is_office, office_rank=office_rank.astype(np.int64),
        activity=activity, rate=rate, basket_mu=basket_mu,
    )


def make_users(n=N_USERS):
    """Return the first n users of the population (all of them by default)."""
    if not 0 < n <= N_USERS:
        raise ValueError(f"n must be between 1 and {N_USERS}")
    full = _population()
    return full if n == N_USERS else full.take(np.arange(n))


# ---------------------------------------------------------------------------------------------------------------
# Daily draws, couriers and the penalty on ordering
# ---------------------------------------------------------------------------------------------------------------

_DAILY_UNIFORMS = ("u_orders", "u_cancel", "u_browse", "u_hour", "u_stock")


def _poisson_quantile(u, lam):
    """Poisson quantile: the smallest k with P(X <= k) >= u, for each u and rate lam.

    Counts the k with P(X <= k) < u, building the cdf from the pmf recursion. This is the same inverse-cdf
    definition as scipy's ppf, and it is much faster on 150,000 users (scipy takes about 0.13 s a call).
    """
    u = np.asarray(u, dtype=float)
    lam = np.asarray(lam, dtype=float)
    pmf = np.exp(-lam)
    cdf = pmf.copy()
    count = np.zeros(u.shape, dtype=np.int64)
    k = 0
    while True:
        below = cdf < u
        if not below.any():
            return count
        count += below
        k += 1
        pmf = pmf * lam / k
        cdf = cdf + pmf


def _day_draws(day):
    """Every random number for one day, for the full population, from that day's named streams.

    A day's draws don't depend on any other day, so simulating a subset of days gives the same numbers as the
    same days inside a longer run.
    """
    out = {f: stream(f"world/daily/{f}/{day}").random(N_USERS) for f in _DAILY_UNIFORMS}
    out["basket_z"] = stream(f"world/daily/basket_z/{day}").standard_normal((N_USERS, MAX_ORDER_SLOTS))
    n_office = int(_population().office_rank.max()) + 1
    out["office_tail"] = stream(f"world/daily/office_tail/{day}").pareto(OFFICE_TAIL_SHAPE, (n_office, MAX_ORDER_SLOTS))
    return out


@dataclass(frozen=True)
class CourierState:
    """The courier model for one day: delivery minutes T and the ordering penalty pi, by city and hour.

    `penalty` is the hour-weighted average of pi, the factor every user-day in that city takes (plan 3.3).
    """

    minutes: np.ndarray       # (3, 24)
    penalty_hour: np.ndarray  # (3, 24)
    penalty: np.ndarray       # (3,)


def _courier_state(orders_ch):
    """Given expected orders by city and hour (before the penalty), return the day's courier state."""
    load = np.minimum(orders_ch / (2 * COURIERS_BY_HOUR), LOAD_CAP)
    minutes = BASE_MINUTES + MINUTES_PER_LOAD2 * load**2
    penalty_hour = np.exp(-DELAY_PER_MINUTE * np.maximum(0.0, minutes - DELAY_FREE_MINUTES))
    return CourierState(minutes, penalty_hour, penalty_hour @ HOUR_W)


def _state_from_multipliers(day, multiplier):
    """Courier state for a day, from each user's expected-order multiplier (1 for the baseline)."""
    full = _population()
    active = day >= 7 * full.signup_week
    city_orders = np.bincount(full.city, weights=full.rate * active * multiplier, minlength=3)
    return _courier_state(SEASON[day % 7] * HOUR_W[None, :] * city_orders[:, None])


@functools.lru_cache(maxsize=None)
def _baseline_state(day):
    """Courier state with every user at the baseline: the loads every other experiment shares (plan 3.3)."""
    return _state_from_multipliers(day, np.ones(N_USERS))


def _scenario_state(day, scenario):
    """Courier state when the loads come from the scenario's own arms (plan 3.3, loads_from = "scenario")."""
    d = np.array([day])
    multiplier = np.zeros(N_USERS)
    for k, arm in enumerate(scenario.arms):
        rows = scenario.assignment == k
        mult = arm.mult(d)[:, 0]
        if arm.lost is not None:
            mult = np.where(arm.lost(d)[:, 0], 0.0, mult)
        multiplier = np.where(rows, mult, multiplier)
    return _state_from_multipliers(day, multiplier)


# ---------------------------------------------------------------------------------------------------------------
# Arms, scenarios and the simulation
# ---------------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Arm:
    """One arm's potential outcomes, relative to the baseline.

    `mult(days)` returns an (n, len(days)) array: the multiplier on each user's expected orders. `basket` multiplies
    the cents of each order. `lost(days)`, if given, returns an (n, len(days)) bool array of user-days whose sessions
    are lost before they are logged (the new-checkout crash): no sessions, no orders. `start` is the first day the
    arm's effects apply: the order multiplier, the basket multiplier and the crash all switch on from that day, so
    history (days before `start`) is the same under every arm.
    """

    name: str
    mult: Callable
    basket: float = 1.0
    lost: Optional[Callable] = None
    start: int = 0

    def basket_on(self, days):
        """The basket multiplier on each day: `basket` from `start` on, 1 before (the baseline basket)."""
        return np.where(np.asarray(days) >= self.start, self.basket, 1.0)


@dataclass(frozen=True)
class Scenario:
    """A world in which every user is in one arm. `assignment` gives each full-population user's arm index.

    The loads (and so the penalty) come from this assignment, so arms can change each other's delivery times.
    """

    assignment: np.ndarray
    arms: tuple


@dataclass(frozen=True)
class DailyTable:
    """Per user-day outcomes, (n_users, n_days) arrays. `uidx` gives each row's user in the full population.

    `orders` are completed orders (placed minus cancelled); `placed` includes the cancelled ones. `cents` is the
    basket total of completed orders; `minutes` the delivery minutes of completed orders. `arm` labels each user
    when the table holds observed data (see `observe`).
    """

    days: np.ndarray
    uidx: np.ndarray
    placed: np.ndarray
    cancelled: np.ndarray
    orders: np.ndarray
    sessions: np.ndarray
    cents: np.ndarray
    minutes: np.ndarray
    hour: np.ndarray
    arm: Optional[np.ndarray] = None

    def take(self, rows):
        """Return the rows for the given users (by position in this table)."""
        arrays = {f: getattr(self, f)[rows] for f in ("uidx", "placed", "cancelled", "orders", "sessions",
                                                     "cents", "minutes", "hour")}
        arm = None if self.arm is None else self.arm[rows]
        return DailyTable(days=self.days, arm=arm, **arrays)


def _flat_arm(name, n, factor, basket=1.0):
    """An arm that multiplies every user's orders by `factor` on every day."""
    return _step_arm(name, np.full(n, float(factor)), start=0, basket=basket)


def _step_arm(name, factor, start=0, basket=1.0, lost_users=None):
    """An arm whose per-user multiplier applies from day `start`; `lost_users` marks users who lose sessions."""
    def mult(days):
        return np.where((days >= start)[None, :], factor[:, None], 1.0)

    def lost(days):
        return lost_users[:, None] & (days >= start)[None, :]

    return Arm(name, mult, basket, lost if lost_users is not None else None, start)


_TABLE_DTYPES = {
    "placed": np.int64, "cancelled": np.int64, "orders": np.int64, "sessions": np.int64,
    "cents": np.int64, "minutes": np.float64,
}


def simulate(users, days, arms=None, scenario=None):
    """Simulate the users over the given days, under each arm; return {arm name: DailyTable}.

    `days` are day numbers (0 is the first test day; negative days are history). With `arms` omitted there is one
    arm, "baseline". With `scenario`, the users must be the full population and the courier loads come from the
    scenario's assignment; without one, the loads are the shared baseline.

    Each day, a user's expected orders are r_i x season x arm multiplier x city penalty. Orders are the Poisson
    quantile of that day's shared uniform (common random numbers). Each order is cancelled with the binomial
    quantile of the user's delivery time at its hour, and its basket is the user's lognormal basket.
    """
    days = np.asarray(days, dtype=np.int64).ravel()
    n, n_days = len(users), len(days)
    if scenario is not None and n != N_USERS:
        raise ValueError("a scenario world is simulated on the full population")
    if arms is None:
        arms = (_flat_arm("baseline", n, 1.0),)
    mults = [arm.mult(days) for arm in arms]
    baskets = [arm.basket_on(days) for arm in arms]
    lost = [arm.lost(days) if arm.lost is not None else np.zeros((n, n_days), bool) for arm in arms]
    store = {arm.name: {k: np.zeros((n, n_days), dtype=dt) for k, dt in _TABLE_DTYPES.items()} for arm in arms}
    hour_store = np.zeros((n, n_days), dtype=np.int64)
    city = users.city
    rows = users.uidx
    for j, day in enumerate(days):
        d = int(day)
        state = _baseline_state(d) if scenario is None else _scenario_state(d, scenario)
        draws = _day_draws(d)
        active = d >= 7 * users.signup_week
        season = SEASON[d % 7]
        hour = np.minimum(np.searchsorted(HOUR_CDF, draws["u_hour"][rows], side="right"), 23)
        hour_store[:, j] = hour
        minutes_ud = state.minutes[city, hour]
        cancel_p = np.clip((minutes_ud - CANCEL_FREE_MINUTES) / CANCEL_RAMP_MINUTES, 0.0, CANCEL_CAP)
        slots = None
        for a, arm in enumerate(arms):
            lost_j = lost[a][:, j]
            lam = np.where(lost_j, 0.0, users.rate * season * active * mults[a][:, j] * state.penalty[city])
            placed = _poisson_quantile(draws["u_orders"][rows], lam)
            if placed.max(initial=0) > MAX_ORDER_SLOTS:
                raise ValueError(f"a user-day placed more than {MAX_ORDER_SLOTS} orders; raise MAX_ORDER_SLOTS")
            session_rate = np.where(lost_j, 0.0, SESSION_RATE * users.activity * season * active)
            browse = _poisson_quantile(draws["u_browse"][rows], session_rate)
            cancelled = sps.binom.ppf(draws["u_cancel"][rows], np.maximum(placed, 1), cancel_p)
            cancelled = np.clip(np.where(placed > 0, cancelled, 0), 0, placed).astype(np.int64)
            completed = placed - cancelled
            if slots is None:
                slots = _slot_raw(users, draws)
            values = np.maximum(BASKET_MIN, np.rint(slots * baskets[a][j])).astype(np.int64)
            cents = np.where(np.arange(MAX_ORDER_SLOTS)[None, :] < completed[:, None], values, 0).sum(axis=1)
            s = store[arm.name]
            s["placed"][:, j] = placed
            s["cancelled"][:, j] = cancelled
            s["orders"][:, j] = completed
            s["sessions"][:, j] = placed + browse
            s["cents"][:, j] = cents
            s["minutes"][:, j] = completed * minutes_ud
    return {
        arm.name: DailyTable(days=days, uidx=rows, hour=hour_store, **store[arm.name]) for arm in arms
    }


def _slot_raw(users, draws):
    """Each order slot's basket before rounding, in cents: exp(mu_i + sigma z), or the office tail."""
    z = draws["basket_z"][users.uidx]
    normal = np.exp(users.basket_mu[:, None] + BASKET_SIGMA * z)
    tail = draws["office_tail"][np.maximum(users.office_rank, 0)]
    office = OFFICE_BASKET * (1.0 + tail)
    return np.where(users.is_office[:, None], office, normal)


def observe(tables, labels):
    """Build the observed table: each user's row is taken from the arm they were assigned (`labels`)."""
    names = list(tables)
    index = {name: i for i, name in enumerate(names)}
    which = np.array([index[str(label)] for label in labels], dtype=np.int64)
    rows = np.arange(len(labels))
    first = tables[names[0]]
    picked = {}
    for f in ("placed", "cancelled", "orders", "sessions", "cents", "minutes", "hour"):
        stacked = np.stack([getattr(tables[k], f) for k in names])
        picked[f] = stacked[which, rows]
    return DailyTable(days=first.days, uidx=first.uidx, arm=np.asarray(labels), **picked)


# ---------------------------------------------------------------------------------------------------------------
# Experiments
# ---------------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class ExperimentSpec:
    """The fixed design of one planted experiment (plan 3.4 and 3.5)."""

    name: str
    arms: tuple
    shares: tuple
    population_size: int
    days: int
    hash_salt: str
    lapsed_users: int = 0
    scenario: bool = False


EXPERIMENTS = {
    "reorder-button": ExperimentSpec("reorder-button", ("control", "treatment"), (0.5, 0.5), 40_000, 14,
                                     "reorder-button"),
    "aa-split": ExperimentSpec("aa-split", ("control", "treatment"), (0.5, 0.5), 40_000, 14, "aa-split"),
    # Sized for a 5% MDE by chapter 4's formula; see the sizing test in tests/test_plans.py.
    "free-delivery-threshold": ExperimentSpec("free-delivery-threshold", ("control", "treatment"), (0.5, 0.5),
                                              50_000, 14, "free-delivery-threshold"),
    # 100,000 users, not 40,000: the crash removes about 4% of treatment's exposure, and the split check must show it.
    "new-checkout": ExperimentSpec("new-checkout", ("control", "treatment"), (0.5, 0.5), 100_000, 14,
                                   "new-checkout"),
    "session-split": ExperimentSpec("session-split", ("control", "treatment"), (0.5, 0.5), 40_000, 14,
                                    "session-split"),
    "three-variants": ExperimentSpec("three-variants", ("control", "banner_a", "banner_b"), (1 / 3, 1 / 3, 1 / 3),
                                     93_000, 14, "three-variants"),
    "home-feed": ExperimentSpec("home-feed", ("control", "treatment"), (0.5, 0.5), 40_000, 56, "home-feed",
                                lapsed_users=10_000),
    "delivery-discount": ExperimentSpec("delivery-discount", ("control", "treatment"), (0.5, 0.5), 40_000, 14,
                                        "delivery-discount", scenario=True),
    "substitution-model": ExperimentSpec("substitution-model", ("control", "treatment"), (0.5, 0.5), 40_000, 14,
                                         "substitution-model"),
}


def _quadrature():
    """Gauss-Hermite nodes and weights for E[f(Z)], Z standard normal."""
    x, w = np.polynomial.hermite.hermgauss(40)
    return np.sqrt(2.0) * x, w / np.sqrt(np.pi)


_Z_NODES, _Z_WEIGHTS = _quadrature()


def _cents_per_order(users, basket):
    """Each user's expected cents per order (exact over the lognormal, with the floor and rounding)."""
    raw = np.exp(users.basket_mu[:, None] + BASKET_SIGMA * _Z_NODES[None, :]) * basket
    normal = np.maximum(BASKET_MIN, np.rint(raw)) @ _Z_WEIGHTS
    office = OFFICE_BASKET * (1.0 + 1.0 / (OFFICE_TAIL_SHAPE - 1.0)) * basket  # Lomax mean 1 / (a - 1)
    return np.where(users.is_office, office, normal)


def _home_feed_arm(first):
    """The home-feed treatment: a curve in days since each user's first exposure (plan 3.4)."""
    def mult(days):
        t = (days[None, :] - first[:, None]).astype(float)
        tt = np.maximum(t, 0.0)
        effect = HOME_FEED_LONG_RUN * (1 - 2.0 ** (-tt / HOME_FEED_LEARN_HALF_LIFE)) \
            + HOME_FEED_NOVELTY * 2.0 ** (-tt / HOME_FEED_NOVELTY_HALF_LIFE)
        return np.where(t >= 0, 1.0 + effect, 1.0)

    return mult


def _stockout_trigger(users, days):
    """True for users with at least one stock-out in the test window, from the control arm's orders.

    Each order has a 10% stock-out chance, so a user-day with n orders has a stock-out when its uniform exceeds
    0.9^n. The trigger uses the control arm's placed orders, so both arms share it.
    """
    placed = simulate(users, days)["baseline"].placed
    events = np.zeros(placed.shape, dtype=bool)
    for j, day in enumerate(days):
        if day < 0:
            continue
        u = _day_draws(int(day))["u_stock"][users.uidx]
        events[:, j] = u > (1 - STOCKOUT_PER_ORDER) ** placed[:, j]
    return events.any(axis=1)


def _arms_for(name, users, days, first_exposure):
    """The potential-outcome arms of one experiment, for the given users (plan 3.4)."""
    spec = EXPERIMENTS[name]
    n = len(users)
    control, treatment = spec.arms[0], spec.arms[1]
    crash = (users.platform == 1) & (users.version == "4.12")
    if name in ("aa-split", "session-split"):
        return (_flat_arm(control, n, 1.0), _flat_arm(treatment, n, 1.0))
    if name == "reorder-button":
        return (_flat_arm(control, n, 1.0), _flat_arm(treatment, n, 1.05))
    if name == "free-delivery-threshold":
        return (_flat_arm(control, n, 1.0), _flat_arm(treatment, n, 1.04, basket=0.95))
    if name == "new-checkout":
        # Treatment users on Android 4.12 crash before exposure is logged: no sessions, no orders in the test.
        return (_flat_arm(control, n, 1.0),
                _step_arm(treatment, np.full(n, 1.02), lost_users=crash))
    if name == "three-variants":
        return (_flat_arm(control, n, 1.0), _flat_arm("banner_a", n, 1.06), _flat_arm("banner_b", n, 1.0))
    if name == "delivery-discount":
        return (_flat_arm(control, n, 1.0), _flat_arm(treatment, n, 1.08))
    if name == "home-feed":
        return (_flat_arm(control, n, 1.0), Arm(treatment, _home_feed_arm(first_exposure)))
    if name == "substitution-model":
        trig = _stockout_trigger(users, days)
        return (_flat_arm(control, n, 1.0), _step_arm(treatment, np.where(trig, 1.15, 1.0)))
    raise KeyError(name)


@functools.lru_cache(maxsize=1)
def _eligible_rows():
    """Rows of users with at least one session in the 28-day pre-period (the experiments' population, plan 3.4)."""
    sessions = simulate(make_users(), range(-PRE_DAYS, 0))["baseline"].sessions
    return np.flatnonzero(sessions.sum(axis=1) > 0)


@dataclass(frozen=True)
class Population:
    """An experiment's users, sorted by ID, with each user's first exposure day (home-feed only)."""

    experiment: str
    users: Users
    first_exposure: np.ndarray


@functools.lru_cache(maxsize=None)
def population(experiment):
    """Draw the experiment's population from the eligible users, on the experiment's own stream."""
    spec = EXPERIMENTS[experiment]
    rows = np.sort(stream(f"exp/{experiment}/population").choice(_eligible_rows(), size=spec.population_size,
                                                                replace=False))
    users = _population().take(rows)
    first = np.zeros(len(rows), dtype=np.int64)
    if spec.lapsed_users:
        # The lapsed users see the home screen for the first time on days 0 to 6 (plan 3.4).
        lapsed = np.sort(stream(f"exp/{experiment}/lapsed").choice(len(rows), size=spec.lapsed_users,
                                                                  replace=False))
        first[lapsed] = stream(f"exp/{experiment}/first-exposure").integers(0, 7, spec.lapsed_users)
    return Population(experiment, users, first)


@dataclass(frozen=True)
class Run:
    """One simulated experiment: its population, arms, and the tables under every arm.

    `tables` holds every arm's potential outcomes for the population; `observed` holds each user's assigned arm.
    """

    experiment: str
    population: Population
    labels: np.ndarray
    tables: dict
    observed: DailyTable
    days: np.ndarray


def run_experiment(name):
    """Simulate one planted experiment and return its Run.

    The window is the test (days 0 to the experiment's length - 1) with the 28-day pre-period before it, except
    for scenario worlds, which need only the test days.
    """
    spec = EXPERIMENTS[name]
    pop = population(name)
    days = np.arange(0, spec.days) if spec.scenario else np.arange(-PRE_DAYS, spec.days)
    labels = assign_arms(pop.users.ids, spec.hash_salt, spec.arms, spec.shares)
    if spec.scenario:
        full = make_users()
        arms = _arms_for(name, full, days, np.zeros(N_USERS, dtype=np.int64))
        assignment = np.zeros(N_USERS, dtype=np.int64)
        assignment[pop.users.uidx] = [spec.arms.index(label) for label in labels]
        tables = simulate(full, days, arms, Scenario(assignment, arms))
        tables = {k: t.take(pop.users.uidx) for k, t in tables.items()}
    else:
        arms = _arms_for(name, pop.users, days, pop.first_exposure)
        tables = simulate(pop.users, days, arms)
    return Run(name, pop, labels, tables, observe(tables, labels), days)


def global_worlds(name="delivery-discount"):
    """Mean completed orders per user over the test, in the all-treated and all-control worlds (plan 3.4).

    Returns the two means and the global relative effect (all treated over all control, minus one). Truth only.
    """
    spec = EXPERIMENTS[name]
    days = np.arange(0, spec.days)
    full = make_users()
    arms = _arms_for(name, full, days, np.zeros(N_USERS, dtype=np.int64))
    means = {}
    for label, arm_index in (("all_control", 0), ("all_treated", 1)):
        assignment = np.full(N_USERS, arm_index, dtype=np.int64)
        table = simulate(full, days, arms, Scenario(assignment, arms))[arms[arm_index].name]
        means[label] = float(table.orders.sum(axis=1).mean())
    return {**means, "relative": means["all_treated"] / means["all_control"] - 1.0}


def stockout_trigger(users, days):
    """The substitution-model trigger (plan 3.4), public for chapter 10: True for users with a test-window stock-out."""
    return _stockout_trigger(users, days)


def _expected(users, days, arm):
    """Per-user expected sums over `days` under one arm, from the baseline loads (truth only).

    Each order is completed with probability 1 - p, where p is the cancel probability at the user-day's hour;
    the hour is drawn from the hour profile, so the expectations average over hours. The probability of no order
    on a day is the mean over hours of exp(-expected orders x (1 - p)), since a Poisson thinned by a fixed p is
    Poisson.
    """
    base = [_baseline_state(int(d)) for d in days]
    penalty = np.stack([s.penalty for s in base], axis=1)            # (3, D)
    minutes = np.stack([s.minutes for s in base], axis=1)            # (3, D, 24)
    cancel_p = np.clip((minutes - CANCEL_FREE_MINUTES) / CANCEL_RAMP_MINUTES, 0.0, CANCEL_CAP)
    comp_share = ((1 - cancel_p) * HOUR_W).sum(axis=-1)              # (3, D)
    cancel_share = (cancel_p * HOUR_W).sum(axis=-1)
    minutes_share = ((1 - cancel_p) * minutes * HOUR_W).sum(axis=-1)
    mult = arm.mult(days)
    lost = arm.lost(days) if arm.lost is not None else np.zeros(mult.shape, bool)
    active = days[None, :] >= 7 * users.signup_week[:, None]
    season = SEASON[days % 7]
    lam = np.where(lost, 0.0, users.rate[:, None] * season[None, :] * active * mult * penalty[users.city])
    browse = np.where(lost, 0.0, SESSION_RATE * users.activity[:, None] * season[None, :] * active)
    p_none_day = np.exp(-lam[:, :, None] * (1 - cancel_p[users.city])) @ HOUR_W   # (n, D)
    return {
        "placed": lam.sum(axis=1),
        "completed": (lam * comp_share[users.city]).sum(axis=1),
        "cancelled": (lam * cancel_share[users.city]).sum(axis=1),
        "sessions": (lam + browse).sum(axis=1),
        "minutes": (lam * minutes_share[users.city]).sum(axis=1),
        "ordering": 1.0 - p_none_day.prod(axis=1),
        "cents_per_order": _cents_per_order(users, arm.basket),
    }


def _metric_value(sums, metric):
    """A population-level metric from per-user expected sums (ratio metrics use the ratio of expectations)."""
    if metric == "orders_per_user":
        return float(sums["completed"].mean())
    if metric == "users_ordering":
        return float(sums["ordering"].mean())
    if metric == "sessions_per_user":
        return float(sums["sessions"].mean())
    if metric == "basket_cents_per_order":
        return float((sums["completed"] * sums["cents_per_order"]).sum() / sums["completed"].sum())
    if metric == "delivery_minutes_per_order":
        return float(sums["minutes"].sum() / sums["completed"].sum())
    if metric == "cancellation_rate":
        return float(sums["cancelled"].sum() / sums["placed"].sum())
    if metric == "orders_per_session":
        return float(sums["completed"].sum() / sums["sessions"].sum())
    raise KeyError(metric)


def expected_means(experiment, metric, users=None, arm=None):
    """The control and arm values of a metric over the test: model expectations, not estimates.

    `users` defaults to the experiment's population, and must be a subset of it if given. `arm` defaults to the
    experiment's second arm. Returns (control, arm) as floats. This is the truth: only the lines that print the
    simulator's planted effect call it (plan 3.6).
    """
    spec = EXPERIMENTS[experiment]
    pop = population(experiment)
    if users is None:
        users, first = pop.users, pop.first_exposure
    else:
        rows = np.searchsorted(pop.users.uidx, users.uidx)
        first = pop.first_exposure[rows]
    arm = spec.arms[1] if arm is None else arm
    days = np.arange(spec.days)
    arms = {a.name: a for a in _arms_for(experiment, users, days, first)}
    control = _metric_value(_expected(users, days, arms[spec.arms[0]]), metric)
    treated = _metric_value(_expected(users, days, arms[arm]), metric)
    return control, treated


def expected_difference(experiment, metric, users=None, arm=None):
    """The planted true difference (arm minus control) of a metric, over the analysed users. Truth only."""
    control, treated = expected_means(experiment, metric, users, arm)
    return treated - control


def session_rows(table, rng):
    """One row per session of a DailyTable, for session-level analysis (chapter 5's wrong-unit check).

    Every order sits inside a session (plan 3.2), so a user-day's completed orders fall in a uniformly random subset
    of its sessions: the first `orders` sessions when they are ranked by independent uniforms from `rng`. Returns
    three arrays, one row per session, sorted by user row and then by day: the user's row in the table, the day
    index in the table, and 1 if the session holds one of that user-day's completed orders, else 0.
    """
    sessions = table.sessions.astype(np.int64)
    orders = table.orders.astype(np.int64)
    n, n_days = sessions.shape
    width = int(sessions.max())
    slot = np.arange(width)
    rows, days, flags = [], [], []
    for j in range(n_days):
        valid = slot[None, :] < sessions[:, j, None]
        keys = rng.random((n, width))
        keys[~valid] = np.inf
        rank = np.argsort(np.argsort(keys, axis=1), axis=1)
        got = valid & (rank < orders[:, j, None])
        i, s = np.nonzero(valid)
        rows.append(i)
        days.append(np.full(len(i), j, dtype=np.int64))
        flags.append(got[i, s].astype(np.int64))
    row, day, flag = np.concatenate(rows), np.concatenate(days), np.concatenate(flags)
    order = np.lexsort((day, row))
    return row[order], day[order], flag[order]


def stream_names():
    """Every stream name the simulator draws from, for the uniqueness test (plan 3.2)."""
    names = [f"world/users/{f}" for f in (
        "city", "platform", "version", "is_new", "signup_new", "signup_established", "office", "base_rate",
        "activity", "basket_location")]
    names += [f"world/daily/{f}/{d}" for d in range(-HISTORY_DAYS, 56)
              for f in _DAILY_UNIFORMS + ("basket_z", "office_tail")]
    names += [f"exp/{e}/{p}" for e in EXPERIMENTS for p in ("population", "lapsed", "first-exposure")]
    return names
