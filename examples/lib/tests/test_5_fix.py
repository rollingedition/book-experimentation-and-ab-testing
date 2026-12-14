"""Chapter 5's fix-pass helpers: the per-session z-test and the orders-per-session truth, on small inputs."""
import lib  # noqa: F401
import numpy as np
from scipy import stats as sps

from lib import metrics, world


def test_session_test_matches_the_z_test_by_hand():
    orders = np.array([3.0, 0.0, 2.0, 5.0, 1.0, 4.0])
    sessions = np.array([10.0, 12.0, 8.0, 9.0, 11.0, 7.0])
    control = np.array([True, True, True, False, False, False])
    treated = ~control
    p, se = metrics.session_test(orders, sessions, control, treated)

    n_c, n_t = sessions[control].sum(), sessions[treated].sum()
    p_c, p_t = orders[control].sum() / n_c, orders[treated].sum() / n_t
    var_c = p_c * (1 - p_c) * n_c / (n_c - 1)
    var_t = p_t * (1 - p_t) * n_t / (n_t - 1)
    expected_se = np.sqrt(var_c / n_c + var_t / n_t)
    assert abs(se - expected_se) < 1e-12
    assert abs(p - 2 * sps.norm.sf(abs((p_t - p_c) / expected_se))) < 1e-12


def test_session_test_is_symmetric_in_sign_of_the_difference():
    orders = np.array([1.0, 2.0, 0.0, 6.0])
    sessions = np.array([4.0, 4.0, 4.0, 4.0])
    control = np.array([True, True, False, False])
    p_forward, se_forward = metrics.session_test(orders, sessions, control, ~control)
    p_back, se_back = metrics.session_test(orders, sessions, ~control, control)
    assert abs(p_forward - p_back) < 1e-12 and abs(se_forward - se_back) < 1e-12


def test_orders_per_session_truth_is_completed_over_sessions():
    sums = {"completed": np.array([2.0, 3.0]), "sessions": np.array([4.0, 6.0]), "placed": np.array([2.0, 3.0])}
    assert world._metric_value(sums, "orders_per_session") == 5.0 / 10.0
    assert world._metric_value(sums, "orders_per_user") == 2.5  # an existing case is unchanged
