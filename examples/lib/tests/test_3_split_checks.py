"""Chapter 3's additions: the SRM chi-square against scipy, the layer salt, and the Upworthy archive's monthly counts."""
import lib  # noqa: F401
import numpy as np
import pytest
from scipy import stats as sps

from lib import archives, assign


@pytest.mark.parametrize("counts, shares", [
    ([19_912, 20_088], [0.5, 0.5]),
    ([368, 39_439], [0.01, 0.99]),
    ([1_000, 2_000, 3_000], [1 / 3, 1 / 3, 1 / 3]),
])
def test_srm_chi_square_matches_scipy(counts, shares):
    """The statistic and p-value agree with scipy's chisquare when the expected counts are passed explicitly."""
    chi2, p = assign.srm_chi_square(counts, shares)
    total = sum(counts)
    stat, p_scipy = sps.chisquare(counts, f_exp=[total * s for s in shares])
    assert chi2 == pytest.approx(stat, rel=1e-9)
    assert p == pytest.approx(p_scipy, rel=1e-6)


def test_srm_chi_square_is_zero_for_the_planned_split():
    """A split exactly as planned has chi-square 0 and p 1."""
    assert assign.srm_chi_square([50, 50], [0.5, 0.5]) == (0.0, 1.0)


def test_srm_chi_square_rejects_mismatched_lengths():
    with pytest.raises(ValueError):
        assign.srm_chi_square([1, 2], [0.5, 0.3, 0.2])


def test_layer_salt_is_shared_within_a_layer_and_differs_across_layers():
    """Experiments in one layer hash with one salt, so they split the same buckets; another layer's salt differs."""
    assert assign.layer_salt("ranking", "three-variants") == assign.layer_salt("ranking", "reorder-button")
    assert assign.layer_salt("ranking", "three-variants") != assign.layer_salt("pricing", "three-variants")


def test_layer_ranges_are_disjoint_ordered_and_sized_by_share():
    """Each experiment in a layer gets its own contiguous, ordered range of buckets, sized by its share."""
    ranges = assign.layer_ranges([0.25, 0.25, 0.1])
    assert ranges == [(0, 2_500), (2_500, 5_000), (5_000, 6_000)]
    for (_, stop), (start, _) in zip(ranges, ranges[1:]):
        assert stop == start
    with pytest.raises(ValueError):
        assign.layer_ranges([0.6, 0.5])


def test_layer_salt_needs_a_layer_and_an_experiment():
    with pytest.raises(ValueError):
        assign.layer_salt("", "three-variants")


def test_upworthy_archive_has_4873_tests_in_22666_rows():
    """The shipped table holds the archive's tests as the book reads them: one row per test arm."""
    df = archives.load_upworthy()
    assert len(df) == 22_666
    assert df["test_id"].nunique() == 4_873
    assert list(df.columns) == ["test_id", "arm_index", "first_seen_date", "impressions", "clicks", "month"]
    assert df.equals(df.sort_values(["test_id", "arm_index"]).reset_index(drop=True))


def test_upworthy_monthly_counts_sum_to_the_archive_total():
    """Every test appears in one month, and the flagged total is the 753 of the book's count."""
    by_month = archives.upworthy_srm_by_month(archives.load_upworthy())
    assert int(by_month["tests"].sum()) == 4_873
    assert int(by_month["flagged"].sum()) == 753
    assert np.allclose(by_month["share"], by_month["flagged"] / by_month["tests"])
