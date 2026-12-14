"""The Upworthy Research Archive, as the book reads it: each test's arms, their impressions, and the month a test
was first seen.

The book ships a derived table, examples/data/upworthy/packages.csv: one row per test arm, from the archive's
packages file (OSF jd64p, version of 3 May 2021). The file has no reliability column, so the flag the 2024 update
added is not in it.
"""
from pathlib import Path

import pandas as pd
from scipy import stats as sps

DATA = Path(__file__).resolve().parents[1] / "data"


def load_upworthy():
    """Return the archive's test arms: test ID, arm index, first-seen date, impressions, clicks, and month.

    `month` is the first-seen date's year and month ("2013-06"), the grouping that upworthy_srm_by_month uses.
    Rows are sorted by test ID, then arm index, so every listing built from them comes out in the same order.
    """
    df = pd.read_csv(DATA / "upworthy" / "packages.csv", dtype={"test_id": str})
    df["first_seen_date"] = pd.to_datetime(df["first_seen_date"])
    df["month"] = df["first_seen_date"].dt.strftime("%Y-%m")
    return df.sort_values(["test_id", "arm_index"]).reset_index(drop=True)


def _test_table(df):
    """One row per test: its month, its number of arms, its chi-square and p-value on impressions.

    The expected impressions of each arm are the test's total over its arms divided by the number of arms, so the
    split assumed is equal. The book assumes that split; the archive does not record it. `month` is the month
    arm 0 of the test was first seen.
    """
    grouped = df.groupby("test_id", sort=True)
    tests = pd.DataFrame({"month": grouped["month"].first(), "arms": grouped.size()})
    expected = df["test_id"].map(grouped["impressions"].sum() / grouped.size())
    terms = (df["impressions"] - expected) ** 2 / expected
    tests["chi2"] = terms.groupby(df["test_id"], sort=True).sum()
    tests["p"] = sps.chi2.sf(tests["chi2"], tests["arms"] - 1)
    return tests


def upworthy_srm_by_month(df, p_flag=0.001):
    """Return, for each first-seen month, the tests, the tests flagged at p < p_flag, and their share.

    A test is flagged when its impressions split unevenly across its arms, against the equal split assumed in
    _test_table, by more than chance allows at that level. Rows are sorted by month.
    """
    tests = _test_table(df)
    flagged = tests["p"] < p_flag
    by_month = pd.DataFrame({
        "tests": tests.groupby("month").size(),
        "flagged": flagged.groupby(tests["month"]).sum(),
    }).sort_index()
    by_month["share"] = by_month["flagged"] / by_month["tests"]
    return by_month.reset_index()
