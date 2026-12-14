"""Reading an experiment's committed files: plan.toml (for analysis) and truth.toml (for printing truths only).

Analysis code calls load_plan. Only the lines that print "true effect (simulator)" call load_truth; no analysis
function takes a truth as an argument (plan 3.6).
"""
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]  # the examples folder: examples/lib/plans.py -> examples


def _load(name, filename):
    path = ROOT / "experiments" / name / filename
    with path.open("rb") as handle:
        return tomllib.load(handle)


def load_plan(name):
    """Return the parsed examples/experiments/NAME/plan.toml as a dict."""
    return _load(name, "plan.toml")


def load_truth(name):
    """Return the parsed examples/experiments/NAME/truth.toml. Only for lines that print the simulator's truth."""
    return _load(name, "truth.toml")
