"""Rebuild the summary tables from a local copy of the Penn course file."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupShuffleSplit, LeaveOneGroupOut
from sklearn.tree import DecisionTreeRegressor


# State FIPS identifiers for the 50 states and D.C. in this study.
STATE_FIPS = {
    "AL": 1, "AK": 2, "AZ": 4, "AR": 5, "CA": 6, "CO": 8, "CT": 9, "DE": 10,
    "DC": 11, "FL": 12, "GA": 13, "HI": 15, "ID": 16, "IL": 17, "IN": 18,
    "IA": 19, "KS": 20, "KY": 21, "LA": 22, "ME": 23, "MD": 24, "MA": 25,
    "MI": 26, "MN": 27, "MS": 28, "MO": 29, "MT": 30, "NE": 31, "NV": 32,
    "NH": 33, "NJ": 34, "NM": 35, "NY": 36, "NC": 37, "ND": 38, "OH": 39,
    "OK": 40, "OR": 41, "PA": 42, "RI": 44, "SC": 45, "SD": 46, "TN": 47,
    "TX": 48, "UT": 49, "VT": 50, "VA": 51, "WA": 53, "WV": 54, "WI": 55,
    "WY": 56,
}


def load_counties(path):
    data = pd.read_csv(path)
    state = data["State.Abbreviation"]
    fips = data["Five-digit.FIPS.Code"].astype(str).str.zfill(5)
    expected = (data["State.FIPS.Code"].astype(str).str.zfill(2)
                + data["County.FIPS.Code"].astype(str).str.zfill(3))
    five_digits = fips.str.fullmatch(r"[0-9]{5}", na=False)
    if not five_digits.all() or not fips.is_unique or not fips.equals(expected):
        raise ValueError("invalid county identifiers")
    if not state.map(STATE_FIPS).eq(data["State.FIPS.Code"]).all():
        raise ValueError("state abbreviation disagrees with state FIPS code")
    if state.isna().any() or state.nunique() != 51 or len(data) != 2715:
        raise ValueError("expected 2,715 counties in 51 jurisdictions")

    x = data[["Median.Household.Income", "Uninsured", "Physical.Inactivity", "Percent.Rural"]]
    x = x.to_numpy() * [0.001, 100, 100, 100]
    y = data["Poor.Health"].to_numpy() * 100
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError("missing or non-finite predictors or outcomes")
    return x, y, state.to_numpy()


def score(x, y, state, split):
    """Every error in a row comes from the same held-out county."""
    train, test = split
    if np.intersect1d(state[train], state[test]).size:
        raise ValueError("training and test jurisdictions overlap")
    tree = DecisionTreeRegressor(max_leaf_nodes=6, min_samples_leaf=60, random_state=4770)
    linear = LinearRegression()
    tree.fit(x[train], y[train])
    linear.fit(x[train], y[train])
    return pd.DataFrame({
        "group": state[test],
        "tree": abs(tree.predict(x[test]) - y[test]),
        "linear": abs(linear.predict(x[test]) - y[test]),
    }, index=test)


def summarize(errors, path):
    delta = errors.tree - errors.linear
    totals = delta.groupby(errors.group).agg(["size", "sum"])
    totals.columns = ["count", "delta"]
    totals.to_csv(path, float_format="%.8f", lineterminator="\n")
    print(f"{path.name}  n={len(errors)}  tree={errors.tree.mean():.4f}  "
          f"linear={errors.linear.mean():.4f}  gap={delta.mean():+.4f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--out", type=Path, default=Path("rebuilt"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    x, y, state = load_counties(args.source)
    plan = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=4770)
    holdout = score(x, y, state, next(plan.split(x, groups=state)))
    if len(holdout) != 561 or holdout.group.nunique() != 11:
        raise ValueError("the planned split should hold out 561 counties in 11 jurisdictions")
    summarize(holdout, args.out / "holdout.csv")

    folds = LeaveOneGroupOut().split(x, groups=state)
    pooled = pd.concat([score(x, y, state, split) for split in folds], verify_integrity=True)
    if len(pooled) != len(y):
        raise ValueError("each county must be tested exactly once")
    summarize(pooled, args.out / "leave_one_out.csv")


if __name__ == "__main__":
    main()
