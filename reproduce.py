"""Rebuild the summary tables from a local copy of the Penn course file."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupShuffleSplit, LeaveOneGroupOut
from sklearn.tree import DecisionTreeRegressor


def load_counties(path):
    data = pd.read_csv(path)
    state = data["State.Abbreviation"]
    fips = data["Five-digit.FIPS.Code"].astype(str).str.zfill(5)
    expected = (data["State.FIPS.Code"].astype(str).str.zfill(2)
                + data["County.FIPS.Code"].astype(str).str.zfill(3))
    if not fips.is_unique or not fips.equals(expected):
        raise ValueError("invalid county identifiers")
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
