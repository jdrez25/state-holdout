"""Bounds on a paired loss gap after omitting a fixed number of groups."""

import argparse
import csv
from dataclasses import dataclass
from fractions import Fraction


@dataclass(frozen=True)
class Group:
    name: str
    count: int
    delta: Fraction  # Total loss for model A minus total loss for model B.

    def __post_init__(self):
        if not self.name.strip():
            raise ValueError("group names cannot be blank")
        if type(self.count) is not int or self.count < 1:
            raise ValueError("counts must be positive integers")
        if not isinstance(self.delta, Fraction):
            raise TypeError("use Fraction for loss totals to preserve exact comparisons")


@dataclass(frozen=True)
class Result:
    gap: Fraction
    omitted: tuple[str, ...]


def load_groups(path):
    with open(path, newline="", encoding="utf-8") as source:
        rows = csv.reader(source)
        if next(rows, None) != ["group", "count", "delta"]:
            raise ValueError("expected the header group,count,delta")
        return [Group(name.strip(), int(count), Fraction(delta)) for name, count, delta in rows]


def _endpoint(groups, keep, maximize):
    # Start with a feasible ratio. Each update improves it or proves optimality.
    chosen = groups[:keep]
    while True:
        gap = sum(g.delta for g in chosen) / sum(g.count for g in chosen)
        ranked = sorted(groups, key=lambda g: g.delta - gap * g.count, reverse=maximize)
        chosen = ranked[:keep]
        if sum(g.delta - gap * g.count for g in chosen) == 0:
            return Result(gap, tuple(sorted(g.name for g in ranked[keep:])))


def bounds(groups, drop):
    """Return the smallest and largest pooled gap and one witness for each."""
    groups = sorted(groups, key=lambda g: g.name)
    if type(drop) is not int or not 0 <= drop < len(groups):
        raise ValueError("drop must leave at least one group")
    if len({g.name for g in groups}) != len(groups):
        raise ValueError("group names must be unique")

    keep = len(groups) - drop
    return _endpoint(groups, keep, False), _endpoint(groups, keep, True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", help="group,count,delta with summed loss differences")
    parser.add_argument("--max-drop", type=int, help="default: all but one group")
    args = parser.parse_args()
    try:
        groups = load_groups(args.csv)
        limit = len(groups) - 1 if args.max_drop is None else args.max_drop
        if not 0 <= limit < len(groups):
            parser.error("max-drop must be nonnegative and leave at least one group")
        print("drop       min       max    omitted at min / omitted at max")
        for k in range(limit + 1):
            low, high = bounds(groups, k)
            names = " / ".join(",".join(r.omitted) or "-" for r in (low, high))
            print(f"{k:4d} {float(low.gap):+9.4f} {float(high.gap):+9.4f}    {names}")
    except (ValueError, ZeroDivisionError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
