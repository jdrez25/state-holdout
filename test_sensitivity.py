from fractions import Fraction
from importlib.util import find_spec
from io import StringIO
from itertools import combinations
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
import unittest

from sensitivity import Group, bounds, load_groups

ROOT = Path(__file__).parent


def gap_after(groups, omitted):
    kept = [g for g in groups if g.name not in omitted]
    return sum(g.delta for g in kept) / sum(g.count for g in kept)


@unittest.skipUnless(all(find_spec(pkg) for pkg in ("sklearn", "numpy", "pandas")),
                     "county reconstruction dependencies unavailable")
class TestCountyInputs(unittest.TestCase):
    header = "State.Abbreviation,State.FIPS.Code,County.FIPS.Code,Five-digit.FIPS.Code"

    def test_swapped_state_labels(self):
        from reproduce import load_counties

        # Preserve the county IDs and the total for each state while swapping labels.
        data = StringIO(self.header + "\nKY,1,1,1001\nAL,21,1,21001\n")
        with self.assertRaisesRegex(ValueError, "abbreviation"):
            load_counties(data)

    def test_extra_county_digit(self):
        from reproduce import load_counties

        # The parts agree with each other, but the full code has six digits.
        data = StringIO(self.header + "\nKY,21,1000,211000\n")
        with self.assertRaisesRegex(ValueError, "county identifiers"):
            load_counties(data)


class TestBounds(unittest.TestCase):
    def check_all_subsets(self, groups):
        names = [g.name for g in groups]
        for k in range(len(groups)):
            gaps = [gap_after(groups, subset) for subset in combinations(names, k)]
            low, high = bounds(groups, k)
            self.assertEqual((low.gap, high.gap), (min(gaps), max(gaps)))
            for result in (low, high):
                self.assertEqual(len(set(result.omitted)), k)
                self.assertEqual(gap_after(groups, result.omitted), result.gap)

    def test_all_2047_nonempty_holdout_subsets(self):
        groups = load_groups(ROOT / "holdout.csv")
        self.assertEqual(len(groups), 11)
        self.assertEqual(sum(g.count for g in groups), 561)
        self.check_all_subsets(groups)
        flips = [g.name for g in groups if gap_after(groups, [g.name]) > 0]
        self.assertEqual(flips, ["KY"])

    def test_published_loss_gaps(self):
        holdout = load_groups(ROOT / "holdout.csv")
        pooled = load_groups(ROOT / "leave_one_out.csv")
        # The subset search and solver share these inputs. Check the original
        # summed differences before comparing the two algorithms.
        self.assertEqual(sum(g.delta for g in holdout), Fraction("-95.34501404"))
        self.assertEqual(sum(g.delta for g in pooled), Fraction("480.08876700"))
        sizes = {g.name: g.count for g in pooled}
        for group in holdout:
            self.assertEqual(group.count, sizes[group.name], group.name)

        for k, expected in enumerate([(-0.1700, -0.1700), (-0.3080, 0.1367), (-0.4411, 0.2184)]):
            low, high = bounds(holdout, k)
            self.assertAlmostEqual(float(low.gap), expected[0], places=4)
            self.assertAlmostEqual(float(high.gap), expected[1], places=4)
        self.assertAlmostEqual(float(bounds(pooled, 5)[0].gap), 0.020, places=3)
        self.assertAlmostEqual(float(bounds(pooled, 6)[0].gap), -0.007, places=3)

    def test_unequal_group_sizes(self):
        rng = Random(4770)
        for size in range(1, 9):
            for _ in range(8):
                groups = [Group(str(i), rng.randint(1, 500), Fraction(rng.randint(-50, 50), 7))
                          for i in range(size)]
                self.check_all_subsets(groups)

    def test_ties_do_not_depend_on_input_order(self):
        groups = [Group("B", 10, Fraction(2)), Group("A", 5, Fraction(1)),
                  Group("C", 25, Fraction(5))]
        self.assertEqual(bounds(groups, 1), bounds(reversed(groups), 1))
        low, high = bounds(groups, 1)
        self.assertEqual(low.gap, Fraction(1, 5))
        self.assertEqual(low, high)

    def test_six_omissions_needed_to_flip_pooled_ranking(self):
        groups = load_groups(ROOT / "leave_one_out.csv")
        self.assertEqual(len(groups), 51)
        self.assertEqual(sum(g.count for g in groups), 2715)
        # Only the sign matters here. A positive denominator leaves it unchanged.
        totals = sorted((g.delta for g in groups), reverse=True)
        self.assertGreater(sum(totals[5:]), 0)
        self.assertLess(sum(totals[6:]), 0)
        for k in range(6):
            self.assertGreater(bounds(groups, k)[0].gap, 0)
        low, high = bounds(groups, 6)
        self.assertLess(low.gap, 0)
        self.assertEqual(low.omitted, ("CO", "MI", "MN", "MO", "TN", "TX"))
        self.assertEqual(gap_after(groups, high.omitted), high.gap)

    def test_decimal_resolution(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "close.csv"
            path.write_text("group,count,delta\nA,1,1\nB,1,1.00000000000000001\n")
            low, high = bounds(load_groups(path), 1)
            self.assertEqual(high.gap - low.gap, Fraction(1, 10**17))

    def test_invalid_groups(self):
        group = Group("A", 1, Fraction(0))
        for groups, k in [([], 0), ([group], -1), ([group], 1), ([group, group], 0)]:
            with self.assertRaises(ValueError):
                bounds(groups, k)
        with self.assertRaises(ValueError):
            Group("A", 0, Fraction(0))
        with self.assertRaises(TypeError):
            Group("B", 1, 0.1)


if __name__ == "__main__":
    unittest.main()
