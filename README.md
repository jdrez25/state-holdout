# How many states can change the winning model?

A six-leaf regression tree predicted county poor-health rates with **0.170 percentage points** less mean absolute error (MAE) than linear regression on 561 counties in 11 held-out jurisdictions. I took Kentucky’s 115 counties out of the score and kept every other prediction. Linear regression won by **0.137 points**. I didn’t refit either model.

Kentucky was the only single omission that reversed the ranking. How much would the answer change if the test covered every jurisdiction?

| Evaluation | Counties | Tree MAE | Linear MAE | Fewest omissions that reverse the ranking |
| --- | ---: | ---: | ---: | ---: |
| Planned holdout | 561 | 2.453 | 2.623 | 1 |
| Pooled leave-one-jurisdiction-out | 2,715 | 2.367 | 2.190 | 6 |

The second row uses 51 separate fits of each model. Each county gets one prediction from a fit that excluded its entire jurisdiction. Even the five omissions most favorable to the tree still leave linear regression ahead by 0.020 points. Omitting Colorado, Michigan, Minnesota, Missouri, Tennessee and Texas puts the tree ahead by 0.007.

## Run the comparison

The two CSVs contain the paired loss totals needed to check both rankings. The solver uses only the Python standard library. The county input tests also need the packages in [requirements.txt](requirements.txt).

```sh
python sensitivity.py holdout.csv --max-drop 2
python sensitivity.py leave_one_out.csv --max-drop 6
python -m unittest discover -v
```

The gap is tree mean absolute error minus linear mean absolute error. A negative value favors the tree. Each row of output gives the smallest and largest gaps possible after dropping exactly that many jurisdictions, plus the names that attain each endpoint.

| Omitted from the planned holdout | Smallest gap | Largest gap |
| ---: | ---: | ---: |
| 0 | −0.1700 | −0.1700 |
| 1 | −0.3080 (IA) | +0.1367 (KY) |
| 2 | −0.4411 (IA, IL) | +0.2184 (KS, KY) |

DC had the largest average advantage for the tree, 1.937 points, but contributes just one county equivalent. Removing DC leaves the tree ahead by 0.167. Kentucky’s smaller average advantage of 1.359 points applied to 115 counties. Each county carries equal weight.

These extremes measure sensitivity to the mix of counties. They give no odds for a future year or a new state.

## Why a sort works

For each group, record its observation count $n_i$ and the **sum** $d_i$ of paired loss differences. The CSV header is `group,count,delta`. Any two models evaluated on the same observations can use this format.

For a set of retained groups $S$, the pooled gap is

$$
r(S) = \frac{\sum_{i \in S} d_i}{\sum_{i \in S} n_i}.
$$

Sorting by group averages can fail because each omission changes the denominator. Instead, start at the gap $r$ of any feasible set. For the upper bound, keep the required number of groups with the largest values of $d_i - r n_i$.

- If their sum is positive, those groups have a larger pooled gap. Update $r$ and repeat.
- If the sum is zero, no feasible set can beat $r$. The current selection attains it.

The previous selection always has a residual sum of zero, so the maximum cannot be negative. Each update strictly improves the ratio and only finitely many selections exist. Sorting in ascending order gives the lower bound. This is a discrete use of [Dinkelbach's method](https://doi.org/10.1287/mnsc.13.7.492).

The solver uses exact fractions for the supplied decimals. The fitted error totals are rounded to eight decimal places before export. [The tests](test_sensitivity.py) compare both endpoints and their omitted groups against exhaustive search over all 2,047 nonempty subsets of the planned holdout, plus smaller randomized cases.

## Rebuild the paired errors

I extended my county health analysis from STAT/OIDD 4770 at Penn. The original analysis followed Professor Waterman's starter notebook for data loading and state summaries, and Module 08 and HW4 for the split and tree. The course dataset and notebook are excluded. With an authorized local copy of the input, run the following in a Python 3.12 environment.

```sh
python -m pip install -r requirements.txt
python reproduce.py /path/to/project_4770_7770.csv
diff holdout.csv rebuilt/holdout.csv
diff leave_one_out.csv rebuilt/leave_one_out.csv
```

The target is the percentage of residents in poor health. Both models use median household income and the percentages uninsured, physically inactive and rural. The linear model includes an intercept. The squared-error tree has at most six leaves and at least 60 training counties per leaf. The planned split holds out 20% of jurisdictions, rounded up, using seed 4770. DC counts as a jurisdiction. All omissions apply only to scoring after the predictions have been made.
