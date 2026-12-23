# Analysis of an A/B test

**English** · [Português](README.pt-BR.md)

Does a new page, with a call-to-action (CTA) button, convert better than the current one?

The course runs a chi-square test, a t test, Mann-Whitney and a logistic regression, ends up with three different p-values and concludes that "the hypothesis that the new page gets a higher conversion rate has a very low probability", recommending to keep the old page. I redid the analysis in the order in which an A/B test should be read.

## Is the data sound?

There are 294,460 visits. The 3,893 rows where the group and the page do not match all belong to users who appear twice, with one correct row and one swapped row: 1,998 saw both pages and 1,895 were recorded in both groups. The course deletes only the swapped row, as if the other one were the true one. I removed the whole user, which leaves 286,672 users, with no duplicates, split half and half (p of 0.84 for the 50/50 split).

## The difference and the interval

| | users | conversion |
|---|---|---|
| control (no CTA) | 143,391 | 11.873% |
| treatment (with CTA) | 143,281 | 12.018% |

The two-proportion z test, the chi-square test without correction and the logistic regression give the same p-value, 0.23. The course's different numbers came from the Yates correction in the chi-square test and from a t test and Mann-Whitney run on the unfiltered data. On top of that, Shapiro-Wilk on a 0/1 variable makes no sense, and the printed conclusion of the Mann-Whitney test used the t test's p-value.

The 95% interval of the difference goes from -0.09 to +0.38 percentage points. The p-value of 0.23 is the chance of seeing a difference this large if the two pages were the same, and it does not say how likely the new page is to be better; the observed difference actually favors the new page. The interval is wide because the sample is small for an effect of this size.

## Was the test large enough to answer?

![Interval and power](figures/interval-and-power.png)

With 143 thousand users per group, the test detects an effect from 0.34 percentage points (2.9% relative) with 80% probability. An effect the size of the observed one had only a 22% chance of showing up, and it would require 783 thousand users per group. For the decision: the interval goes up to +0.38 pp, and effects from 0.34 pp would have shown up with 80% probability. If the smallest gain that pays for the change is above that, the current page can stay; if smaller gains already pay for it, the test is not large enough to answer.

## Looking at the result every day

In this test, the cumulative p-value never went below 0.13. But simulating 4,000 A/A tests (two identical versions) with the same size and duration, looking every day and stopping at the first p < 0.05 gives a false positive in 27% of cases, against 5.5% when looking only at the end.

![Peeking](figures/peeking.png)

## Files

| file | contents |
|---|---|
| [ab-test.ipynb](ab-test.ipynb) | data integrity, interval, power and the peeking simulation |
| [ab.py](ab.py) | two-proportion z test with interval, sample size, minimum detectable effect, check of the group split and A/A simulation |
| [test_ab.py](test_ab.py) | tests (z test and interval against statsmodels and the chi-square test, sample size against `NormalIndPower`, false positive inflation) |
| `data/` | the course dataset |

To open the notebook, use the environment described in the [main README](../../README.md#how-to-run); `python -m pytest` in this folder runs the tests.

Project 10 of the Applied Mathematics and Statistics course, Data Science Academy.
