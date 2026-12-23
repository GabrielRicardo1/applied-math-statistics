# Testing the assumptions of linear regression

**English** · [Português](README.pt-BR.md)

Do the tests used to validate the assumptions of a linear regression measure what they claim to measure?

The course material fits a regression to explain the "property occupancy rate" and validates the model's assumptions with statistical tests: linearity, independence of the errors, constant variance, normality and absence of multicollinearity. In the material, the model passes almost all of them. Three of these tests depend on the row order and were applied to shuffled data; redone in a meaningful order, they reject linearity, independence and constant variance.

## Part 1: the course dataset

- The dataset is Boston Housing under other names. The target is the median home value, and the `consumo_medio_energia` column is the B variable, built from the proportion of Black residents in the neighborhood (scikit-learn removed the dataset for this reason). I kept the analysis, with the original names alongside.
- The tax "outliers" are 132 neighborhoods with the same tax (666) and the same highway access index (24), all from the same municipality, in rows 356 to 487. They alone produce the correlation between the two columns, which drops to 0.18 without them.

  ![Tax 666](figures/tax-666.png)

- The material's VIF was computed without a constant. In that calculation, access and tax give 16.9 and 66.9, and the largest value reaches 89.4 (pupils per teacher). With a constant, which is the same VIF as for the standardized variables, access and tax give 8.2 and 10.0. The VIF does not depend on scale; what changes when standardizing is the centering of the columns.
- Three tests depend on the row order and were applied after `train_test_split` had shuffled everything. Rainbow (which tests linearity, and which the material presents as a variance test) gave a p of 0.73 in the material; in random orders, anything between 0.20 and 0.87. Sorted by the distance to the center of the data, p = 0.0015, and adding the square of the rooms and the log of LSTAT fixes it (p = 0.37). Durbin-Watson goes from 2.01 on the residuals of the shuffled training set to 1.06 in the file's order, which is geographic: neighboring areas have similar errors. The figure uses the residuals of the model fitted on the 500 neighborhoods, and shuffling them gives 2.04.

  ![Durbin-Watson and the order](figures/durbin-watson-order.png)

- Breusch-Pagan rejects constant variance with a p of 8 × 10⁻⁷, and Goldfeld-Quandt also rejects when sorted by the predicted value. With robust standard errors (HC3), all seven variables remain significant, but the standard error of the number of rooms becomes 1.55 times larger.
- The target is censored at 50. In the neighborhoods at the ceiling, the recorded value is already 43% above what the model predicts, and the true value is higher still: the census recorded 50 for everything above 50.
- The test set was never used. On the test set, the material's final model (7 variables) has an R² of 0.716; with the curves, 0.782.

## Part 2: the same assumptions in the beta of 81 stocks

The regression of each stock on the Ibovespa (the beta) is the most used one in equities, and the diagnosis is the mirror image of the housing case: independence passes (Durbin-Watson with a median of 2.00), but normality never passes, ARCH flags time-varying variance in 89% of the stocks and rainbow rejects in 86%. The beta is still reasonable, but the standard error from `summary` is, at the median, half the size of the robust one (HC3 / OLS ratio of 2.04).

![Assumptions in stocks](figures/stock-assumptions.png)

## Files

| file | contents |
|---|---|
| [assumption-tests.ipynb](assumption-tests.ipynb) | each test from the material redone, plus the stocks part |
| [assumptions.py](assumptions.py) | VIF by hand (with and without a constant), Durbin-Watson, a battery of tests for an OLS model and reading coefficients in log |
| [test_assumptions.py](test_assumptions.py) | tests (VIF and Durbin-Watson against statsmodels, VIF without a constant equal to the material's, Breusch-Pagan on growing variance) |
| `data/` | the course dataset |

The stock prices come from the data folder of [project 6](../06-statistical-modeling/).

To open the notebook, use the environment described in the [main README](../../README.md#how-to-run); `python -m pytest` in this folder runs the tests.

Project 8 of the Applied Mathematics and Statistics course, Data Science Academy.
