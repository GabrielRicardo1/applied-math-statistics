# Categorical variables and their impact on modeling

**English** · [Português](README.pt-BR.md)

How much does the way categories are turned into numbers (one-hot, ordinal encoding or target encoding) change a model's result?

The encoders are written by hand in [encoders.py](encoders.py) and checked against scikit-learn in the tests.

## Part 1: the course dataset

Frequency and contingency tables with a chi-square test and Cramér's V, and a linear regression with the two strategies from the course material. What I found:

- The material stores `mean_squared_error` in a variable called `rmse` and reports 26.0 as the RMSE; the RMSE is 5.1.
- The material's comparison uses an 80-row test set (R² of 0.4218 against 0.4162). Over 20 repetitions of 5-fold cross-validation (100 splits), the mean difference is -0.0001: noise.
- The numeric columns went through `StandardScaler`, so "1.58 per unit" is 1.58 per standard deviation, or 0.58 per unit.
- `OrdinalEncoder()` without an order uses alphabetical order. In Portuguese, Bom, Medio, Ruim happens to match the scale by luck.
- The dataset is *Carseats* (*An Introduction to Statistical Learning*) with the columns renamed; the counts and summaries match exactly. The "delivery cost" is the advertising budget, almost always zero outside the US, which explains why `cliente_local` alone gives an R² of 0.46 against 0.48 for the full model.

With the original target, sales, the encoding starts to matter. With the alphabetical order of the original English dataset (Bad, Good, Medium), the R² drops from 0.39 to 0.11:

![Order of the ordinal encoding](figures/ordinal-order.png)

## Part 2: real credit categories

The *German Credit* dataset from Project 2, with 13 categorical variables, in a logistic regression evaluated over 10 repetitions of 5-fold cross-validation (50 splits). Category names do not always follow the order of risk: applicants with no checking account have the lowest default rate in the data, and the "critical" credit history has fewer defaults than "all paid".

![Default rate by category](figures/default-rate-by-category.png)

| encoding | AUC |
|---|---|
| ordinal, with a deliberate order | 0.790 |
| one-hot | 0.783 |
| target encoding | 0.775 |
| alphabetical ordinal | 0.750 |

To test a high-cardinality variable, I added a synthetic column: a "branch" drawn at random from 300 codes, unrelated to default.

- One-hot creates almost 300 columns, memorizes the noise and drops to 0.673.
- Target encoding with cross-fitting (each row gets the mean computed on the other folds) ignores the column: 0.772.
- Target encoding computed on the whole dataset before the train/test split reaches 0.890 with that column. With 3 applications per branch, each branch's mean carries the target of its own rows.

![Encodings on the credit data](figures/credit-encodings.png)

## Files

| file | contents |
|---|---|
| [categorical-variables.ipynb](categorical-variables.ipynb) | the course dataset and the credit part, cell by cell |
| [encoders.py](encoders.py) | one-hot, ordinal, target encoding with cross-fitting and Cramér's V |
| [test_encoders.py](test_encoders.py) | tests (comparison with sklearn, unseen category, leakage, smoothing) |
| `data/course_sales.csv` | the course dataset |

The credit dataset is the same as in Project 2, read from `../02-neural-network-from-scratch/data/`.

To open the notebook, use the environment described in the [main README](../../README.md#how-to-run); `python -m pytest` in this folder runs the tests.

Project 5 of the Applied Mathematics and Statistics course, Data Science Academy.
