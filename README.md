# Applied Mathematics and Statistics for Data Science, Machine Learning and AI

**English** · [Português](README.pt-BR.md)

[![testes](https://github.com/GabrielRicardo1/applied-math-statistics/actions/workflows/testes.yml/badge.svg)](https://github.com/GabrielRicardo1/applied-math-statistics/actions/workflows/testes.yml)

Exercises, notes and projects from the course of the same name, one of the six in the Data Scientist 4.0 program (Formação Cientista de Dados 4.0) at Data Science Academy. Everything is in Python. The core algorithms are written with NumPy (PyTorch in project 4) and checked against scikit-learn, statsmodels and PyTorch itself.

Each project follows the course lessons and has automated tests (67 in total, running on GitHub Actions). In eight of them the technique is also applied to real data: the German Credit dataset in projects 2 and 5 and, in projects 3, 4, 6, 7, 8 and 9, Brazilian public data from Tesouro Direto, B3 and the Central Bank. The errors I found in the course material are summarized [further below](#issues-found-in-the-course-material) and documented in the notebooks.

## Projects

| # | Project | What came out of it | Math |
|---|---|---|---|
| 1 | [Movie recommendation](projects/01-movie-recommendation) | Cosine similarity recommendations over 4,800 TMDB movies: 69.4% of the recommendations share a genre with the source movie, against 50% for a random draw. Euclidean distance falls below the random draw, and the original code, with an index bug, scores 62.8%. | vectors, norm, cosine similarity |
| 2 | [Neural network from scratch](projects/02-neural-network-from-scratch) | A NumPy neuron with the same weights as scikit-learn, applied to 1,000 credit applications. With the threshold taken from the bank's cost matrix (1/6), the cost falls 30% compared with a 0.5 threshold. | matrix product, chain rule, gradient descent |
| 3 | [PCA with eigenvectors](projects/03-pca-eigenvectors) | On the Treasury fixed-rate yield curve, from 2007 to 2026, level and slope explain 96% of the daily variation. In the course dataset, which turns out to be lung cancer cell lines, the 1st component orders the samples by cancer type without seeing the labels. | covariance, eigenvalues and eigenvectors, SVD |
| 4 | [Transformer for time series](projects/04-transformer-time-series) | On BOVA11 daily volatility, a 17 thousand parameter Transformer ties with the 4-coefficient HAR model. On the course series, a 51-coefficient linear regression reaches the noise floor, and the 275 thousand parameter Transformer ties with repeating the last value. | attention, dot product, softmax, positional encoding |
| 5 | [Categorical variables](projects/05-categorical-variables) | On credit data, a purely random column with target encoding computed before the split takes AUC from 0.77 to 0.89; with cross-fitting, the model ignores the column. In the course dataset, the difference between one-hot and ordinal encoding is noise. | one-hot, ordinal and target encoding, chi-square |
| 6 | [Statistical modeling](projects/06-statistical-modeling) | Sensitivity of 81 stocks to the dollar with the Ibovespa held constant: Suzano and Klabin rise about 1% and 0.8% for each 1% weekly rise in the dollar. In the life expectancy dataset, the standard error clustered by country comes out 2.4 to 3.1 times larger than the ordinary one. | linear regression, VIF, clustered standard error, fixed effects |
| 7 | [Continuous distributions](projects/07-continuous-distributions) | On the Ibovespa, from 2014 to 2026, the normal predicts 8.6 days beyond 3 standard deviations and there were 33; Student's t follows the tail much better. In the course examples, the chance of at least one incident in the next hour is 95% (the material computed the chance of none, 4.98%). | density, integral, uniform, exponential, normal, Student's t |
| 8 | [Assumption tests](projects/08-assumption-tests) | For the beta of 81 stocks, the ordinary standard error comes out half the size of the robust one (HC3). In the course dataset, the tests redone in a meaningful order reject linearity, independence and constant variance; the material applied them to shuffled data. | VIF, rainbow, Durbin-Watson, Breusch-Pagan, robust standard error |
| 9 | [Nonparametric regression](projects/09-nonparametric-regression) | Hand-written LOWESS, identical to statsmodels. On BOVA11, the expected volatility for the next day is 13.2% after a flat day, 17.8% after a 3% rise and 19.5% after a 3% fall, a lopsided V that a straight line cannot capture. | LOWESS, cross-validation, Kolmogorov-Smirnov, Lilliefors |
| 10 | [A/B test](projects/10-ab-test) | With 286 thousand users, the 95% interval for the conversion difference goes from -0.09 to +0.38 pp, and the test only had an 80% chance of detecting effects of 0.34 pp or more. In 4,000 simulated A/A tests, checking the result every day raises the false positive rate from 5.5% to 27%. | two-proportion test, confidence interval, power, sequential testing |

![Yield curve](projects/03-pca-eigenvectors/figures/curve-components.png)

Loadings of the first three components of the fixed-rate curve at each maturity, 2007 to 2026 ([project 3](projects/03-pca-eigenvectors)).

![Dollar sensitivity](projects/06-statistical-modeling/figures/dollar-sensitivity.png)

Sensitivity to the dollar with the Ibovespa held constant, by stock and by sector, in weekly returns ([project 6](projects/06-statistical-modeling)).

![Ibovespa tails](projects/07-continuous-distributions/figures/ibovespa-tails.png)

Ibovespa daily returns on a log scale, with the fitted normal and Student's t ([project 7](projects/07-continuous-distributions)).

## Issues found in the course material

- Project 1: datasets joined by title, stemming before stop word removal, and the index used as a position, which made 45% of the movies receive another movie's recommendations.
- Project 2: a learning rate and number of iterations that stop training before it converges; a label array that contradicts the train/test split.
- Project 3: the "student quiz" is lung cancer cell lines; `eig` used on a symmetric matrix; the 96% in 10 components depends on not standardizing.
- Project 4: no baseline to compare the Transformer against; the forecasting function ignored the model it received and started from the wrong window.
- Project 5: MSE presented as RMSE; strategies compared on an 80-row test set; standardized coefficients read per unit.
- Project 6: counts described as rates per thousand; an IQR filter that removes 30% of the data; a scale warning read as multicollinearity; standard errors not clustered by country.
- Project 7: density read as probability; a mean time of 17.4 minutes instead of 20; the complement swapped in the incident calculation.
- Project 8: Boston Housing under other names; VIF without a constant; rainbow, Durbin-Watson and Goldfeld-Quandt on shuffled data; a test set that is never used.
- Project 9: the "sentiment analysis" is a sine wave generated in the notebook; KS with parameters estimated from the sample itself; `np.interp` used to extrapolate.
- Project 10: only the swapped row is deleted, not the user; Yates correction and unfiltered data produce three p-values; the p-value is read as the probability that the new page is better.

## Exercises

| chapter | topic |
|---|---|
| [ch03-formulas-in-code](exercises/ch03-formulas-in-code) | formulas turned into code: area, temperature, equations, mean, factorial, Fibonacci, compound interest |
| [ch04-functions-and-plots](exercises/ch04-functions-and-plots) | linear, quadratic, sine, exponential and logarithmic functions with plots |
| [ch08-distance-between-vectors](exercises/ch08-distance-between-vectors) | Euclidean distance, validation, N dimensions, distance from each row of a matrix |
| [ch10-matrix-operations](exercises/ch10-matrix-operations) | addition, product, transpose, trace and Laplace determinant, with and without NumPy |
| [ch10-determinant-and-inverse](exercises/ch10-determinant-and-inverse) | determinant, 2x2 inverse by hand, singular matrix, condition number |
| [ch18-probability-distributions](exercises/ch18-probability-distributions) | uniform, binomial, Poisson, geometric and negative binomial, with formula, scipy and simulation |

## Notes

| notebook | topic |
|---|---|
| [linear-algebra-with-numpy](notes/linear-algebra-with-numpy.ipynb) | Lab 5: tensors, shapes, matrix product, norms, determinant, inverse, linear systems, eigenvalues and PCA |
| [calculus-and-derivatives](notes/calculus-and-derivatives.ipynb) | Lab 6: limits, derivatives, chain rule, gradient of a neuron and gradient descent |
| [discrete-distributions](notes/discrete-distributions.ipynb) | Lab 7: the six discrete distributions checked by formula, scipy and simulation, and the overdispersion in the Ibovespa's large-move days |
| [nonparametric-tests](notes/nonparametric-tests.ipynb) | Wilcoxon, Mann-Whitney, Kruskal-Wallis, Dunn and Spearman: what each one tests, power against the t test under fat tails, and the Pearson of 0.28 between absolute Ibovespa moves on consecutive days, which comes almost entirely from 47 trading sessions of the 2020 crisis |

## How to run

```
python -m venv .venv
.venv\Scripts\activate           # Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt
python -m pytest projects        # project tests
jupyter lab
```

To reproduce the notebooks with the same package versions they were run with, install with `pip install -r requirements.txt -c constraints.txt`; the CI keeps using the latest versions.

The 67 tests run on GitHub Actions on every push.

## License

Code under the MIT license. Third-party data follows the licenses of the cited sources.
