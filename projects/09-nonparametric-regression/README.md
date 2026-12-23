# Nonparametric regression with LOWESS

**English** · [Português](README.pt-BR.md)

What shape does a relationship have when no curve is imposed before looking at the data?

LOWESS draws the curve from the data: for each point, it fits a straight line using only the neighbors, with more weight on the closest ones, and then repeats the fit while reducing the weight of points with large residuals. I wrote the algorithm by hand in `smoothing.py`, and it matches the statsmodels version to the 13th decimal place.

## Part 1: the course example

The course calls the example "sentiment analysis of user reviews", but there is no text and no review: the data is a noisy sine wave generated in the notebook itself. That turned out to be useful, because the true curve is known and it is possible to measure how close each choice gets.

- The window width was chosen by eye. With a frac of 0.1, the curve follows the noise (error of 0.77 against the true curve). Cross-validation picks 0.3, with an error of 0.66.
- The KS test with the mean and standard deviation taken from the sample itself almost never rejects. In simulation, on a sample drawn from a t distribution with 4 degrees of freedom, it rejects normality 6.8% of the time; the Lilliefors test, designed for this case, rejects 47% of the time.
- `np.interp` does not extrapolate. The "forecast" for day 105 is 4.04, exactly the fitted value on day 100; the true curve is at 2.36.

  ![Window and extrapolation](figures/window-and-extrapolation.png)

## Part 2: the impact curve on BOVA11 risk

How does today's return move tomorrow's volatility? With 3,202 pairs of BOVA11 sessions, a straight line sees almost nothing (cross-validation error of 0.870, against 0.874 for always predicting the mean). LOWESS shows why: the relationship is a lopsided V.

![Impact curve](figures/impact-curve.png)

After a flat day, the expected annualized volatility for the next day is 13.2%. After a 3% rise, it goes up to 17.8%; after a 3% drop, to 19.5%. The two sides of the V cancel out in a straight line, and the asymmetry is the leverage effect that models such as GJR-GARCH include with a term for negative returns only.

## Files

| file | contents |
|---|---|
| [nonparametric-regression.ipynb](nonparametric-regression.ipynb) | the course example, the choice of window and the BOVA11 curve |
| [smoothing.py](smoothing.py) | LOWESS by hand (tricube weights, robustness iterations, evaluation away from the data points) and cross-validation of the window |
| [test_smoothing.py](test_smoothing.py) | tests (identical to statsmodels across several windows and iterations, resistance to an outlier, validation picking an intermediate window) |

The BOVA11 prices come from [project 4](../04-transformer-time-series/).

To open the notebook, use the environment described in the [main README](../../README.md#how-to-run); `python -m pytest` in this folder runs the tests.

Project 9 of the Applied Mathematics and Statistics course, Data Science Academy.
