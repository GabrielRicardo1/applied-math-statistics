# Continuous distributions

**English** · [Português](README.pt-BR.md)

How do you get answers to business questions out of a continuous density, and how far does the normal describe the Ibovespa's daily return?

For a continuous variable, probability is the area under the density. Part 1 uses this idea on out-of-spec parts, IT incidents and a light bulb warranty; part 2 applies the same yardstick to the Ibovespa, to see where the normal describes risk well and where it fails.

## Part 1: the course examples

I computed the integral by hand, with rectangles and with Simpson's rule, and checked it against SciPy (0.6826894921 in all three). Redoing the course material's calculations:

- The material reads the density as a probability. In the uniform from 5.2 to 15.7 cm, the density of 0.0952 is probability per centimeter, and the chance of a part falling between 6.499 and 6.501 cm is 0.019%.
- The mean time between incidents is 20 minutes (the material says 17.4).
- The complement was swapped. The chance of at least one incident in the next hour is 95.0%; the material's 4.98% is the chance of none. I checked it with the exponential, the Poisson and a simulation.
- Mean 0 and standard deviation 1 hold only for the standard normal, and the material states it for any normal.

I added the inverse question, which is the one the company needs to answer: for at most 2% of warranty replacements, the bulb should be covered up to 7,536 hours.

## Part 2: the Ibovespa's tail

With 3,203 trading days from 2014 to November 2026, the daily return has a standard deviation of 1.50% (23.8% a year), skewness of -1.10 and excess kurtosis of 16.3. The normal misses on both sides: there are too many calm days (77% within 1 standard deviation, against 68%) and too many extremes:

![Ibovespa tails](figures/ibovespa-tails.png)

| | beyond 3 standard deviations | beyond 4 | beyond 5 |
|---|---|---|---|
| observed | 33 days | 15 | 9 |
| expected under the normal | 8.6 | 0.2 | 0.002 |

For the worst day in a thousand, the normal predicts a (log) drop of 4.6%, the fitted Student t predicts 6.9% and the historical data show 12.6%. The worst day in the sample, March 12, 2020, fell 14.8% (-16.0% in log): under the normal, a day like that would happen once every 7.3 × 10²³ years; under the t, once every 126.

The exponential does not fit the time between large-move days (a rise or fall of more than 2%) either. If there were no memory, the chance of another large move on the very next trading day would be 12.3%; the observed chance is 22.3%:

![Waiting times between large-move days](figures/large-move-waits.png)

## Files

| file | contents |
|---|---|
| [continuous-distributions.ipynb](continuous-distributions.ipynb) | the course examples and the Ibovespa's tail |
| [distributions.py](distributions.py) | Simpson, Riemann sum, empirical rule against the normal, tail quantiles (historical, normal and t) and waiting times between events |
| [test_distributions.py](test_distributions.py) | tests (Simpson exact on a cubic, Riemann convergence, empirical rule and quantiles on a normal sample) |

The Ibovespa prices come from the data folder of [project 6](../06-statistical-modeling/).

To open the notebook, use the environment described in the [main README](../../README.md#how-to-run); `python -m pytest` in this folder runs the tests.

Project 7 of the Applied Mathematics and Statistics course, Data Science Academy.
