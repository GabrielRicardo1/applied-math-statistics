# Transformer for time series

**English** · [Português](README.pt-BR.md)

Does a Transformer forecast a time series better than simple models, on the course's synthetic series and on the daily volatility of BOVA11?

The architecture is written in PyTorch piece by piece (positional encoding, dot-product attention, multiple heads and the encoder layer) and checked against PyTorch's own implementation in the tests.

## Part 1: the course series

The course series is a sum of sines with noise. The course trains a Transformer and shows the forecast without comparing it with anything. I compared it with simple models on the same train and test split:

![Comparison on the synthetic series](figures/synthetic-comparison.png)

- A linear regression reaches the noise floor. A sum of sines follows a linear recurrence exactly, so 51 coefficients are enough: the RMSE is 0.103 with noise of 0.1.
- The course Transformer ties with repeating the last value. It has 275 thousand parameters because of the default `dim_feedforward` of 2,048. With 64, it is 16 times smaller and makes smaller errors, but it still trails repeating the previous cycle.
- The course's 200-step forecasting function uses the global model instead of the one it receives, and it starts from a window that ends one point before the end of the series. Once fixed, it shows the Transformer losing track after the first cycle, while the linear model follows the series to the end:

![200-step forecast](figures/forecast-200-steps.png)

## Part 2: BOVA11 volatility

Daily returns have almost no memory, but volatility does: it comes in waves that last for months. Forecasting tomorrow's volatility is a real risk problem, and it has a benchmark that is hard to beat, the HAR model (Corsi, 2009), a regression of log volatility on its averages over the last day, the last week and the last month.

![Volatility memory](figures/volatility-memory.png)

Daily volatility is estimated from the range between the high and the low (Parkinson), with BOVA11 quotes from 2014 to November 2026, taken from my [Lastro](https://gabrielricardo1.github.io/lastro/) project. Training runs through 2022, validation is 2023 and the test is 2024 onward (727 sessions):

| model | RMSE | QLIKE | R² |
|---|---|---|---|
| random walk | 1.046 | 0.690 | -0.48 |
| EWMA (0.94) | 0.848 | 0.370 | 0.03 |
| HAR, 4 coefficients | 0.805 | 0.376 | 0.13 |
| Transformer, mean of 5 seeds | 0.802 | 0.407 | 0.13 |

The Diebold-Mariano test finds no difference between the Transformer and HAR in squared error (p-value of 0.79). On QLIKE, which penalizes underestimating risk more, the Transformer is worse on average, without significance (p = 0.12): its forecast is smoother and arrives late at the spikes.

![Volatility in the test period](figures/volatility-test.png)

In the chart, the three series (realized volatility, HAR and Transformer) are 21-session moving averages, so that the difference in pace shows above the daily noise.

## Forecast for the next session

The trained model is saved in `model/vol_bova11.pt`, and the script reads the quotes, computes the HAR averages and shows the three forecasts:

```
python forecast_volatility.py           # uses data/bova11.csv
python forecast_volatility.py --update  # downloads the latest quotes from Lastro first
```

## Files

| file | contents |
|---|---|
| [transformer-time-series.ipynb](transformer-time-series.ipynb) | the course series and the volatility part, with all the charts |
| [transformer.py](transformer.py) | positional encoding, attention, multiple heads, encoder, windows, training with early stopping, recursive forecasting |
| [volatility.py](volatility.py) | Lastro quotes, Parkinson volatility, HAR, EWMA and QLIKE |
| [forecast_volatility.py](forecast_volatility.py) | next-session forecast with the saved model |
| [test_transformer.py](test_transformer.py) | tests (attention and encoder layer identical to PyTorch's, window alignment, save and load) |

## How to run

```
pip install -r ../../requirements.txt
python -m pytest
```

Project 4 of the Applied Mathematics and Statistics course, Data Science Academy.
