# Statistical modeling with statsmodels

**English** · [Português](README.pt-BR.md)

What do the coefficients of a regression say, and with how much confidence, on a life expectancy dataset and on the dollar exposure of Brazilian stocks?

The project has two parts: the course material's life expectancy regression, examined closely, and the same tool applied to Brazilian stocks.

## Part 1: life expectancy in 193 countries

The material cleans the data, removes outliers with the IQR rule, creates a "lifestyle" feature (BMI times alcohol) and fits three versions of a linear regression, with an R² of 0.77. Looking closely:

- The data dictionary describes `inf_death` and `measles` as rates per thousand, but they reach 1,800 and 212,183: they are absolute counts.
- The IQR filter removes 30% of the data, and the population and GDP "outliers" are the large, rich countries: of the 16 years for the United States one is left, and three for India.
- There was no multicollinearity. The high condition number warning came from the scale of the columns: the VIFs are between 1.2 and 1.8, and standardizing brings the condition number down from 2,088 to 2.6.
- The data has typos. In Brazil's series, the population goes from 175 million to 1.8 million and back, and the average BMI goes from 49.4 to 5.3. Flagging values more than 5 times above or below the country's own median, 45% of the populations and 22% of the GDPs are out of scale.
- Each country appears up to 16 times. In the second version of the material's model (6 variables, data filtered by the IQR rule), the standard error clustered by country comes out 2.4 to 3.1 times larger than the conventional one, and thinness is no longer significant (p = 0.08).
- Adult mortality is part of the life expectancy calculation itself, and "lifestyle" has a correlation of 0.88 with alcohol, which tracks income.

With country fixed effects, which compare each country with itself over the years, HIV, vaccination and schooling remain. The figure uses the data without the IQR filter (2,562 rows, 171 countries), and there, in the comparison across countries, thinness is still significant at 5% (t = -2.16):

![Between and within countries](figures/between-and-within.png)

## Part 2: stocks against the Ibovespa and the dollar

How much does each stock rise or fall with the dollar, holding the Ibovespa constant? It is a coefficient of a multiple regression:

$$r_{\text{stock}} = \alpha + \beta_{\text{ibov}}\, r_{\text{ibov}} + \beta_{\text{usd}}\, r_{\text{usd}} + \varepsilon$$

The data are the adjusted prices of 81 stocks, the Ibovespa and the PTAX dollar rate from December 2019 to November 2026, organized in my [Lastro](https://gabrielricardo1.github.io/lastro/) project from the B3 COTAHIST files and the Central Bank.

![Dollar sensitivity](figures/dollar-sensitivity.png)

Suzano and Klabin, which sell pulp in dollars, rise about 1% and 0.8% for each 1% rise in the dollar over the week. Education, construction, shopping malls and concessions fall. By sector, only basic materials and non-cyclical consumer goods (driven by the meatpackers) have a positive median.

The regression uses weekly returns because PTAX is set around 1 p.m. and the stock exchange closes at 5 p.m. With daily data, the sensitivity comes out smaller in absolute value for three out of four stocks (median ratio of 0.63), because the dollar was measured at the wrong time:

![Daily versus weekly](figures/daily-vs-weekly.png)

## Files

| file | contents |
|---|---|
| [statistical-modeling.ipynb](statistical-modeling.ipynb) | the course material's regression reviewed, plus the market part |
| [diagnostics.py](diagnostics.py) | IQR filter, values out of scale for the country, VIF and regression on the Ibovespa and the dollar with Newey-West standard errors |
| [market.py](market.py) | downloads and prepares the prices from the Lastro site |
| [test_diagnostics.py](test_diagnostics.py) | tests (filter identical to the course's, dropped digit detection, recovery of known betas, VIF against statsmodels) |
| `data/` | the course dataset and the prices used in the notebook |

## How to run

```
pip install -r ../../requirements.txt
python -m pytest
python market.py   # refreshes the prices from the Lastro site
```

Project 6 of the Applied Mathematics and Statistics course, Data Science Academy.
