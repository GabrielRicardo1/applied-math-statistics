# PCA with eigenvalues and eigenvectors

**English** · [Português](README.pt-BR.md)

How many directions summarize the variation in a dataset, and what do those directions mean?

PCA is implemented from scratch (centering, covariance matrix, eigenvalues and eigenvectors, projection) and compared with the three versions in the course material and with scikit-learn. Then the same technique is applied to the Tesouro Direto fixed-rate yield curve.

## Part 1: the course dataset

The material presents the dataset as made-up answers from 40 students to a 49-question quiz. The row names tell a different story: they are 20 lung cancer cell lines, 10 small cell (SCLC) and 10 non-small cell (NSCLC), each measured twice, with values from 0 to 3 million.

Checking each step:

- The three course versions, mine and the SVD give the same explained variance. Version 1 uses `np.linalg.eig`, which returns complex numbers for this matrix; for a symmetric matrix, the right function is `eigh`.
- With 40 samples and 49 variables, 10 eigenvalues are exactly zero.
- The material's "96% of the variance in 10 components" comes from not standardizing: a single column holds 15% of the total variance. Standardizing (which the material itself recommends), 10 components keep 85%.
- The 1st component orders the samples by cancer type without PCA knowing the labels: every NSCLC x SCLC pair is in the right order. The cut at zero, which also uses no labels, gets 95% of the standardized samples right (it misses both measurements of the H522 cell line) and 92% without standardizing.

![Components and cancer type](figures/components-by-cancer-type.png)

## Part 2: the yield curve

With the public Tesouro Direto rate history, I built the fixed-rate curve at 7 maturities (1 to 9 years) for 3,885 days, from 2007 to 2026, and applied PCA to the daily changes.

![Curve components](figures/curve-components.png)

- Level (91.5%): all maturities rise or fall together.
- Slope (4.3%): short against long.
- The 3rd component, which textbooks call curvature, is here the seam between the zero-coupon and the coupon bonds, around 4 and 5 years. It is an artifact of how I built the curve, and the notebook explains why.
- The largest level shock in the series was on October 26, 2026, the first business day after the second round of the election: 160 to 290 basis points in one day.

## Files

| file | contents |
|---|---|
| [pca-with-eigenvectors.ipynb](pca-with-eigenvectors.ipynb) | both parts, with the course dataset and the yield curve |
| [pca.py](pca.py) | the `PCA` class: fit, transform, inverse_transform and how many components for a fraction of the variance |
| [yield_curve.py](yield_curve.py) | downloads the Tesouro Direto history and builds the curve at fixed maturities |
| [test_pca.py](test_pca.py) | tests (comparison with sklearn, orthogonality, zero eigenvalues, reconstruction) |
| `data/lung_cell_lines.csv` | the course dataset |
| `data/fixed_rate_curve.csv` | the curve already built; `python yield_curve.py` rebuilds it from the source |

## How to run

```
pip install -r ../../requirements.txt
python yield_curve.py     # optional: downloads ~15 MB from Tesouro Transparente and rebuilds the curve
python -m pytest
```

Project 3 of the Applied Mathematics and Statistics course, Data Science Academy.
