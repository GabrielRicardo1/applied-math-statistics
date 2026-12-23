# Neural network from scratch with matrix operations

**English** · [Português](README.pt-BR.md)

Does a neuron written with NumPy only, trained by gradient descent, reach the same weights as a library and work for credit decisions?

The neuron has a sigmoid activation, and the code covers weight initialization, the forward pass, log loss, gradients through the chain rule and gradient descent. A neuron with a sigmoid is a logistic regression, and I used that to check the implementation: the weights match those of scikit-learn's `LogisticRegression` with a maximum difference of 0.00003.

The whole training loop is three matrix operations:

```
z  = X @ w + b              forward
dw = X.T @ (p - y) / n      backward
w  = w - rate * dw          update
```

## From the course example to real data

In the course the algorithm is trained on 8 made-up points of "suspicious transactions". I did that part and then applied the same neuron to *German Credit* (UCI): 1,000 credit applications from a German bank, 20 attributes, 30% bad payers.

| | |
|---|---|
| test accuracy (threshold 0.5) | 79.3%, against 70% for approving everyone |
| AUC | 0.81 |
| cost with threshold 0.5 | 238, more than rejecting everyone (210) |
| cost with threshold 1/6 | 165, about 30% less |

The dataset comes with the bank's cost matrix: approving a bad payer costs 5, rejecting a good one costs 1. The cost is the sum of the element-wise product of the confusion matrix and the cost matrix, and the threshold that minimizes the expected cost comes from the matrix itself: reject when 5p > 1 - p, that is, p > 1/6. On the test curve, the lowest cost shows up a bit higher, near 0.25, but picking the threshold from it would tune it to the test set, so I kept the value from the cost matrix.

![Cost by threshold](figures/threshold-cost.png)

## What I learned along the way

- With the course hyperparameters (rate 0.01 and 1,000 iterations), the loss is still falling when training stops, and the model misclassifies 1 of the 6 training points. With rate 0.1 it separates all of them.
- I checked the gradient against the numerical derivative: a relative difference of 4e-12 between the analytical and the numerical one.
- Without standardization, the credit amount (up to 18 thousand) dominates the gradient, the loss oscillates without going down and the model ends up approving everyone.
- The 1/6 threshold drops accuracy from 79% to 57% and is still the best decision for the bank, because the two errors have different costs.
- `get_dummies(drop_first=True)` at deployment drops the first category present in the batch, which can differ from the one dropped in training. A test with a single application caught it.
- The array with the 8 labels in the original notebook contradicts the train/test split made right after it. I used the labels from the split.

![Decision boundary](figures/decision-boundary.png)

## Files

| file | contents |
|---|---|
| [neural-network-from-scratch.ipynb](neural-network-from-scratch.ipynb) | every step, from the 8-point example to the credit dataset |
| [neuron.py](neuron.py) | the class: constructor, sigmoid, gradients, training, prediction, save and load |
| [credit.py](credit.py) | credit dataset preprocessing and scoring with the saved model; runs from the terminal |
| [test_neuron.py](test_neuron.py) | tests (numerical gradient, comparison with sklearn, deployment) |
| `model/credit.json` | weights, preprocessing and threshold of the trained model |
| `data/credit-g.csv` | *Statlog German Credit*, obtained from OpenML |

## How to run

```
pip install -r ../../requirements.txt
python credit.py examples/new_applications.csv
python -m pytest
```

Project 2 of the Applied Mathematics and Statistics course, Data Science Academy.
