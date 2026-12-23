# Transpose: rows become columns. (m x n) becomes (n x m)
import numpy as np


def parse_matrix(text):
    # rows separated by semicolons, numbers separated by spaces: "1 2 3; 4 5 6"
    return [[float(x) for x in row.split()] for row in text.split(";")]


def transpose(M):
    return [list(column) for column in zip(*M)]


M = parse_matrix("1 2 3; 4 5 6")
print("without NumPy:", transpose(M))
print("with NumPy:\n", np.array(M).T)
