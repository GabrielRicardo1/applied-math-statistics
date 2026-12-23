# Transposta: linhas viram colunas. (m x n) vira (n x m)
import numpy as np


def ler_matriz():
    print("Digite as linhas separadas por ponto e vírgula, números separados por espaço.")
    print("Exemplo: 1 2 3; 4 5 6   (Enter vazio usa o exemplo)")
    texto = input("> ").strip() or "1 2 3; 4 5 6"
    return [[float(x) for x in linha.split()] for linha in texto.split(";")]


def transpor(M):
    return [list(coluna) for coluna in zip(*M)]


M = ler_matriz()
print("sem NumPy:", transpor(M))
print("com NumPy:\n", np.array(M).T)
