# Rede neural do zero com operações de matrizes

[English](README.md) · **Português**

Um neurônio escrito só com NumPy, treinado por gradiente descendente, chega aos mesmos pesos de uma biblioteca e serve para decidir crédito?

O neurônio tem ativação sigmoide, e o código cobre inicialização dos pesos, passada para frente, log loss, gradientes pela regra da cadeia e gradiente descendente. Um neurônio com sigmoide é uma regressão logística, e usei isso para conferir a implementação: os pesos batem com os do `LogisticRegression` do scikit-learn com diferença máxima de 0,00003.

O treino inteiro são três operações de matriz:

```
z  = X @ w + b              forward
dw = X.T @ (p - y) / n      backward
w  = w - taxa * dw          atualização
```

## Do exemplo do curso para dados reais

No curso o algoritmo é treinado com 8 pontos inventados de "transações suspeitas". Fiz essa parte e depois apliquei o mesmo neurônio na *German Credit* (UCI): 1.000 pedidos de crédito de um banco alemão, 20 atributos, 30% de maus pagadores.

| | |
|---|---|
| acerto no teste (limiar 0,5) | 79,3%, contra 70% de aprovar todo mundo |
| AUC | 0,81 |
| custo com limiar 0,5 | 238, mais que recusar todo mundo (210) |
| custo com limiar 1/6 | 165, cerca de 30% a menos |

A base vem com uma matriz de custo do banco: aprovar um mau pagador custa 5, recusar um bom custa 1. O custo é a soma do produto elemento a elemento entre a matriz de confusão e a matriz de custo, e o limiar que minimiza o custo esperado sai dela mesma: recusar quando 5p > 1 - p, ou seja, p > 1/6. Na curva do teste, o menor custo aparece um pouco acima, perto de 0,25, mas escolher o limiar por ela seria ajustá-lo ao conjunto de teste, então fiquei com o valor da matriz de custo.

![Custo por limiar](figures/threshold-cost.png)

## O que aprendi no caminho

- Com os hiperparâmetros do curso (taxa 0,01 e 1.000 iterações), a perda ainda está caindo quando o treino para, e o modelo erra 1 dos 6 pontos de treino. Com taxa 0,1 ele separa todos.
- Conferi o gradiente com a derivada numérica: diferença relativa de 4e-12 entre o analítico e o numérico.
- Sem padronização, o valor do crédito (até 18 mil) domina o gradiente, a perda oscila sem descer e o modelo acaba aprovando todo mundo.
- O limiar de 1/6 derruba a acurácia de 79% para 57% e mesmo assim é a melhor decisão para o banco, porque os dois erros têm custos diferentes.
- O `get_dummies(drop_first=True)` no deploy tira a primeira categoria presente no lote, que pode ser diferente da tirada no treino. Um teste com um pedido só pegou isso.
- O array com os 8 rótulos no notebook original contradiz a divisão em treino e teste feita logo depois. Usei os rótulos da divisão.

![Fronteira de decisão](figures/decision-boundary.png)

## Arquivos

| arquivo | conteúdo |
|---|---|
| [neural-network-from-scratch.ipynb](neural-network-from-scratch.ipynb) | todas as etapas, do exemplo de 8 pontos à base de crédito |
| [neuron.py](neuron.py) | a classe: construtor, sigmoide, gradientes, treino, previsão, salvar e carregar |
| [credit.py](credit.py) | preparo da base de crédito e previsão com o modelo salvo; roda no terminal |
| [test_neuron.py](test_neuron.py) | testes (gradiente numérico, comparação com o sklearn, deploy) |
| `model/credit.json` | pesos, preparo e limiar do modelo treinado |
| `data/credit-g.csv` | *Statlog German Credit*, obtida pelo OpenML |

## Como rodar

```
pip install -r ../../requirements.txt
python credit.py examples/new_applications.csv
python -m pytest
```

Projeto 2 do curso Matemática e Estatística Aplicada, da Data Science Academy.
