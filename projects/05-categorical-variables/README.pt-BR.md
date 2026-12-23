# Variáveis categóricas e o impacto na modelagem

Quanto a forma de transformar categorias em números (one-hot, codificação ordinal ou target encoding) muda o resultado de um modelo?

Os codificadores estão escritos à mão em [codificacao.py](codificacao.py) e conferidos contra o scikit-learn nos testes.

## Parte 1: o dataset do curso

Tabelas de frequência e de contingência com teste qui-quadrado e V de Cramér, e uma regressão linear com as duas estratégias do material. O que encontrei:

- O material guarda `mean_squared_error` numa variável chamada `rmse` e apresenta 26,0 como RMSE; o RMSE é 5,1.
- A comparação do material usa um teste de 80 linhas (R² de 0,4218 contra 0,4162). Em 20 repetições de validação cruzada de 5 dobras (100 divisões), a diferença média é -0,0001: ruído.
- As numéricas passaram pelo `StandardScaler`, então "1,58 por unidade" é 1,58 por desvio padrão, ou 0,58 por unidade.
- O `OrdinalEncoder()` sem ordem usa a ordem alfabética. Em português, Bom, Medio, Ruim coincide com a escala por sorte.
- O dataset é o *Carseats* (*An Introduction to Statistical Learning*) com as colunas renomeadas; as contagens e os resumos batem exatamente. O "custo de entrega" é o orçamento de publicidade, quase sempre zero fora dos EUA, o que explica por que `cliente_local` sozinho dá 0,46 de R² contra 0,48 do modelo completo.

Com o alvo original, as vendas, a codificação passa a importar. Com a ordem alfabética do dataset original em inglês (Bad, Good, Medium), o R² cai de 0,39 para 0,11:

![Ordem da codificação ordinal](figuras/ordem-ordinal.png)

## Parte 2: categorias reais de crédito

A base *German Credit* do Projeto 2, com 13 variáveis categóricas, numa regressão logística avaliada em 10 repetições de validação cruzada de 5 dobras (50 divisões). Os nomes das categorias nem sempre seguem a ordem do risco: quem não tem conta corrente tem o menor calote da base, e o histórico "critical" tem menos calote que "all paid".

![Taxa de calote por categoria](figuras/taxa-calote-categorias.png)

| codificação | AUC |
|---|---|
| ordinal, com a ordem pensada | 0,790 |
| one-hot | 0,783 |
| target encoding | 0,775 |
| ordinal alfabética | 0,750 |

Para testar uma variável de muitas categorias, acrescentei uma coluna sintética: uma "agência" sorteada entre 300 códigos, sem relação com o calote.

- O one-hot cria quase 300 colunas, decora o ruído e cai para 0,673.
- O target encoding com cross-fitting (cada linha recebe a média calculada nas outras dobras) ignora a coluna: 0,772.
- O target encoding calculado na base inteira antes de separar treino e teste chega a 0,890 com essa coluna. Com 3 pedidos por agência, a média de cada uma carrega o alvo das próprias linhas.

![Codificações no crédito](figuras/codificacoes-credito.png)

## Arquivos

| arquivo | conteúdo |
|---|---|
| [variaveis-categoricas.ipynb](variaveis-categoricas.ipynb) | o dataset do curso e a parte de crédito, célula a célula |
| [codificacao.py](codificacao.py) | one-hot, ordinal, target encoding com cross-fitting e V de Cramér |
| [test_codificacao.py](test_codificacao.py) | testes (comparação com o sklearn, categoria nova, vazamento, suavização) |
| `dados/vendas_curso.csv` | o dataset do curso |

A base de crédito é a mesma do Projeto 2, lida de `../02-rede-neural-do-zero/dados/`.

Para abrir o notebook, use o ambiente descrito no [README principal](../../README.md#como-rodar); `python -m pytest` nesta pasta roda os testes.

Projeto 5 do curso Matemática e Estatística Aplicada, da Data Science Academy.
