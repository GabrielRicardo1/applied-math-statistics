# Testes das suposições da regressão linear

[English](README.md) · **Português**

Os testes usados para validar as suposições de uma regressão linear medem o que dizem medir?

O material ajusta uma regressão para explicar a "taxa de ocupação de imóveis" e valida as suposições do modelo com testes estatísticos: linearidade, independência dos erros, variância constante, normalidade e ausência de multicolinearidade. No material, o modelo passa em quase todos. Três desses testes dependem da ordem das linhas e foram aplicados em dados embaralhados; refeitos numa ordem com significado, rejeitam linearidade, independência e variância constante.

## Parte 1: o dataset do curso

- O dataset é o Boston Housing com outros nomes. O alvo é o valor mediano das casas, e a coluna `consumo_medio_energia` é a variável B, construída a partir da proporção de moradores negros do bairro (o scikit-learn retirou o dataset por isso). Mantive a análise, com os nomes originais ao lado.
- Os "outliers" de imposto são 132 bairros com o mesmo imposto (666) e o mesmo índice de acesso a rodovias (24), todos de um mesmo município, nas linhas 356 a 487. Eles sozinhos fazem a correlação entre as duas colunas, que cai para 0,18 sem eles.

  ![Imposto 666](figures/tax-666.png)

- O VIF do material foi calculado sem constante. Nessa conta, acesso e imposto dão 16,9 e 66,9, e o maior valor chega a 89,4 (alunos por professor). Com constante, que é o mesmo VIF das variáveis padronizadas, acesso e imposto dão 8,2 e 10,0. O VIF não depende da escala; ao padronizar, o que muda é a centralização das colunas.
- Três testes dependem da ordem das linhas e foram aplicados depois de o `train_test_split` embaralhar tudo. O rainbow (que testa linearidade, e o material apresenta como teste de variância) deu p de 0,73 no material; em ordens aleatórias, qualquer coisa entre 0,20 e 0,87. Ordenado pela distância ao centro dos dados, p = 0,0015, e adicionar o quadrado dos quartos e o log do LSTAT resolve (p = 0,37). O Durbin-Watson vai de 2,01 nos resíduos do treino embaralhado para 1,06 na ordem do arquivo, que é geográfica: bairros vizinhos têm erros parecidos. A figura usa os resíduos do modelo ajustado nos 500 bairros, e o embaralhamento dela dá 2,04.

  ![Durbin-Watson e a ordem](figures/durbin-watson-order.png)

- O Breusch-Pagan rejeita a variância constante com p de 8 × 10⁻⁷, e o Goldfeld-Quandt também rejeita quando ordenado pelo valor previsto. Com erro-padrão robusto (HC3), as sete variáveis continuam significativas, mas o erro do número de quartos fica 1,55 vez maior.
- O alvo é censurado em 50. Nos bairros no teto, o valor registrado já fica 43% acima do que o modelo prevê, e o verdadeiro é maior ainda: o censo anotou 50 para tudo o que passava de 50.
- O conjunto de teste nunca foi usado. No teste, o modelo final do material (7 variáveis) tem R² de 0,716; com as curvas, 0,782.

## Parte 2: as mesmas suposições no beta de 81 ações

A regressão de cada ação no Ibovespa (o beta) é a mais usada em renda variável, e o diagnóstico sai o espelho do caso dos imóveis: a independência passa (Durbin-Watson com mediana de 2,00), mas a normalidade nunca passa, o ARCH acusa variância que muda no tempo em 89% das ações e o rainbow rejeita em 86%. O beta continua razoável, mas o erro-padrão do `summary` fica, na mediana, com metade do tamanho do robusto (razão HC3 / OLS de 2,04).

![Suposições nas ações](figures/stock-assumptions.png)

## Arquivos

| arquivo | conteúdo |
|---|---|
| [assumption-tests.ipynb](assumption-tests.ipynb) | cada teste do material refeito, mais a parte das ações |
| [assumptions.py](assumptions.py) | VIF à mão (com e sem constante), Durbin-Watson, bateria de testes de um OLS e leitura de coeficientes em log |
| [test_assumptions.py](test_assumptions.py) | testes (VIF e Durbin-Watson contra o statsmodels, VIF sem constante igual ao do material, Breusch-Pagan em variância crescente) |
| `data/` | o dataset do curso |

Os preços das ações vêm da pasta de dados do [projeto 6](../06-statistical-modeling/).

Para abrir o notebook, use o ambiente descrito no [README principal](../../README.pt-BR.md#como-rodar); `python -m pytest` nesta pasta roda os testes.

Projeto 8 do curso Matemática e Estatística Aplicada, da Data Science Academy.
