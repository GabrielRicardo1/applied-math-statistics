# Distribuições contínuas

[English](README.md) · **Português**

Como tirar de uma densidade contínua a resposta a perguntas de negócio, e até onde a normal descreve o retorno diário do Ibovespa?

Numa variável contínua, a probabilidade está na área sob a densidade. A parte 1 usa essa ideia em peças fora de medida, incidentes de TI e a garantia de uma lâmpada; a parte 2 aplica a mesma régua ao Ibovespa, para ver onde a normal descreve bem o risco e onde falha.

## Parte 1: os exemplos do curso

Calculei a integral à mão, por retângulos e pela regra de Simpson, e conferi contra o SciPy (0,6826894921 nos três). Refazendo as contas do material:

- O material lê a densidade como probabilidade. Na uniforme de 5,2 a 15,7 cm, a densidade de 0,0952 é probabilidade por centímetro, e a chance de uma peça cair entre 6,499 e 6,501 cm é 0,019%.
- O tempo médio entre incidentes é 20 minutos (o material diz 17,4).
- O complemento saiu trocado. A chance de pelo menos um incidente na próxima hora é 95,0%; os 4,98% do material são a chance de nenhum. Conferi pela exponencial, pela Poisson e por simulação.
- Média 0 e desvio 1 valem só para a normal padrão, e o material afirma isso de qualquer normal.

Acrescentei a pergunta inversa, que é a que a empresa precisa responder: para no máximo 2% de trocas na garantia, a lâmpada deve cobrir até 7.536 horas.

## Parte 2: a cauda do Ibovespa

Com 3.203 pregões de 2014 a novembro de 2026, o retorno diário tem desvio de 1,50% (23,8% ao ano), assimetria de -1,10 e excesso de curtose de 16,3. A normal erra para os dois lados: há dias calmos demais (77% dentro de 1 desvio, contra 68%) e extremos demais:

![Caudas do Ibovespa](figures/ibovespa-tails.png)

| | além de 3 desvios | além de 4 | além de 5 |
|---|---|---|---|
| observado | 33 dias | 15 | 9 |
| esperado na normal | 8,6 | 0,2 | 0,002 |

Para o pior dia em mil, a normal prevê uma queda (em log) de 4,6%, a t de Student ajustada prevê 6,9% e o histórico mostra 12,6%. O pior dia da amostra, 12/03/2020, caiu 14,8% (-16,0% em log): pela normal, um dia assim aconteceria uma vez a cada 7,3 × 10²³ anos; pela t, uma vez a cada 126.

A exponencial também não serve para o tempo entre dias fortes (alta ou queda de mais de 2%). Se não houvesse memória, a chance de outro dia forte logo no pregão seguinte seria 12,3%; observada, é 22,3%:

![Esperas entre dias fortes](figures/large-move-waits.png)

## Arquivos

| arquivo | conteúdo |
|---|---|
| [continuous-distributions.ipynb](continuous-distributions.ipynb) | os exemplos do curso e a cauda do Ibovespa |
| [distributions.py](distributions.py) | Simpson, soma de Riemann, regra empírica contra a normal, quantis de cauda (histórico, normal e t) e esperas entre eventos |
| [test_distributions.py](test_distributions.py) | testes (Simpson exato em cúbica, convergência de Riemann, regra empírica e quantis numa amostra normal) |

Os preços do Ibovespa vêm da pasta de dados do [projeto 6](../06-statistical-modeling/).

Para abrir o notebook, use o ambiente descrito no [README principal](../../README.pt-BR.md#como-rodar); `python -m pytest` nesta pasta roda os testes.

Projeto 7 do curso Matemática e Estatística Aplicada, da Data Science Academy.
