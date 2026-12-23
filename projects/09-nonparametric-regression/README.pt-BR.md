# Regressão não paramétrica com LOWESS

[English](README.md) · **Português**

Que forma tem uma relação quando não se impõe nenhuma curva antes de olhar os dados?

O LOWESS desenha a curva a partir dos dados: para cada ponto, ajusta uma reta só com os vizinhos, com peso maior para os mais próximos, e depois repete reduzindo o peso dos pontos com resíduo grande. Escrevi o algoritmo à mão em `smoothing.py`, e ele bate com o do statsmodels até a 13ª casa decimal.

## Parte 1: o exemplo do curso

O material chama o exemplo de "análise de sentimento em avaliações de usuários", mas não há texto nem avaliação: os dados são uma senoide com ruído gerada no próprio notebook. Isso acabou sendo útil, porque a curva verdadeira é conhecida e dá para medir o quanto cada escolha acerta.

- A largura da janela foi escolhida no olho. Com frac de 0,1, a curva segue o ruído (erro de 0,77 contra a curva verdadeira). A validação cruzada escolhe 0,3, com erro de 0,66.
- O KS com média e desvio tirados da própria amostra quase nunca rejeita. Em simulação, numa amostra que vem de uma t com 4 graus de liberdade, ele rejeita a normalidade em 6,8% das vezes; o teste de Lilliefors, feito para esse caso, rejeita em 47%.
- O `np.interp` não extrapola. A "previsão" para o dia 105 é 4,04, exatamente o valor ajustado no dia 100; a curva verdadeira está em 2,36.

  ![Janela e extrapolação](figures/window-and-extrapolation.png)

## Parte 2: a curva de impacto no risco do BOVA11

Como o retorno de hoje mexe na volatilidade de amanhã? Com 3.202 pares de pregões do BOVA11, uma reta não vê quase nada (erro na validação cruzada de 0,870, contra 0,874 de prever sempre a média). O LOWESS mostra por quê: a relação é um V torto.

![Curva de impacto](figures/impact-curve.png)

Depois de um dia parado, a volatilidade anualizada esperada para o dia seguinte é de 13,2%. Depois de uma alta de 3%, sobe para 17,8%; depois de uma queda de 3%, para 19,5%. Os dois lados do V se cancelam numa reta, e a assimetria é o efeito alavancagem que modelos como o GJR-GARCH incluem com um termo só para retornos negativos.

## Arquivos

| arquivo | conteúdo |
|---|---|
| [nonparametric-regression.ipynb](nonparametric-regression.ipynb) | o exemplo do curso, a escolha da janela e a curva do BOVA11 |
| [smoothing.py](smoothing.py) | LOWESS à mão (pesos tricúbicos, iterações robustas, avaliação fora dos pontos) e validação cruzada da janela |
| [test_smoothing.py](test_smoothing.py) | testes (igual ao statsmodels em várias janelas e iterações, robustez a outlier, validação escolhendo janela intermediária) |

Os preços do BOVA11 vêm do [projeto 4](../04-transformer-time-series/).

Para abrir o notebook, use o ambiente descrito no [README principal](../../README.pt-BR.md#como-rodar); `python -m pytest` nesta pasta roda os testes.

Projeto 9 do curso Matemática e Estatística Aplicada, da Data Science Academy.
