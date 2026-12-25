# Matemática e Estatística Aplicada para Data Science, Machine Learning e IA

[English](README.md) · **Português**

[![testes](https://github.com/GabrielRicardo1/applied-math-statistics/actions/workflows/testes.yml/badge.svg)](https://github.com/GabrielRicardo1/applied-math-statistics/actions/workflows/testes.yml)

Exercícios, anotações e projetos do curso de mesmo nome, um dos seis da Formação Cientista de Dados 4.0 da Data Science Academy. Tudo em Python. Os algoritmos principais estão escritos com NumPy (PyTorch no projeto 4) e conferidos contra o scikit-learn, o statsmodels e o próprio PyTorch.

Cada projeto segue o roteiro das aulas e tem testes automatizados (67 no total, rodando no GitHub Actions). Em oito deles a técnica também é aplicada a dados reais: a base German Credit nos projetos 2 e 5 e, nos projetos 3, 4, 6, 7, 8 e 9, dados públicos brasileiros do Tesouro Direto, da B3 e do Banco Central. Os erros que encontrei no material do curso estão resumidos [mais abaixo](#problemas-no-material) e documentados nos notebooks.

## Projetos

| # | Projeto | O que saiu dele | Matemática |
|---|---|---|---|
| 1 | [Recomendação de filmes](projects/01-movie-recommendation) | Recomendação por similaridade de cosseno em 4.800 filmes do TMDB: 69,4% das recomendações dividem gênero com o filme de origem, contra 50% no sorteio. A distância euclidiana fica abaixo do sorteio, e o código original, com um erro de índice, em 62,8%. | vetores, norma, similaridade de cosseno |
| 2 | [Rede neural do zero](projects/02-neural-network-from-scratch) | Neurônio em NumPy com pesos iguais aos do scikit-learn, aplicado a 1.000 pedidos de crédito. Com o limiar tirado da matriz de custo do banco (1/6), o custo cai 30% em relação ao limiar de 0,5. | produto de matrizes, regra da cadeia, gradiente descendente |
| 3 | [PCA com autovetores](projects/03-pca-eigenvectors) | Na curva de juros prefixada do Tesouro, de 2007 a 2026, nível e inclinação explicam 96% da variação diária. No dataset do curso, que são linhagens de câncer de pulmão, o 1º componente ordena os dois tipos de câncer sem ver os rótulos. | covariância, autovalores e autovetores, SVD |
| 4 | [Transformer para séries temporais](projects/04-transformer-time-series) | Na volatilidade diária do BOVA11, um Transformer de 17 mil parâmetros empata com o modelo HAR de 4 coeficientes. Na série do curso, uma regressão linear de 51 coeficientes chega ao piso do ruído, e o Transformer de 275 mil parâmetros empata com repetir o último valor. | atenção, produto escalar, softmax, codificação posicional |
| 5 | [Variáveis categóricas](projects/05-categorical-variables) | No crédito, uma coluna de puro sorteio com target encoding calculado antes da divisão leva a AUC de 0,77 para 0,89; com cross-fitting, o modelo ignora a coluna. No dataset do curso, a diferença entre one-hot e codificação ordinal é ruído. | codificação one-hot, ordinal e target encoding, qui-quadrado |
| 6 | [Modelagem estatística](projects/06-statistical-modeling) | Sensibilidade de 81 ações ao dólar com o Ibovespa constante: Suzano e Klabin sobem cerca de 1% e 0,8% para cada 1% de alta do dólar na semana. Na base de expectativa de vida, o erro-padrão agrupado por país sai de 2,4 a 3,1 vezes maior que o comum. | regressão linear, VIF, erro-padrão agrupado, efeitos fixos |
| 7 | [Distribuições contínuas](projects/07-continuous-distributions) | No Ibovespa, de 2014 a 2026, a normal prevê 8,6 dias além de 3 desvios e foram 33; a t de Student acompanha bem melhor a cauda. Nos exemplos do curso, a chance de pelo menos um incidente na próxima hora é 95% (o material calculou a de nenhum, 4,98%). | densidade, integral, uniforme, exponencial, normal, t de Student |
| 8 | [Testes de suposições](projects/08-assumption-tests) | No beta de 81 ações, o erro-padrão comum sai com metade do tamanho do robusto (HC3). No dataset do curso, os testes refeitos numa ordem com significado rejeitam linearidade, independência e variância constante; o material os aplicou em dados embaralhados. | VIF, rainbow, Durbin-Watson, Breusch-Pagan, erro-padrão robusto |
| 9 | [Regressão não paramétrica](projects/09-nonparametric-regression) | LOWESS escrito à mão, igual ao do statsmodels. No BOVA11, a volatilidade esperada para o dia seguinte é 13,2% depois de um dia parado, 17,8% depois de uma alta de 3% e 19,5% depois de uma queda de 3%, um V torto que uma reta não capta. | LOWESS, validação cruzada, Kolmogorov-Smirnov, Lilliefors |
| 10 | [Teste A/B](projects/10-ab-test) | Com 286 mil usuários, o intervalo de 95% da diferença de conversão vai de -0,09 a +0,38 p.p., e o teste só detectava com 80% de chance efeitos a partir de 0,34 p.p. Em 4.000 testes A/A simulados, olhar o resultado todo dia leva o falso positivo de 5,5% para 27%. | teste de duas proporções, intervalo de confiança, poder, testes sequenciais |

![Curva de juros](projects/03-pca-eigenvectors/figures/curve-components.png)

Pesos dos três primeiros componentes da curva prefixada em cada prazo, 2007 a 2026 ([projeto 3](projects/03-pca-eigenvectors)).

![Sensibilidade ao dólar](projects/06-statistical-modeling/figures/dollar-sensitivity.png)

Sensibilidade ao dólar com o Ibovespa constante, por ação e por setor, em retornos semanais ([projeto 6](projects/06-statistical-modeling)).

![Caudas do Ibovespa](projects/07-continuous-distributions/figures/ibovespa-tails.png)

Retornos diários do Ibovespa em escala log, com a normal e a t de Student ajustadas ([projeto 7](projects/07-continuous-distributions)).

## Problemas no material

- Projeto 1: junção das bases pelo título, stemming antes das stop words e índice usado como posição, que fazia 45% dos filmes receberem as recomendações de outro.
- Projeto 2: taxa de aprendizado e número de iterações que param o treino antes de convergir; array de rótulos que contradiz a divisão em treino e teste.
- Projeto 3: o "quiz de alunos" são linhagens de câncer de pulmão; `eig` usado em matriz simétrica; os 96% em 10 componentes dependem de não padronizar.
- Projeto 4: nenhuma referência de comparação para o Transformer; a função de previsão ignorava o modelo recebido e partia da janela errada.
- Projeto 5: MSE apresentado como RMSE; estratégias comparadas num teste de 80 linhas; coeficientes padronizados lidos por unidade.
- Projeto 6: contagens descritas como taxas por mil; filtro de IQR que remove 30% da base; aviso de escala lido como multicolinearidade; erros-padrão sem agrupar por país.
- Projeto 7: densidade lida como probabilidade; tempo médio de 17,4 minutos em vez de 20; complemento trocado no cálculo dos incidentes.
- Projeto 8: Boston Housing com outros nomes; VIF sem constante; rainbow, Durbin-Watson e Goldfeld-Quandt em dados embaralhados; conjunto de teste nunca usado.
- Projeto 9: a "análise de sentimento" é uma senoide gerada no notebook; KS com parâmetros da própria amostra; `np.interp` usado para extrapolar.
- Projeto 10: só a linha trocada é apagada, e não o usuário; correção de Yates e dados sem filtro geram três p-valores; o p-valor é lido como probabilidade de a página nova ser melhor.

## Exercícios

| capítulo | assunto |
|---|---|
| [ch03-formulas-in-code](exercises/ch03-formulas-in-code) | fórmulas traduzidas para código: área, temperatura, equações, média, fatorial, Fibonacci, juros compostos |
| [ch04-functions-and-plots](exercises/ch04-functions-and-plots) | funções linear, quadrática, senoidal, exponencial e logarítmica com gráficos |
| [ch08-distance-between-vectors](exercises/ch08-distance-between-vectors) | distância euclidiana, validação, N dimensões, distância de cada linha de uma matriz |
| [ch10-matrix-operations](exercises/ch10-matrix-operations) | soma, produto, transposta, traço e determinante por Laplace, com e sem NumPy |
| [ch10-determinant-and-inverse](exercises/ch10-determinant-and-inverse) | determinante, inversa 2x2 à mão, matriz singular, número de condição |
| [ch18-probability-distributions](exercises/ch18-probability-distributions) | uniforme, binomial, Poisson, geométrica e binomial negativa, com fórmula, scipy e simulação |

## Anotações

| notebook | assunto |
|---|---|
| [linear-algebra-with-numpy](notes/linear-algebra-with-numpy.ipynb) | Lab 5: tensores, shapes, produto de matrizes, normas, determinante, inversa, sistemas lineares, autovalores e PCA |
| [calculus-and-derivatives](notes/calculus-and-derivatives.ipynb) | Lab 6: limites, derivadas, regra da cadeia, gradiente de um neurônio e gradiente descendente |
| [discrete-distributions](notes/discrete-distributions.ipynb) | Lab 7: as seis distribuições discretas conferidas por fórmula, scipy e simulação, e a sobredispersão nos dias de movimento forte do Ibovespa |
| [nonparametric-tests](notes/nonparametric-tests.ipynb) | Wilcoxon, Mann-Whitney, Kruskal-Wallis, Dunn e Spearman: o que cada um testa, poder contra o teste t com cauda gorda e o Pearson de 0,28 entre movimentos absolutos do Ibovespa em dias seguidos, que vem quase todo de 47 pregões da crise de 2020 |

## Como rodar

```
python -m venv .venv
.venv\Scripts\activate           # Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt
python -m pytest projects        # testes dos projetos
jupyter lab
```

Para reproduzir os notebooks com as mesmas versões dos pacotes com que rodaram, instale com `pip install -r requirements.txt -c constraints.txt`; o CI continua usando as versões mais recentes.

Os 67 testes rodam no GitHub Actions a cada push.

## Licença

Código sob a licença MIT. Os dados de terceiros seguem as licenças das fontes citadas.
