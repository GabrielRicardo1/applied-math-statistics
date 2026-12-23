# Transformer para séries temporais

[English](README.md) · **Português**

Um Transformer prevê uma série temporal melhor que modelos simples, na série sintética do curso e na volatilidade diária do BOVA11?

A arquitetura está escrita em PyTorch peça por peça (codificação posicional, atenção por produto escalar, várias cabeças e a camada do encoder) e conferida contra a implementação do próprio PyTorch nos testes.

## Parte 1: a série do curso

A série do material é uma soma de senos com ruído. O curso treina um Transformer e mostra a previsão, sem comparar com nada. Comparei com modelos simples, na mesma divisão de treino e teste:

![Comparação na série sintética](figures/synthetic-comparison.png)

- Uma regressão linear chega ao piso do ruído. Uma soma de senos obedece exatamente a uma recorrência linear, então 51 coeficientes bastam: o RMSE fica em 0,103 com ruído de 0,1.
- O Transformer do curso empata com repetir o último valor. Tem 275 mil parâmetros por causa do `dim_feedforward` padrão de 2.048. Com 64, fica 16 vezes menor e erra menos, mas continua atrás de repetir o ciclo anterior.
- A função de previsão de 200 passos do material usa o modelo global em vez do que recebe e começa de uma janela que termina um ponto antes do fim da série. Corrigida, ela mostra o Transformer se perdendo depois do primeiro ciclo, enquanto o modelo linear acompanha a série até o fim:

![Previsão de 200 passos](figures/forecast-200-steps.png)

## Parte 2: volatilidade do BOVA11

Retornos diários quase não têm memória, mas a volatilidade tem: ela vem em ondas que duram meses. Prever a volatilidade de amanhã é um problema real de risco, e tem uma referência difícil de bater, o modelo HAR (Corsi, 2009), uma regressão do log da volatilidade nas médias do último dia, da última semana e do último mês.

![Memória da volatilidade](figures/volatility-memory.png)

A volatilidade diária é estimada pela amplitude entre a máxima e a mínima (Parkinson), com as cotações do BOVA11 de 2014 a novembro de 2026, tiradas do meu projeto [Lastro](https://gabrielricardo1.github.io/lastro/). Treino até 2022, validação em 2023 e teste de 2024 em diante (727 pregões):

| modelo | RMSE | QLIKE | R² |
|---|---|---|---|
| passeio aleatório | 1,046 | 0,690 | -0,48 |
| EWMA (0,94) | 0,848 | 0,370 | 0,03 |
| HAR, 4 coeficientes | 0,805 | 0,376 | 0,13 |
| Transformer, média de 5 sementes | 0,802 | 0,407 | 0,13 |

O teste de Diebold-Mariano não vê diferença entre o Transformer e o HAR no erro quadrático (p-valor de 0,79). Na QLIKE, que pune mais subestimar o risco, o Transformer fica pior na média, sem significância (p = 0,12): a previsão dele é mais suave e chega atrasada nos picos.

![Volatilidade no teste](figures/volatility-test.png)

No gráfico, as três séries (volatilidade realizada, HAR e Transformer) são médias móveis de 21 pregões, para a diferença de ritmo aparecer acima do ruído diário.

## Previsão para o próximo pregão

O modelo treinado fica salvo em `model/vol_bova11.pt`, e o script lê as cotações, calcula as médias do HAR e mostra as três previsões:

```
python forecast_volatility.py           # usa data/bova11.csv
python forecast_volatility.py --update  # baixa as cotações mais recentes do Lastro antes
```

## Arquivos

| arquivo | conteúdo |
|---|---|
| [transformer-time-series.ipynb](transformer-time-series.ipynb) | a série do curso e a parte de volatilidade, com todos os gráficos |
| [transformer.py](transformer.py) | codificação posicional, atenção, várias cabeças, encoder, janelas, treino com parada antecipada, previsão recursiva |
| [volatility.py](volatility.py) | cotações do Lastro, volatilidade de Parkinson, HAR, EWMA e QLIKE |
| [forecast_volatility.py](forecast_volatility.py) | previsão do próximo pregão com o modelo salvo |
| [test_transformer.py](test_transformer.py) | testes (atenção e camada do encoder iguais às do PyTorch, alinhamento das janelas, salvar e carregar) |

## Como rodar

```
pip install -r ../../requirements.txt
python -m pytest
```

Projeto 4 do curso Matemática e Estatística Aplicada, da Data Science Academy.
