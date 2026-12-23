# Análise de um teste A/B

[English](README.md) · **Português**

Uma página nova, com botão de chamada para ação (CTA), converte mais que a atual?

O material roda qui-quadrado, teste t, Mann-Whitney e regressão logística, chega a três p-valores diferentes e conclui que "a hipótese de a nova página obter maior taxa de conversão tem uma probabilidade muito baixa", recomendando manter a página antiga. Refiz a análise na ordem em que um teste A/B deveria ser lido.

## Os dados estão íntegros?

São 294.460 visitas. As 3.893 linhas em que o grupo e a página não batem são todas de usuários que aparecem duas vezes, com uma linha certa e outra trocada: 1.998 viram as duas páginas e 1.895 foram registrados nos dois grupos. O material apaga só a linha trocada, como se a outra fosse a verdadeira. Tirei o usuário inteiro, o que deixa 286.672 usuários, sem duplicados, divididos meio a meio (p de 0,84 para a divisão 50/50).

## A diferença e o intervalo

| | usuários | conversão |
|---|---|---|
| controle (sem CTA) | 143.391 | 11,873% |
| tratamento (com CTA) | 143.281 | 12,018% |

Teste z de duas proporções, qui-quadrado sem correção e regressão logística dão o mesmo p-valor, 0,23. Os números diferentes do material vinham da correção de Yates no qui-quadrado e de teste t e Mann-Whitney rodados sobre os dados sem filtro. Além disso, o Shapiro-Wilk numa variável 0/1 não tem sentido, e a conclusão impressa do Mann-Whitney usava o p-valor do teste t.

O intervalo de 95% da diferença vai de -0,09 a +0,38 ponto percentual. O p-valor de 0,23 é a chance de ver uma diferença desse tamanho se as duas páginas fossem iguais, e não diz qual a probabilidade de a página nova ser melhor; a diferença observada até favorece a página nova. O intervalo é largo porque a amostra é pequena para um efeito desse tamanho.

## O teste tinha tamanho para responder?

![Intervalo e poder](figures/interval-and-power.png)

Com 143 mil usuários por grupo, o teste detecta com 80% de chance um efeito a partir de 0,34 ponto percentual (2,9% relativos). Um efeito do tamanho do observado tinha só 22% de chance de aparecer, e exigiria 783 mil usuários por grupo. Para a decisão: o intervalo vai até +0,38 p.p., e efeitos a partir de 0,34 p.p. teriam aparecido com 80% de chance. Se o menor ganho que compensa a mudança está acima disso, a página atual pode ficar; se ganhos menores já compensam, o teste não tem tamanho para responder.

## Olhar o resultado todo dia

Neste teste, o p-valor acumulado nunca ficou abaixo de 0,13. Mas, simulando 4.000 testes A/A (duas versões iguais) com o mesmo tamanho e duração, olhar todo dia e parar no primeiro p < 0,05 dá falso positivo em 27% dos casos, contra 5,5% olhando só no fim.

![Espiadas](figures/peeking.png)

## Arquivos

| arquivo | conteúdo |
|---|---|
| [ab-test.ipynb](ab-test.ipynb) | integridade dos dados, intervalo, poder e a simulação das espiadas |
| [ab.py](ab.py) | teste z de duas proporções com intervalo, tamanho de amostra, efeito mínimo detectável, checagem da divisão dos grupos e simulação A/A |
| [test_ab.py](test_ab.py) | testes (teste z e intervalo contra o statsmodels e o qui-quadrado, tamanho de amostra contra o `NormalIndPower`, inflação do falso positivo) |
| `data/` | o dataset do curso |

Para abrir o notebook, use o ambiente descrito no [README principal](../../README.pt-BR.md#como-rodar); `python -m pytest` nesta pasta roda os testes.

Projeto 10 do curso Matemática e Estatística Aplicada, da Data Science Academy.
