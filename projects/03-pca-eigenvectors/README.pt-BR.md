# PCA com autovalores e autovetores

[English](README.md) · **Português**

Em quantas direções se resume a variação de um conjunto de dados, e o que essas direções significam?

O PCA está implementado do zero (centralizar, matriz de covariância, autovalores e autovetores, projeção) e comparado com as três versões do material e com o scikit-learn. Depois, a mesma técnica é aplicada na curva de juros prefixada do Tesouro Direto.

## Parte 1: o dataset do curso

O material apresenta o dataset como respostas fictícias de 40 alunos a um quiz de 49 perguntas. Os nomes das linhas contam outra história: são 20 linhagens celulares de câncer de pulmão, 10 de pequenas células (SCLC) e 10 de não pequenas células (NSCLC), cada uma medida duas vezes, com valores de 0 a 3 milhões.

Conferindo cada passo:

- As três versões do curso, a minha e o SVD dão a mesma variância explicada. A versão 1 usa `np.linalg.eig`, que devolve números complexos para essa matriz; para matriz simétrica, a função indicada é `eigh`.
- Com 40 amostras e 49 variáveis, 10 autovalores são exatamente zero.
- O "96% da variância em 10 componentes" do material vem de não padronizar: uma coluna sozinha tem 15% da variância total. Padronizando (o que o próprio material recomenda), 10 componentes ficam com 85%.
- O 1º componente ordena as amostras pelo tipo de câncer sem o PCA conhecer os rótulos: todo par NSCLC x SCLC fica na ordem certa. O corte no zero, que também não usa rótulo, acerta 95% das amostras padronizadas (erra as duas medidas da linhagem H522) e 92% sem padronizar.

![Componentes e tipo de câncer](figures/components-by-cancer-type.png)

## Parte 2: a curva de juros

Com o histórico público de taxas do Tesouro Direto, montei a curva prefixada em 7 prazos (1 a 9 anos) para 3.885 dias, de 2007 a 2026, e apliquei o PCA nas variações diárias.

![Componentes da curva](figures/curve-components.png)

- Nível (91,5%): todos os prazos sobem ou descem juntos.
- Inclinação (4,3%): curtos contra longos.
- O 3º componente, que nos livros é a curvatura, aqui é a emenda entre os títulos sem cupom e os com cupom, perto de 4 e 5 anos. Um artefato da forma como montei a curva, e o notebook explica por quê.
- O maior choque de nível da série foi em 26/10/2026, primeiro dia útil depois do segundo turno da eleição: de 160 a 290 pontos-base em um dia.

## Arquivos

| arquivo | conteúdo |
|---|---|
| [pca-with-eigenvectors.ipynb](pca-with-eigenvectors.ipynb) | as duas partes, com o dataset do curso e a curva de juros |
| [pca.py](pca.py) | a classe `PCA`: fit, transform, inverse_transform e quantos componentes para uma fração da variância |
| [yield_curve.py](yield_curve.py) | baixa o histórico do Tesouro Direto e monta a curva em prazos fixos |
| [test_pca.py](test_pca.py) | testes (comparação com o sklearn, ortogonalidade, autovalores zero, reconstrução) |
| `data/lung_cell_lines.csv` | o dataset do curso |
| `data/fixed_rate_curve.csv` | a curva já montada; `python yield_curve.py` refaz a partir da fonte |

## Como rodar

```
pip install -r ../../requirements.txt
python yield_curve.py     # opcional: baixa ~15 MB do Tesouro Transparente e refaz a curva
python -m pytest
```

Projeto 3 do curso Matemática e Estatística Aplicada, da Data Science Academy.
