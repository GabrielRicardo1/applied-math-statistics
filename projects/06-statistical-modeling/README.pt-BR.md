# Modelagem estatística com statsmodels

[English](README.md) · **Português**

O que os coeficientes de uma regressão dizem, e com quanta confiança, numa base de expectativa de vida e na exposição de ações brasileiras ao dólar?

O projeto tem duas partes: a regressão de expectativa de vida do material, examinada de perto, e a mesma ferramenta aplicada a ações brasileiras.

## Parte 1: expectativa de vida em 193 países

O material limpa a base, remove outliers pela regra do IQR, cria um atributo de "estilo de vida" (IMC vezes álcool) e ajusta três versões de uma regressão linear, com R² de 0,77. Olhando de perto:

- O dicionário descreve `inf_death` e `measles` como taxas por mil, mas elas chegam a 1.800 e 212.183: são contagens absolutas.
- O filtro de IQR remove 30% da base, e os "outliers" de população e PIB são os países grandes e ricos: dos 16 anos dos Estados Unidos sobra um, da Índia sobram três.
- Não havia multicolinearidade. O aviso de número de condição alto vinha da escala das colunas: os VIFs ficam entre 1,2 e 1,8, e padronizar derruba o número de condição de 2.088 para 2,6.
- A base tem erros de digitação. Na série do Brasil, a população vai de 175 milhões para 1,8 milhão e volta, e o IMC médio passa de 49,4 para 5,3. Marcando valores mais de 5 vezes acima ou abaixo da mediana do próprio país, 45% das populações e 22% dos PIBs estão fora da escala.
- Cada país aparece até 16 vezes. Na segunda versão do modelo do material (6 variáveis, base filtrada pelo IQR), o erro-padrão agrupado por país sai de 2,4 a 3,1 vezes maior que o comum, e a magreza deixa de ser significativa (p = 0,08).
- A mortalidade adulta é parte da conta da expectativa de vida, e o "estilo de vida" tem correlação de 0,88 com o álcool, que acompanha a renda.

Com efeitos fixos por país, que comparam cada país com ele mesmo ao longo dos anos, sobram HIV, vacinação e escolaridade. A figura usa a base sem o filtro de IQR (2.562 linhas, 171 países), e nela, na comparação entre países, a magreza ainda é significativa a 5% (t = -2,16):

![Entre e dentro dos países](figures/between-and-within.png)

## Parte 2: ações contra o Ibovespa e o dólar

Quanto cada ação sobe ou cai com o dólar, mantido o Ibovespa constante? É o coeficiente de uma regressão múltipla:

$$r_{\text{ação}} = \alpha + \beta_{\text{ibov}}\, r_{\text{ibov}} + \beta_{\text{usd}}\, r_{\text{usd}} + \varepsilon$$

Os dados são os preços ajustados de 81 ações, o Ibovespa e o dólar PTAX de dezembro de 2019 a novembro de 2026, organizados no meu projeto [Lastro](https://gabrielricardo1.github.io/lastro/) a partir do COTAHIST da B3 e do Banco Central.

![Sensibilidade ao dólar](figures/dollar-sensitivity.png)

Suzano e Klabin, que vendem celulose em dólar, sobem cerca de 1% e 0,8% para cada 1% de alta do dólar na semana. Educação, construção, shoppings e concessões caem. Por setor, só materiais básicos e consumo não cíclico (puxado pelos frigoríficos) têm mediana positiva.

A regressão usa retornos semanais porque a PTAX é fixada por volta das 13h e a bolsa fecha às 17h. Com dados diários, a sensibilidade sai menor em módulo em três de cada quatro ações (mediana da razão de 0,63), porque o dólar foi medido no horário errado:

![Diário contra semanal](figures/daily-vs-weekly.png)

## Arquivos

| arquivo | conteúdo |
|---|---|
| [statistical-modeling.ipynb](statistical-modeling.ipynb) | a regressão do material revisada, mais a parte de mercado |
| [diagnostics.py](diagnostics.py) | filtro de IQR, valores fora da escala do país, VIF e regressão no Ibovespa e no dólar com erro-padrão de Newey-West |
| [market.py](market.py) | baixa e prepara os preços do site do Lastro |
| [test_diagnostics.py](test_diagnostics.py) | testes (filtro igual ao do curso, detecção de dígito perdido, recuperação de betas conhecidos, VIF contra o statsmodels) |
| `data/` | a base do curso e os preços usados no notebook |

## Como rodar

```
pip install -r ../../requirements.txt
python -m pytest
python market.py   # atualiza os preços a partir do site do Lastro
```

Projeto 6 do curso Matemática e Estatística Aplicada, da Data Science Academy.
