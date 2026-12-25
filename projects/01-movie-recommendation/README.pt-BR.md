# Recomendação de filmes com vetores

[English](README.md) · **Português**

Quão bem dá para recomendar filmes parecidos com um filme escolhido usando só o conteúdo dele: sinopse, gêneros, palavras-chave, os três atores principais e o diretor?

Cada filme vira um vetor de contagem de termos num espaço de 5.000 dimensões, e os recomendados são os vetores com menor ângulo em relação ao filme escolhido (similaridade de cosseno).

```
$ python recommender.py "The Godfather"
                   title  year  similarity
  The Godfather: Part II  1974       0.390
              Blood Ties  2013       0.302
              Easy Money  2010       0.292
             Nine Queens  2000       0.267
Amidst the Devil's Wings  2014       0.253
```

## Problemas no código do curso

Seguindo o roteiro das aulas, encontrei três problemas no código original:

1. Junção pela coluna de título. Há títulos repetidos na base (dois *Batman*, dois *The Host*, dois *Out of the Blue*), e o merge cria 6 linhas com elenco trocado. Juntei pelo id do filme, com `validate='one_to_one'`.
2. Stemming antes das stop words. Depois do stemming, *this* vira *thi*, *was* vira *wa*, e a lista de stop words não reconhece mais. Inverti a ordem.
3. Índice usado como posição. Depois do `dropna`, o rótulo do índice deixa de ser a posição do filme na matriz de similaridade. Para 45% dos filmes a função devolvia as recomendações de outro filme: *The Godfather* recebia as de *Flashdance*. Os três últimos filmes da base davam erro.

![Deslocamento do índice](figures/index-shift.png)

## Resultados

Sem histórico de usuários não há gabarito. Para ter um número, tirei os gêneros das tags e contei quantas recomendações dividem pelo menos um gênero com o filme de origem.

![Avaliação](figures/genre-evaluation.png)

- Sorteando 5 filmes, 50% já dividem algum gênero. Esse é o piso.
- O bug do índice custa quase 7 pontos: o pipeline do curso fica em 62,8%, e em 69,7% com o índice corrigido. A minha versão, com contagem, fica em 69,4%, um empate.
- A distância euclidiana fica abaixo do sorteio: com contagens, ela aproxima filmes de texto curto, não de mesmo assunto.
- TF-IDF ganha 1,7 ponto, mas nos exemplos o efeito é misto. Ficou como opção (`--tfidf`).

![Cosseno e distância euclidiana](figures/euclidean-vs-cosine.png)

## Arquivos

| arquivo | conteúdo |
|---|---|
| [movie-recommendation.ipynb](movie-recommendation.ipynb) | o projeto completo, seguindo a ordem das aulas |
| [recommender.py](recommender.py) | leitura, preparo do texto, vetorização e recomendação; também roda no terminal |
| [test_recommender.py](test_recommender.py) | testes (cosseno contra o sklearn, os três problemas acima, busca por título) |
| `data/` | *TMDB 5000 Movie Dataset*, compactado |

## Como rodar

```
pip install -r ../../requirements.txt
python recommender.py "Jurassic World"
python recommender.py "Batman" --year 1989 -n 10
python recommender.py "Finding Nemo" --tfidf
python -m pytest
```

Projeto 1 do curso Matemática e Estatística Aplicada, da Data Science Academy.
