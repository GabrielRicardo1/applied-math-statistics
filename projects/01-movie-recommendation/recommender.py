"""Recomendação de filmes por similaridade de cosseno.

Cada filme vira um vetor de contagem de termos (sinopse, gêneros, palavras-chave,
três atores principais e diretor). Os filmes recomendados são os de vetor com
menor ângulo em relação ao filme escolhido.

Uso no terminal:
    python recomendador.py "The Dark Knight Rises"
    python recomendador.py "Batman" --ano 1989 -n 10
    python recomendador.py "Finding Nemo" --tfidf
"""
import argparse
import difflib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from nltk.stem.porter import PorterStemmer
from scipy import sparse
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer, TfidfTransformer

PASTA_DADOS = Path(__file__).parent / 'dados'
_stemmer = PorterStemmer()


def carregar(pasta=PASTA_DADOS):
    """Junta as duas bases pelo id do filme e tira os filmes sem sinopse."""
    filmes = pd.read_csv(pasta / 'dataset_filmes.csv.gz')
    elenco = pd.read_csv(pasta / 'dataset_elenco.csv.gz')
    df = filmes.merge(elenco.drop(columns='title'), left_on='id', right_on='movie_id', validate='one_to_one')
    df['ano'] = pd.to_datetime(df['release_date']).dt.year.astype('Int64')
    df = df[['movie_id', 'title', 'ano', 'overview', 'genres', 'keywords', 'cast', 'crew']]
    return df.dropna(subset=['overview']).reset_index(drop=True)


def nomes(texto, limite=None):
    # as colunas vêm como texto em JSON: '[{"id": 28, "name": "Action"}, ...]'
    return [item['name'] for item in json.loads(texto)][:limite]


def diretor(texto):
    return [item['name'] for item in json.loads(texto) if item['job'] == 'Director'][:1]


def colar(lista):
    # "Sam Worthington" vira um termo só; separado, "sam" juntaria todos os Sams do elenco
    return [nome.replace(' ', '').lower() for nome in lista]


def palavras(texto):
    # stop words saem antes do stemming: depois dele "this" vira "thi" e escapa da lista
    tokens = re.findall(r'[a-z]+', texto.lower())
    return [_stemmer.stem(t) for t in tokens if t not in ENGLISH_STOP_WORDS]


def montar_tags(df, colunas=('overview', 'genres', 'keywords', 'cast', 'crew')):
    partes = {
        'overview': lambda: df['overview'].map(palavras),
        'genres': lambda: df['genres'].map(nomes).map(colar),
        'keywords': lambda: df['keywords'].map(nomes).map(colar),
        'cast': lambda: df['cast'].map(lambda t: nomes(t, limite=3)).map(colar),
        'crew': lambda: df['crew'].map(diretor).map(colar),
    }
    tags = pd.Series([[] for _ in range(len(df))], index=df.index)
    for coluna in colunas:
        tags = tags + partes[coluna]()
    return tags.map(' '.join)


def normalizar_linhas(X):
    """Divide cada linha pela sua norma L2. Linha nula continua nula."""
    normas = np.sqrt(np.asarray(X.multiply(X).sum(axis=1))).ravel()
    normas[normas == 0] = 1
    return sparse.diags(1 / normas) @ X


class Recomendador:
    def __init__(self, max_termos=5000, ponderacao='contagem'):
        if ponderacao not in ('contagem', 'tfidf'):
            raise ValueError("ponderacao deve ser 'contagem' ou 'tfidf'")
        self.max_termos = max_termos
        self.ponderacao = ponderacao

    def ajustar(self, df, tags=None):
        self.filmes = df[['movie_id', 'title', 'ano']].reset_index(drop=True)
        tags = montar_tags(df) if tags is None else tags
        self.vetorizador = CountVectorizer(
            max_features=self.max_termos, tokenizer=str.split, token_pattern=None, lowercase=False
        )
        X = self.vetorizador.fit_transform(tags).astype(float)
        if self.ponderacao == 'tfidf':
            X = TfidfTransformer().fit_transform(X)
        self.X = X.tocsr()
        # com as linhas em norma 1, o cosseno entre dois filmes vira só o produto escalar
        self.X_unit = normalizar_linhas(self.X).tocsr()
        return self

    def similaridades(self, posicao):
        """Cosseno entre o filme da posição informada e todos os outros."""
        return (self.X_unit @ self.X_unit[posicao].T).toarray().ravel()

    def localizar(self, titulo, ano=None):
        titulos = self.filmes['title'].str.lower()
        achados = self.filmes.index[titulos == titulo.lower()]
        if ano is not None:
            achados = achados[self.filmes.loc[achados, 'ano'] == ano]
        if len(achados) == 1:
            return int(achados[0])
        if len(achados) > 1:
            anos = ', '.join(str(a) for a in self.filmes.loc[achados, 'ano'])
            raise LookupError(f'"{titulo}" tem mais de um filme ({anos}). Informe o ano.')
        parecidos = difflib.get_close_matches(titulo, self.filmes['title'], n=5, cutoff=0.6)
        dica = f' Talvez: {"; ".join(parecidos)}' if parecidos else ''
        raise LookupError(f'"{titulo}" não está na base.{dica}')

    def recomendar(self, titulo, n=5, ano=None):
        posicao = self.localizar(titulo, ano)
        sim = self.similaridades(posicao)
        sim[posicao] = -np.inf
        melhores = np.argsort(-sim, kind='stable')[:n]
        resultado = self.filmes.loc[melhores, ['title', 'ano']].copy()
        resultado['similaridade'] = sim[melhores].round(3)
        return resultado.reset_index(drop=True)


def main():
    parser = argparse.ArgumentParser(description='Recomenda filmes parecidos com o informado.')
    parser.add_argument('titulo', help='título do filme em inglês, como está na base do TMDB')
    parser.add_argument('-n', type=int, default=5, help='quantos filmes recomendar')
    parser.add_argument('--ano', type=int, help='ano de lançamento, para títulos repetidos')
    parser.add_argument('--tfidf', action='store_true', help='pondera os termos por TF-IDF em vez de contagem')
    args = parser.parse_args()

    modelo = Recomendador(ponderacao='tfidf' if args.tfidf else 'contagem').ajustar(carregar())
    try:
        print(modelo.recomendar(args.titulo, n=args.n, ano=args.ano).to_string(index=False))
    except LookupError as erro:
        raise SystemExit(erro)


if __name__ == '__main__':
    main()
