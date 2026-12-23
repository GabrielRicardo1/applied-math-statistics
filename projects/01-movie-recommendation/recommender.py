"""Movie recommendation by cosine similarity.

Each movie becomes a term-count vector (overview, genres, keywords, top three
cast members and director). The recommended movies are the ones whose vector
has the smallest angle to the chosen movie.

Command line:
    python recommender.py "The Dark Knight Rises"
    python recommender.py "Batman" --year 1989 -n 10
    python recommender.py "Finding Nemo" --tfidf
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

DATA_DIR = Path(__file__).parent / 'data'
_stemmer = PorterStemmer()


def load(folder=DATA_DIR):
    """Joins the two tables on the movie id and drops movies without an overview."""
    movies = pd.read_csv(folder / 'dataset_movies.csv.gz')
    credits = pd.read_csv(folder / 'dataset_credits.csv.gz')
    df = movies.merge(credits.drop(columns='title'), left_on='id', right_on='movie_id', validate='one_to_one')
    df['year'] = pd.to_datetime(df['release_date']).dt.year.astype('Int64')
    df = df[['movie_id', 'title', 'year', 'overview', 'genres', 'keywords', 'cast', 'crew']]
    return df.dropna(subset=['overview']).reset_index(drop=True)


def names(text, limit=None):
    # the columns come as JSON text: '[{"id": 28, "name": "Action"}, ...]'
    return [item['name'] for item in json.loads(text)][:limit]


def director(text):
    return [item['name'] for item in json.loads(text) if item['job'] == 'Director'][:1]


def squash(items):
    # "Sam Worthington" becomes a single term; split, "sam" would lump together every Sam in the cast
    return [name.replace(' ', '').lower() for name in items]


def words(text):
    # stop words go before stemming: after it "this" becomes "thi" and slips past the list
    tokens = re.findall(r'[a-z]+', text.lower())
    return [_stemmer.stem(t) for t in tokens if t not in ENGLISH_STOP_WORDS]


def build_tags(df, columns=('overview', 'genres', 'keywords', 'cast', 'crew')):
    parts = {
        'overview': lambda: df['overview'].map(words),
        'genres': lambda: df['genres'].map(names).map(squash),
        'keywords': lambda: df['keywords'].map(names).map(squash),
        'cast': lambda: df['cast'].map(lambda t: names(t, limit=3)).map(squash),
        'crew': lambda: df['crew'].map(director).map(squash),
    }
    tags = pd.Series([[] for _ in range(len(df))], index=df.index)
    for column in columns:
        tags = tags + parts[column]()
    return tags.map(' '.join)


def normalize_rows(X):
    """Divides each row by its L2 norm. An all-zero row stays all zero."""
    norms = np.sqrt(np.asarray(X.multiply(X).sum(axis=1))).ravel()
    norms[norms == 0] = 1
    return sparse.diags(1 / norms) @ X


class Recommender:
    def __init__(self, max_terms=5000, weighting='count'):
        if weighting not in ('count', 'tfidf'):
            raise ValueError("weighting must be 'count' or 'tfidf'")
        self.max_terms = max_terms
        self.weighting = weighting

    def fit(self, df, tags=None):
        self.movies = df[['movie_id', 'title', 'year']].reset_index(drop=True)
        tags = build_tags(df) if tags is None else tags
        self.vectorizer = CountVectorizer(
            max_features=self.max_terms, tokenizer=str.split, token_pattern=None, lowercase=False
        )
        X = self.vectorizer.fit_transform(tags).astype(float)
        if self.weighting == 'tfidf':
            X = TfidfTransformer().fit_transform(X)
        self.X = X.tocsr()
        # with unit-norm rows, the cosine between two movies is just the dot product
        self.X_unit = normalize_rows(self.X).tocsr()
        return self

    def similarities(self, position):
        """Cosine between the movie at the given position and every other movie."""
        return (self.X_unit @ self.X_unit[position].T).toarray().ravel()

    def locate(self, title, year=None):
        titles = self.movies['title'].str.lower()
        found = self.movies.index[titles == title.lower()]
        if year is not None:
            found = found[self.movies.loc[found, 'year'] == year]
        if len(found) == 1:
            return int(found[0])
        if len(found) > 1:
            years = ', '.join(str(a) for a in self.movies.loc[found, 'year'])
            raise LookupError(f'"{title}" matches more than one movie ({years}). Pass the year.')
        close = difflib.get_close_matches(title, self.movies['title'], n=5, cutoff=0.6)
        hint = f' Did you mean: {"; ".join(close)}' if close else ''
        raise LookupError(f'"{title}" is not in the dataset.{hint}')

    def recommend(self, title, n=5, year=None):
        position = self.locate(title, year)
        sim = self.similarities(position)
        sim[position] = -np.inf
        best = np.argsort(-sim, kind='stable')[:n]
        result = self.movies.loc[best, ['title', 'year']].copy()
        result['similarity'] = sim[best].round(3)
        return result.reset_index(drop=True)


def main():
    parser = argparse.ArgumentParser(description='Recommends movies similar to the one given.')
    parser.add_argument('title', help='movie title in English, as it appears in the TMDB dataset')
    parser.add_argument('-n', type=int, default=5, help='how many movies to recommend')
    parser.add_argument('--year', type=int, help='release year, for repeated titles')
    parser.add_argument('--tfidf', action='store_true', help='weight terms by TF-IDF instead of raw counts')
    args = parser.parse_args()

    model = Recommender(weighting='tfidf' if args.tfidf else 'count').fit(load())
    try:
        print(model.recommend(args.title, n=args.n, year=args.year).to_string(index=False))
    except LookupError as error:
        raise SystemExit(error)


if __name__ == '__main__':
    main()
