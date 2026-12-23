import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from sklearn.metrics.pairwise import cosine_similarity

import recommender as rec


@pytest.fixture(scope='module')
def model():
    return rec.Recommender().fit(rec.load())


def test_cosine_matches_sklearn():
    A = np.random.default_rng(0).integers(0, 3, (50, 20)).astype(float)
    A[3] = 0   # an all-zero row must not turn into a division by zero
    X = sparse.csr_matrix(A)
    Xu = rec.normalize_rows(X)
    assert np.allclose((Xu @ Xu.T).toarray(), cosine_similarity(X))


def test_stop_words_removed_before_stemming():
    assert rec.words('This was because of his family') == ['famili']


def test_dataset_without_mixed_up_titles():
    df = rec.load()
    assert df['movie_id'].is_unique
    assert len(df) == 4800
    assert df.index.equals(pd.RangeIndex(len(df)))


def test_movie_after_the_dropped_rows(model):
    # in the original code the index label pointed to Flashdance
    assert 'The Godfather: Part II' in model.recommend('The Godfather')['title'].values


def test_does_not_recommend_the_movie_itself(model):
    assert 'Avatar' not in model.recommend('Avatar', n=10)['title'].values


def test_repeated_title_asks_for_year(model):
    with pytest.raises(LookupError, match='1989'):
        model.recommend('Batman')
    assert len(model.recommend('Batman', year=1966)) == 5


def test_suggests_similar_title(model):
    with pytest.raises(LookupError, match='Toy Story'):
        model.recommend('Toy Storyy')
