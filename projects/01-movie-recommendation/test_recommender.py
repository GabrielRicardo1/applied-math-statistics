import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from sklearn.metrics.pairwise import cosine_similarity

import recomendador as rec


@pytest.fixture(scope='module')
def modelo():
    return rec.Recomendador().ajustar(rec.carregar())


def test_cosseno_igual_ao_sklearn():
    A = np.random.default_rng(0).integers(0, 3, (50, 20)).astype(float)
    A[3] = 0   # linha nula não pode virar divisão por zero
    X = sparse.csr_matrix(A)
    Xu = rec.normalizar_linhas(X)
    assert np.allclose((Xu @ Xu.T).toarray(), cosine_similarity(X))


def test_stop_words_saem_antes_do_stemming():
    assert rec.palavras('This was because of his family') == ['famili']


def test_base_sem_titulos_misturados():
    df = rec.carregar()
    assert df['movie_id'].is_unique
    assert len(df) == 4800
    assert df.index.equals(pd.RangeIndex(len(df)))


def test_filme_depois_das_linhas_removidas(modelo):
    # no código original o rótulo do índice apontava para Flashdance
    assert 'The Godfather: Part II' in modelo.recomendar('The Godfather')['title'].values


def test_nao_recomenda_o_proprio_filme(modelo):
    assert 'Avatar' not in modelo.recomendar('Avatar', n=10)['title'].values


def test_titulo_repetido_pede_ano(modelo):
    with pytest.raises(LookupError, match='1989'):
        modelo.recomendar('Batman')
    assert len(modelo.recomendar('Batman', ano=1966)) == 5


def test_sugere_titulo_parecido(modelo):
    with pytest.raises(LookupError, match='Toy Story'):
        modelo.recomendar('Toy Storyy')
