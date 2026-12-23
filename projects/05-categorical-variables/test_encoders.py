from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats.contingency import association
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder

import codificacao as cod

AQUI = Path(__file__).parent


def _base():
    return pd.read_csv(AQUI / 'dados' / 'vendas_curso.csv')


def test_one_hot_igual_ao_sklearn():
    df = _base()[['status_entrega', 'area_urbana', 'cliente_local']]
    meu = cod.OneHot().fit_transform(df)
    sk = OneHotEncoder(drop='first', sparse_output=False).fit_transform(df)
    assert np.array_equal(meu, sk)


def test_one_hot_nao_depende_do_lote():
    treino = pd.DataFrame({'c': ['a', 'b', 'c', 'a']})
    oh = cod.OneHot().fit(treino)
    # um lote só com 'c' e uma categoria nova: mesmas colunas do treino
    lote = oh.transform(pd.DataFrame({'c': ['c', 'z']}))
    assert lote.tolist() == [[0, 1], [0, 0]]
    assert oh.colunas() == ['c_b', 'c_c']


def test_ordinal_padrao_e_alfabetico_como_no_sklearn():
    df = _base()[['status_entrega']]
    assert np.array_equal(cod.Ordinal().fit_transform(df), OrdinalEncoder().fit_transform(df))


def test_ordinal_com_ordem_informada():
    df = pd.DataFrame({'s': ['Ruim', 'Bom', 'Medio']})
    x = cod.Ordinal({'s': ['Ruim', 'Medio', 'Bom']}).fit_transform(df)
    assert x.ravel().tolist() == [0, 2, 1]


def test_target_encoding_sem_vazamento():
    # uma categoria por linha: sem cross-fitting o valor seria o próprio alvo
    df = pd.DataFrame({'id': [f'i{k}' for k in range(200)]})
    y = np.random.default_rng(1).integers(0, 2, 200)
    vazado = cod.target_encoding_ingenuo(df, y, suavizacao=0)
    assert np.array_equal(vazado.ravel(), y)
    limpo = cod.TargetEncoding(suavizacao=0).fit_transform(df, y)
    # categorias que não aparecem nas outras dobras recebem a média da dobra
    assert np.corrcoef(limpo.ravel(), y)[0, 1] < 0.2


def test_target_encoding_suaviza_e_trata_categoria_nova():
    df = pd.DataFrame({'c': ['a'] * 2 + ['b'] * 98})
    y = np.r_[1, 1, np.zeros(98)]
    te = cod.TargetEncoding(suavizacao=10).fit(df, y)
    # 'a' tem média 1 em 2 linhas, mas é puxada para a média global (0,02)
    assert abs(te.medias_['c']['a'] - (2 + 10 * 0.02) / 12) < 1e-12
    assert te.transform(pd.DataFrame({'c': ['nova']}))[0, 0] == 0.02


def test_v_cramer_igual_ao_scipy():
    df = _base()
    tabela = pd.crosstab(df['status_entrega'], df['area_urbana']).to_numpy()
    assert np.isclose(cod.v_cramer(df['status_entrega'], df['area_urbana']),
                      association(tabela, method='cramer', correction=False))
