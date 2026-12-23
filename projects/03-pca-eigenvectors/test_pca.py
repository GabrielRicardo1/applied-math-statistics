from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA as PCA_sklearn
from sklearn.preprocessing import StandardScaler

from pca import PCA

dados = pd.read_csv(Path(__file__).parent / 'dados' / 'linhagens_pulmao.csv', index_col=0).to_numpy(dtype=float)


def test_variancia_explicada_igual_ao_sklearn():
    meu = PCA(padronizar=False).fit(dados)
    sk = PCA_sklearn().fit(dados)
    assert np.allclose(meu.variancia_explicada[:len(sk.explained_variance_ratio_)], sk.explained_variance_ratio_)


def test_projecao_igual_ao_sklearn_a_menos_do_sinal():
    # StandardScaler divide pelo desvio com ddof=0; a minha classe usa ddof=1
    Z = StandardScaler().fit_transform(dados) * np.sqrt((len(dados) - 1) / len(dados))
    meu = PCA(n_componentes=5).fit_transform(dados)
    sk = PCA_sklearn(n_components=5).fit_transform(Z)
    assert np.allclose(np.abs(meu), np.abs(sk))


def test_autovetores_ortonormais():
    V = PCA().fit(dados).componentes
    assert np.allclose(V.T @ V, np.eye(V.shape[1]))


def test_menos_amostras_que_variaveis_zera_autovalores():
    # 40 linhas e 49 colunas: posto 39, então 10 autovalores são zero
    m = PCA().fit(dados)
    assert (m.autovalores < 1e-9 * m.autovalores[0]).sum() == 10


def test_reconstrucao_com_todos_os_componentes():
    m = PCA().fit(dados)
    assert np.allclose(m.inverse_transform(m.transform(dados)), dados)


def test_n_para():
    m = PCA()
    m.variancia_explicada = np.array([0.5, 0.3, 0.15, 0.05])
    assert m.n_para(0.8) == 2
    assert m.n_para(0.81) == 3
