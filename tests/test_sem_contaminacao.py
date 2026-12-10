"""Testes das garantias anti-contaminacao.

Sao as invariantes que sustentam a leitura dos resultados. Se qualquer um
destes quebrar, as metricas do projeto deixam de significar o que dizem.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from energia import features as ft
from energia.avaliacao import metricas
from energia.config import REGIAO_INMET_PARA_SUBSISTEMA
from energia.features import ALVO
from energia.modelo import ModeloClimatico


@pytest.fixture
def df_sintetico():
    datas = pd.date_range("2024-01-01", periods=60, freq="D")
    linhas = []
    for sub in ("N", "SE"):
        rng = np.random.default_rng(hash(sub) % 1000)
        linhas.append(pd.DataFrame({
            "din_instante": datas,
            "id_subsistema": sub,
            ALVO: rng.uniform(5000, 6000, len(datas)),
            "temp_mean": rng.uniform(20, 30, len(datas)),
            "temp_max": rng.uniform(28, 36, len(datas)),
            "temp_min": rng.uniform(14, 22, len(datas)),
            "graus_refrig": rng.uniform(0, 6, len(datas)),
        }))
    return pd.concat(linhas, ignore_index=True)


# --- a garantia central -----------------------------------------------------

def test_modelo_usa_so_calendario_e_clima(df_sintetico):
    feats = ft.features_do_modo("climatico", df_sintetico)
    assert set(feats) <= set(ft.CALENDARIO + ft.CLIMA)
    assert ALVO not in feats
    assert not any("carga" in f or "industrial" in f for f in feats)


def test_features_nao_mudam_quando_a_carga_muda(df_sintetico):
    """Se alguma feature lesse a carga (de ontem, do ano anterior...), mudaria."""
    base = ft._clima_derivado(ft._calendario(df_sintetico.copy()))
    outra = df_sintetico.copy()
    outra[ALVO] = outra[ALVO] * 3 + 12345
    alterada = ft._clima_derivado(ft._calendario(outra))
    feats = ft.features_do_modo("climatico", base)
    pd.testing.assert_frame_equal(base[feats], alterada[feats])


def test_previsao_nao_muda_quando_a_carga_do_teste_muda(df_sintetico):
    """A previsao do teste nao pode depender da carga observada do teste."""
    df = ft._clima_derivado(ft._calendario(df_sintetico.copy()))
    df = df[df["id_subsistema"] == "SE"].reset_index(drop=True)
    treino, teste = df.iloc[:40], df.iloc[40:].copy()
    feats = ft.features_do_modo("climatico", df)
    m = ModeloClimatico(feats, n_estimators=20).fit(treino)
    p1 = m.predict(teste)
    teste[ALVO] = 0.0
    np.testing.assert_allclose(p1, m.predict(teste))


# --- mapeamento de regiao ---------------------------------------------------

def test_centro_oeste_vai_para_o_subsistema_sudeste():
    """Sem isto as 96 estacoes do CO ficam orfas e somem no merge."""
    assert REGIAO_INMET_PARA_SUBSISTEMA["CO"] == "SE"
    assert set(REGIAO_INMET_PARA_SUBSISTEMA.values()) == {"N", "NE", "S", "SE"}


# --- metricas ---------------------------------------------------------------

def test_metricas_previsao_perfeita():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    m = metricas(y, y)
    assert m["mae"] == pytest.approx(0.0)
    assert m["r2"] == pytest.approx(1.0)
    assert m["n"] == 4


def test_metricas_ignoram_nan():
    y = np.array([1.0, 2.0, np.nan, 4.0])
    p = np.array([1.0, 2.0, 3.0, 4.0])
    assert metricas(y, p)["n"] == 3
