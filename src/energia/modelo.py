"""Modelo de previsao de carga a partir de clima e calendario.

ModeloClimatico
    Nenhuma entrada derivada de carga observada: nem a carga de ontem, nem a
    do ano anterior, nem o consumo industrial (componente da propria carga).
    A carga e decomposta em

        carga = nivel_base + resposta_climatica

    O nivel_base e a carga media do periodo de treino (uma constante). O
    XGBoost modela so o desvio em torno dela a partir de clima e calendario.
    Consequencia honesta: o modelo nao enxerga crescimento de carga entre o
    ano de treino e o de previsao -- esse vies aparece nas metricas.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from .features import ALVO

PARAMS_XGB = dict(n_estimators=600, learning_rate=0.05, max_depth=5,
                  subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
                  reg_lambda=1.0, n_jobs=-1, random_state=42)


class ModeloClimatico:
    """Nivel base (media do treino) + resposta climatica (XGBoost)."""

    modo = "climatico"

    def __init__(self, features: list[str], **kw):
        self.features = list(features)
        self.residuo = XGBRegressor(**{**PARAMS_XGB, **kw})
        self.media_treino: float | None = None

    def fit(self, df: pd.DataFrame) -> "ModeloClimatico":
        y = df[ALVO].to_numpy()
        self.media_treino = float(y.mean())
        self.residuo.fit(df[self.features], y - self.media_treino)
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        base, clima = self.decompor(df)
        return base + clima

    def decompor(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Separa a previsao em (nivel base, resposta climatica).

        A soma das duas e a previsao. Serve para mostrar na interface quanto o
        clima e o calendario somam ou tiram da carga media.
        """
        base = np.full(len(df), self.media_treino)
        return base, self.residuo.predict(df[self.features])

    def importancia(self, df: pd.DataFrame) -> pd.Series:
        return pd.Series(self.residuo.feature_importances_,
                         index=self.features).sort_values(ascending=False)


def construir(modo: str, features: list[str], **kw):
    if modo == "climatico":
        return ModeloClimatico(features, **kw)
    raise ValueError(f"modo desconhecido: {modo}")
