"""Preprocesamiento como `ColumnTransformer` (fase 6).

Todo lo que aqui se define se ajusta DENTRO de cada particion del remuestreo.
Esa es la garantia contra el data leakage que exige el guion.

Tres ramas, porque los tres tipos de predictor necesitan tratos distintos:
  - numericas: imputacion + transformacion + escalado
  - nominales : imputacion + agrupacion de niveles raros + one-hot
  - ordinales : imputacion + OrdinalEncoder respetando el orden declarado
"""

from __future__ import annotations

from sklearn.compose import ColumnTransformer


def build_preprocessor(variant: str = "default") -> ColumnTransformer:
    """Construye el preprocesador.

    `variant` selecciona una receta de `conf/models.yaml:preprocessing` y se
    combina con cada algoritmo: el guion pide un pipeline por combinacion de
    preprocesamiento y algoritmo (fase 8).

    Variantes declaradas:
      - "default"        : imputa. Obligatoria para elastic_net y svr.
      - "tree_native_nan": no imputa. Solo para random_forest y xgboost, que
                           aceptan NaN de forma nativa. Compararla con
                           "default" responde si imputar aporta algo aqui.
    """
    raise NotImplementedError
