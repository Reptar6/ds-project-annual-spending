"""Tuneado de hiperparametros con validacion cruzada repetida (fase 9)."""

from __future__ import annotations

from typing import Any

import pandas as pd


def tune(name: str, train: pd.DataFrame) -> dict[str, Any]:
    """Busca hiperparametros para un candidato y devuelve resultados de CV.

    La estrategia de busqueda sale de `conf/models.yaml:search` y debe quedar
    justificada en el informe.
    """
    raise NotImplementedError


def tune_all(train: pd.DataFrame) -> pd.DataFrame:
    """Tunea todos los candidatos activos. Una fila por workflow."""
    raise NotImplementedError
