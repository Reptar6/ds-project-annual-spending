"""Assessment, seleccion y evaluacion final (fases 10 y 11)."""

from __future__ import annotations

from typing import Any

import pandas as pd


def cv_summary(results: pd.DataFrame) -> pd.DataFrame:
    """Tabla comparativa de metricas de CV por workflow."""
    raise NotImplementedError


def select_best(results: pd.DataFrame) -> str:
    """Elige el mejor workflow SOLO con metricas de validacion cruzada."""
    raise NotImplementedError


def final_fit_and_test(name: str) -> dict[str, Any]:
    """Reajusta con todo el training y evalua en test. Se ejecuta una vez.

    Devuelve metricas de test junto a las de assessment para poder razonar
    sobre el sobreajuste.
    """
    raise NotImplementedError
