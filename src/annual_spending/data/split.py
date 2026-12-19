"""Division en training y test (fase 5). Se ejecuta una vez y se congela."""

from __future__ import annotations

import pandas as pd


def make_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split con semilla fija, estratificado por cuantiles del target.

    El target es continuo, asi que se estratifica sobre sus bins
    (`config.yaml:split.stratify_bins`) para que ambos conjuntos cubran el
    mismo rango de gasto.
    """
    raise NotImplementedError


def write_split(train: pd.DataFrame, test: pd.DataFrame) -> None:
    """Escribe train.csv y test.csv en `data/processed/`."""
    raise NotImplementedError
