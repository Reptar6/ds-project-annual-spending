"""Correcciones pre-split: SOLO errores evidentes de una observacion concreta.

El guion las autoriza antes de dividir los datos porque no se calculan a partir
del resto de la muestra: unidades equivocadas, codigos centinela de un sensor,
valores imposibles, tipos mal inferidos. Son deterministas -el mismo registro
da el mismo resultado lo acompanen las filas que lo acompanen-, asi que no
pueden filtrar informacion del test al training.

Lo que SI se estima de los datos -imputacion, escalado, transformaciones,
agrupacion de niveles poco frecuentes, winsorizacion por percentiles- NO va
aqui. Va en `features.preprocess`, dentro del remuestreo.

Nota sobre `id_cliente`: no se descarta en esta fase. Sigue siendo util para
rastrear un registro hasta el final. Queda fuera del modelo porque el
preprocesador selecciona columnas por nombre desde `conf/data.yaml`, no porque
se haya borrado. `drop_non_features()` esta disponible cuando haga falta.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype

from annual_spending.config import load_conf
from annual_spending.data.load import interim_path


def apply_record_fixes(df: pd.DataFrame) -> pd.DataFrame:
    """Aplica `conf/data.yaml:record_errors` y devuelve una copia corregida.

    Los valores afectados se convierten en NaN, no se imputan: convertirlos en
    perdidos es reconocer que no se sabe su valor. Imputarlos es estimarlo, y
    eso pertenece al remuestreo.
    """
    conf = load_conf("data").get("record_errors") or {}
    out = df.copy()

    for col, sentinels in (conf.get("sentinel_values") or {}).items():
        if col not in out.columns:
            continue
        out[col] = out[col].mask(out[col].isin(list(sentinels)))

    for col, bounds in (conf.get("impossible_values") or {}).items():
        if col not in out.columns or not is_numeric_dtype(out[col]):
            continue
        low, high = bounds.get("min"), bounds.get("max")
        if low is not None:
            out[col] = out[col].mask(out[col] < low)
        if high is not None:
            out[col] = out[col].mask(out[col] > high)

    return out


def describe_fixes(before: pd.DataFrame, after: pd.DataFrame) -> pd.DataFrame:
    """Que cambio exactamente. Una fila por variable afectada.

    Esta tabla va al informe: documenta cada correccion con su recuento, que es
    lo que el guion pide justificar.
    """
    rows = []
    for col in before.columns:
        if col not in after.columns:
            continue
        became_na = before[col].notna() & after[col].isna()
        n = int(became_na.sum())
        if not n:
            continue
        rows.append(
            {
                "variable": col,
                "n_corregidos": n,
                "pct": round(100 * n / len(before), 3),
                "valores": sorted(
                    pd.Series(before.loc[became_na, col]).astype("object").unique().tolist()
                )[:10],
            }
        )
    return pd.DataFrame(rows, columns=["variable", "n_corregidos", "pct", "valores"])


def quality_report(df: pd.DataFrame) -> pd.DataFrame:
    """Tabla por variable: rol, tipo, perdidos, cardinalidad, rango.

    Es la base del notebook 01 y de la seccion "Descripcion de los datos".
    """
    conf = load_conf("data")
    features = conf["features"]
    roles = {conf["target"]: "objetivo"}
    roles |= {c: "descartada" for c in conf.get("drop", [])}
    roles |= {c: "numerica" for c in features.get("numeric", [])}
    roles |= {c: "nominal" for c in features.get("nominal", [])}
    roles |= {c: "ordinal" for c in (features.get("ordinal") or {})}

    rows = []
    for col in df.columns:
        s = df[col]
        n_na = int(s.isna().sum())
        row = {
            "variable": col,
            "rol": roles.get(col, "sin declarar"),
            "dtype": str(s.dtype),
            "n_perdidos": n_na,
            "pct_perdidos": round(100 * n_na / len(s), 2),
            "n_unicos": int(s.nunique(dropna=True)),
            "min": np.nan,
            "mediana": np.nan,
            "max": np.nan,
            "niveles": "",
        }
        if is_numeric_dtype(s):
            row |= {"min": s.min(), "mediana": s.median(), "max": s.max()}
        else:
            levels = pd.Series(s).astype("object").dropna().unique().tolist()
            row["niveles"] = " | ".join(map(str, levels[:6])) + (
                " ..." if len(levels) > 6 else ""
            )
        rows.append(row)

    return pd.DataFrame(rows)


def drop_non_features(df: pd.DataFrame) -> pd.DataFrame:
    """Quita las columnas declaradas en `conf/data.yaml:drop`."""
    cols = [c for c in load_conf("data").get("drop", []) if c in df.columns]
    return df.drop(columns=cols)


def write_interim(df: pd.DataFrame, path: Path | None = None) -> Path:
    """Escribe el dataset corregido en `data/interim/`."""
    target = path or interim_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(target, index=False)
    return target
