"""Lectura tipada del CSV y validacion del contrato de `conf/data.yaml`.

Dos ideas sostienen este modulo:

1. **El tipado vive en un solo sitio.** `apply_schema()` se aplica igual al
   crudo, al intermedio y a las particiones, asi que un ordinal es el mismo
   `Categorical` ordenado en todas partes. Si se leyera como texto plano, el
   orden se perderia y el preprocesamiento posterior seria incorrecto.

2. **El contrato se verifica al leer, no al fallar un modelo tres fases
   despues.** `load_raw()` compara el fichero con `conf/data.yaml` y levanta
   `ContractError` con la lista completa de discrepancias.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from annual_spending.config import load_conf, path_of


class ContractError(ValueError):
    """El fichero no cumple lo declarado en `conf/data.yaml`."""


# --------------------------------------------------------------------------- #
# Tipado
# --------------------------------------------------------------------------- #


def apply_schema(df: pd.DataFrame) -> pd.DataFrame:
    """Devuelve una copia tipada segun `conf/data.yaml:features`.

    - numericas: se fuerzan a numero; un valor no convertible aborta con un
      mensaje que nombra la columna y los valores culpables, porque eso es
      justo lo que habria que declarar en `record_errors`.
    - nominales : `category` sin orden.
    - ordinales : `category` CON orden, el de la lista del YAML.
    """
    conf = load_conf("data")
    features = conf["features"]
    out = df.copy()

    for col in features.get("numeric", []) + [conf["target"]]:
        if col in out.columns:
            out[col] = _to_numeric(out[col], col)

    for col in features.get("nominal", []):
        if col in out.columns:
            out[col] = out[col].astype("category")

    for col, levels in (features.get("ordinal") or {}).items():
        if col in out.columns:
            out[col] = out[col].astype(
                pd.CategoricalDtype(categories=list(levels), ordered=True)
            )

    return out


def _to_numeric(s: pd.Series, col: str) -> pd.Series:
    try:
        return pd.to_numeric(s)
    except (ValueError, TypeError) as exc:
        offenders = pd.to_numeric(s, errors="coerce").isna() & s.notna()
        sample = s[offenders].unique()[:5].tolist()
        raise ContractError(
            f"'{col}' esta declarada como numerica pero contiene valores no "
            f"convertibles: {sample}. Si son codigos de error, declaralos en "
            f"conf/data.yaml:record_errors.sentinel_values."
        ) from exc


# --------------------------------------------------------------------------- #
# Validacion del contrato
# --------------------------------------------------------------------------- #


def contract_problems(df: pd.DataFrame) -> list[str]:
    """Lista las discrepancias entre el DataFrame y `conf/data.yaml`.

    Lista vacia significa que el fichero es el esperado. Se devuelve en vez de
    levantar para poder revisarla con calma desde el notebook 01.
    """
    conf = load_conf("data")
    features = conf["features"]
    problems: list[str] = []

    declared = (
        set(features.get("numeric", []))
        | set(features.get("nominal", []))
        | set(features.get("ordinal") or {})
        | set(conf.get("drop", []))
        | {conf["target"]}
    )
    actual = set(df.columns)

    if missing := sorted(declared - actual):
        problems.append(f"declaradas en el YAML pero ausentes del CSV: {missing}")
    if extra := sorted(actual - declared):
        problems.append(f"presentes en el CSV pero sin declarar: {extra}")

    expected_rows = conf.get("n_rows_expected")
    if expected_rows is not None and len(df) != expected_rows:
        problems.append(f"filas: {len(df)}, se esperaban {expected_rows}")

    expected_cols = conf.get("n_cols_expected")
    if expected_cols is not None and df.shape[1] != expected_cols:
        problems.append(f"columnas: {df.shape[1]}, se esperaban {expected_cols}")

    for col, levels in (features.get("ordinal") or {}).items():
        if col not in df.columns:
            continue
        # Tras apply_schema, un nivel no declarado se convierte en NaN: se
        # compara contra el original para no dar por bueno lo que se perdio.
        seen = set(pd.Series(df[col]).astype("object").dropna().unique())
        if unknown := sorted(seen - set(levels)):
            problems.append(f"'{col}' tiene niveles no declarados: {unknown}")

    return problems


def validate_contract(df: pd.DataFrame) -> None:
    """Levanta `ContractError` si hay discrepancias."""
    if problems := contract_problems(df):
        raise ContractError(
            "El fichero no cumple conf/data.yaml:\n  - " + "\n  - ".join(problems)
        )


# --------------------------------------------------------------------------- #
# Lectura
# --------------------------------------------------------------------------- #


def raw_path() -> Path:
    return path_of("raw") / load_conf("data")["source_file"]


def interim_path() -> Path:
    return path_of("interim") / load_conf("data")["source_file"].replace("raw_", "", 1)


def load_raw(path: Path | None = None, *, validate: bool = True) -> pd.DataFrame:
    """Lee el CSV original, tipado y verificado contra el contrato.

    Fiel al fichero: no corrige nada ni descarta columnas. Las correcciones
    son cosa de `clean.apply_record_fixes`.
    """
    conf = load_conf("data")
    df = pd.read_csv(
        path or raw_path(),
        sep=conf.get("separator", ","),
        decimal=conf.get("decimal", "."),
        encoding=conf.get("encoding", "utf-8"),
    )
    if validate:
        validate_contract(df)
    return apply_schema(df)


def load_interim(path: Path | None = None) -> pd.DataFrame:
    """Lee el dataset ya corregido (salida de `clean.write_interim`)."""
    target = path or interim_path()
    if not target.exists():
        raise FileNotFoundError(
            f"No existe {target}. Generalo con el notebook 04 o con "
            f"`clean.write_interim(clean.apply_record_fixes(load_raw()))`."
        )
    return apply_schema(pd.read_csv(target))


def load_split() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Devuelve (train, test) desde `data/processed/`.

    El test se lee UNA SOLA VEZ, en el notebook 08. Cualquier decision tomada
    con el invalida la evaluacion final.
    """
    processed = path_of("processed")
    train, test = processed / "train.csv", processed / "test.csv"
    for p in (train, test):
        if not p.exists():
            raise FileNotFoundError(f"No existe {p}. Generalo con el notebook 06.")
    return apply_schema(pd.read_csv(train)), apply_schema(pd.read_csv(test))


def feature_columns() -> dict[str, Any]:
    """Atajo para los notebooks: las tres listas de predictores."""
    features = load_conf("data")["features"]
    return {
        "numeric": list(features.get("numeric", [])),
        "nominal": list(features.get("nominal", [])),
        "ordinal": list((features.get("ordinal") or {}).keys()),
    }
