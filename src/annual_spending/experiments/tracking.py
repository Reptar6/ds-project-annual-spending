"""Tabla acumulada de corridas: `reports/tables/experiments.csv`.

El guion exige que cada decision este justificada. Esta tabla es la evidencia:
cuando en la exposicion pregunten por que se descarto un algoritmo, la
respuesta se lee, no se recuerda.

Division de responsabilidades: `models.evaluate` CALCULA metricas, este modulo
las PERSISTE. No se mezclan, para que cada parte sea testeable por separado.

Salvaguarda central: solo puede existir UNA fila con `stage="final_test"`.
Asi, "el test se usa una sola vez" deja de ser una promesa narrativa y pasa a
ser una invariante que `tests/test_experiments.py` verifica.
"""

from __future__ import annotations

import json
import subprocess
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import pandas as pd

from annual_spending.config import ROOT, load_conf, path_of, seed

#: Columnas fijas. Las metricas se anaden como columnas propias (rmse_mean...).
BASE_COLUMNS: list[str] = [
    "run_id",
    "timestamp",
    "stage",
    "model",
    "preprocessor_variant",
    "params_json",
    "n_splits",
    "n_repeats",
    "seed",
    "fit_time_mean",
    "sklearn_version",
    "git_commit",
    "notes",
]

STAGES = ("cv", "final_test")

#: Nombres cortos para los scorers de sklearn. El prefijo `neg_` se elimina y
#: el signo se invierte, para que la tabla se lea sin tener que interpretarlo.
SCORER_ALIASES: dict[str, str] = {
    "neg_root_mean_squared_error": "rmse",
    "neg_mean_squared_error": "mse",
    "neg_mean_absolute_error": "mae",
    "neg_mean_absolute_percentage_error": "mape",
    "neg_median_absolute_error": "medae",
    "r2": "r2",
    "score": "score",
}


class FinalTestAlreadyLogged(RuntimeError):
    """Se intento registrar una segunda evaluacion sobre el conjunto de test."""


def experiments_path() -> Path:
    """Ruta de la tabla de experimentos."""
    return path_of("tables") / "experiments.csv"


# --------------------------------------------------------------------------- #
# Lectura
# --------------------------------------------------------------------------- #


def load_experiments(path: Path | None = None) -> pd.DataFrame:
    """Lee la tabla. Devuelve un DataFrame vacio si aun no existe."""
    path = path or experiments_path()
    if not path.exists():
        return pd.DataFrame(columns=BASE_COLUMNS)
    return pd.read_csv(path)


def leaderboard(
    metric: str = "rmse_mean",
    stage: str = "cv",
    ascending: bool = True,
    path: Path | None = None,
) -> pd.DataFrame:
    """Ranking de workflows por una metrica, para incrustar en el informe.

    Por defecto ordena por RMSE de validacion cruzada. `ascending=False` para
    metricas donde mas es mejor (r2).
    """
    df = load_experiments(path)
    if df.empty:
        return df
    df = df[df["stage"] == stage]
    if metric not in df.columns:
        raise KeyError(f"'{metric}' no esta en la tabla ({sorted(df.columns)})")
    cols = [c for c in ("model", "preprocessor_variant", metric, "fit_time_mean",
                        "params_json", "run_id") if c in df.columns]
    return df.sort_values(metric, ascending=ascending)[cols].reset_index(drop=True)


def assert_single_final_test(path: Path | None = None) -> None:
    """Falla si hay mas de una evaluacion sobre el test.

    Mas de una fila `final_test` significa que el conjunto de test se uso para
    decidir algo, lo que invalida la evaluacion segun el guion.
    """
    df = load_experiments(path)
    if df.empty:
        return
    n = int((df["stage"] == "final_test").sum())
    if n > 1:
        ids = df.loc[df["stage"] == "final_test", "run_id"].tolist()
        raise AssertionError(
            f"El test se ha evaluado {n} veces (run_id: {ids}). "
            "Debe usarse una sola vez, al final."
        )


# --------------------------------------------------------------------------- #
# Escritura
# --------------------------------------------------------------------------- #


def log_run(
    model: str,
    metrics: Mapping[str, float],
    *,
    preprocessor_variant: str = "default",
    stage: str = "cv",
    params: Mapping[str, Any] | None = None,
    n_splits: int | None = None,
    n_repeats: int | None = None,
    fit_time_mean: float | None = None,
    notes: str = "",
    path: Path | None = None,
) -> dict[str, Any]:
    """Anade una corrida a la tabla y devuelve la fila escrita.

    Levanta `FinalTestAlreadyLogged` si ya existe una evaluacion de test: es la
    red de seguridad que impide reutilizarlo sin darse cuenta.
    """
    if stage not in STAGES:
        raise ValueError(f"stage debe ser uno de {STAGES}, no {stage!r}")

    path = path or experiments_path()

    if stage == "final_test":
        previous = load_experiments(path)
        if not previous.empty and (previous["stage"] == "final_test").any():
            done = previous.loc[previous["stage"] == "final_test", "run_id"].tolist()
            raise FinalTestAlreadyLogged(
                f"Ya existe una evaluacion sobre el test (run_id: {done}). "
                "Para rehacerla de forma deliberada, elimina esa fila a mano y "
                "deja constancia del motivo en el informe."
            )

    conf = load_conf("config").get("resampling", {})
    row: dict[str, Any] = {
        "run_id": _new_run_id(),
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "stage": stage,
        "model": model,
        "preprocessor_variant": preprocessor_variant,
        "params_json": json.dumps(dict(params or {}), sort_keys=True, default=str),
        "n_splits": n_splits if n_splits is not None else conf.get("n_splits"),
        "n_repeats": n_repeats if n_repeats is not None else conf.get("n_repeats"),
        "seed": seed(),
        "fit_time_mean": fit_time_mean,
        "sklearn_version": _sklearn_version(),
        "git_commit": _git_commit(),
        "notes": notes,
    }
    row.update({k: float(v) for k, v in metrics.items()})

    _append(row, path)
    return row


def log_search(
    search: Any,
    model: str,
    *,
    preprocessor_variant: str = "default",
    notes: str = "",
    top_n: int | None = None,
    path: Path | None = None,
) -> pd.DataFrame:
    """Vuelca `cv_results_` de un GridSearchCV/RandomizedSearchCV a la tabla.

    No vuelve a medir nada: sklearn ya produjo las metricas por candidato. Esta
    funcion solo las aplana a filas. `top_n` limita a los mejores candidatos
    cuando el grid es grande y no interesa registrarlo entero.
    """
    results = pd.DataFrame(search.cv_results_)
    if top_n is not None and "rank_test_score" in results.columns:
        results = results.nsmallest(top_n, "rank_test_score")

    rows = []
    for _, candidate in results.iterrows():
        rows.append(
            log_run(
                model,
                _metrics_from_cv_results(candidate, results.columns),
                preprocessor_variant=preprocessor_variant,
                stage="cv",
                params=candidate.get("params", {}),
                fit_time_mean=_as_float(candidate.get("mean_fit_time")),
                notes=notes,
                path=path,
            )
        )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Internos
# --------------------------------------------------------------------------- #


def _append(row: Mapping[str, Any], path: Path) -> None:
    """Reescribe la tabla con la fila nueva, alineando columnas.

    Se reescribe entera en lugar de anadir al final porque distintas corridas
    producen metricas distintas y el fichero debe mantener las columnas
    alineadas. A esta escala -cientos de filas- el coste es irrelevante.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    previous = load_experiments(path)
    updated = pd.concat([previous, pd.DataFrame([row])], ignore_index=True)

    metric_cols = [c for c in updated.columns if c not in BASE_COLUMNS]
    updated = updated[BASE_COLUMNS + sorted(metric_cols)]
    updated.to_csv(path, index=False)


def _metrics_from_cv_results(candidate: Any, columns: Any) -> dict[str, float]:
    """Extrae metricas de una fila de `cv_results_`, normalizando signo y nombre."""
    metrics: dict[str, float] = {}
    for col in columns:
        if "_test_" not in col:
            continue
        kind, _, scorer = str(col).partition("_test_")
        if kind not in ("mean", "std"):
            continue
        value = _as_float(candidate.get(col))
        if value is None:
            continue
        name = SCORER_ALIASES.get(scorer, scorer.removeprefix("neg_"))
        # El signo solo se invierte en la media: la desviacion ya es positiva.
        if scorer.startswith("neg_") and kind == "mean":
            value = -value
        metrics[f"{name}_{kind}"] = value
    return metrics


def _new_run_id() -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    return f"{stamp}-{uuid.uuid4().hex[:4]}"


def _as_float(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _sklearn_version() -> str:
    try:
        import sklearn

        return sklearn.__version__
    except ImportError:
        return ""


def _git_commit() -> str:
    """Hash corto del commit actual. Cadena vacia si no hay repo o commits."""
    try:
        out = subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    return out.stdout.strip() if out.returncode == 0 else ""
