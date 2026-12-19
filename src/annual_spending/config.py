"""Acceso a la configuracion de `conf/` y a las rutas del proyecto.

Unico modulo con logica real del esqueleto: el resto son stubs. Se importa
desde los notebooks para que ninguno fije rutas ni semillas a mano.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

# src/annual_spending/config.py -> raiz del repo
ROOT = Path(__file__).resolve().parents[2]
CONF_DIR = ROOT / "conf"


@lru_cache(maxsize=None)
def load_conf(name: str = "config") -> dict[str, Any]:
    """Carga `conf/<name>.yaml` como diccionario."""
    path = CONF_DIR / f"{name}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"No existe {path}")
    with path.open(encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def path_of(key: str) -> Path:
    """Devuelve una ruta de `config.yaml:paths` como absoluta."""
    paths = load_conf("config")["paths"]
    if key not in paths:
        raise KeyError(f"'{key}' no esta en conf/config.yaml:paths ({sorted(paths)})")
    return ROOT / paths[key]


def seed() -> int:
    """Semilla global. Usarla en split, remuestreo y cada estimador."""
    return int(load_conf("config")["seed"])
