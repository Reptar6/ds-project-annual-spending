"""Algoritmos candidatos, leidos de `conf/models.yaml` (fase 7)."""

from __future__ import annotations

from typing import Any

from sklearn.pipeline import Pipeline


def build_pipeline(name: str, preprocessor_variant: str = "default") -> Pipeline:
    """Pipeline completo: preprocesador + estimador `name`."""
    raise NotImplementedError


def enabled_candidates() -> dict[str, dict[str, Any]]:
    """Candidatos activos en `conf/models.yaml`, con su grid."""
    raise NotImplementedError
