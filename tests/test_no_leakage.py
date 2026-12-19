"""El preprocesador no puede aprender nada del test.

Si estos tests pasan, la afirmacion del informe sobre ausencia de data leakage
esta respaldada por codigo, no solo por la narrativa.
"""

import pytest


@pytest.mark.skip(reason="pendiente: implementar annual_spending.features.preprocess")
def test_preprocessor_is_fitted_only_on_train():
    """Ajustar sobre train y sobre train+test debe dar estadisticos distintos.

    Si coinciden, algo esta mirando el test.
    """
    raise NotImplementedError


@pytest.mark.skip(reason="pendiente: implementar annual_spending.models.registry")
def test_pipeline_contains_preprocessor():
    """El preprocesador va DENTRO del Pipeline, no aplicado antes de la CV."""
    from annual_spending.models.registry import build_pipeline

    pipe = build_pipeline("elastic_net")
    assert "preprocessor" in dict(pipe.named_steps)
