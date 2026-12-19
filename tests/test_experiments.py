"""La tabla de experimentos y su invariante: el test se usa una sola vez."""

import pytest

from annual_spending.experiments import (
    FinalTestAlreadyLogged,
    assert_single_final_test,
    experiments_path,
    leaderboard,
    load_experiments,
    log_run,
)


@pytest.fixture
def table(tmp_path):
    """Tabla aislada, para no tocar la del proyecto."""
    return tmp_path / "experiments.csv"


def test_empty_table_has_base_columns(table):
    df = load_experiments(table)
    assert df.empty
    assert "stage" in df.columns


def test_log_run_creates_and_appends(table):
    log_run("elastic_net", {"rmse_mean": 120.5, "r2_mean": 0.61}, path=table)
    log_run("random_forest", {"rmse_mean": 98.2, "r2_mean": 0.74}, path=table)

    df = load_experiments(table)
    assert len(df) == 2
    assert set(df["model"]) == {"elastic_net", "random_forest"}
    assert df["seed"].nunique() == 1          # la semilla sale de conf/
    assert df["rmse_mean"].min() == pytest.approx(98.2)


def test_metrics_become_their_own_columns(table):
    log_run("svr", {"rmse_mean": 110.0, "rmse_std": 4.2}, path=table)
    df = load_experiments(table)
    assert {"rmse_mean", "rmse_std"} <= set(df.columns)


def test_params_are_serialised(table):
    row = log_run(
        "xgboost",
        {"rmse_mean": 95.0},
        params={"max_depth": 5, "learning_rate": 0.05},
        path=table,
    )
    assert '"max_depth": 5' in row["params_json"]


def test_unknown_stage_is_rejected(table):
    with pytest.raises(ValueError):
        log_run("elastic_net", {"rmse_mean": 1.0}, stage="validation", path=table)


# --------------------------------------------------------------------------- #
# La invariante que protege la evaluacion final
# --------------------------------------------------------------------------- #


def test_final_test_can_be_logged_once(table):
    log_run("random_forest", {"rmse_mean": 98.0}, path=table)          # cv
    log_run("random_forest", {"rmse": 101.3}, stage="final_test", path=table)

    df = load_experiments(table)
    assert (df["stage"] == "final_test").sum() == 1


def test_second_final_test_is_refused(table):
    log_run("random_forest", {"rmse": 101.3}, stage="final_test", path=table)

    with pytest.raises(FinalTestAlreadyLogged):
        log_run("xgboost", {"rmse": 99.8}, stage="final_test", path=table)

    assert (load_experiments(table)["stage"] == "final_test").sum() == 1


def test_assert_single_final_test_detects_tampering(table):
    log_run("random_forest", {"rmse": 101.3}, stage="final_test", path=table)
    # Se simula una segunda fila introducida saltandose log_run.
    with table.open("a", encoding="utf-8") as fh:
        fh.write("colada,2026-01-01T00:00:00+00:00,final_test,xgboost,default,{},5,3,42,,,,\n")

    with pytest.raises(AssertionError, match="una sola vez"):
        assert_single_final_test(table)


def test_project_table_respects_the_invariant():
    """Sobre la tabla real del proyecto. Es la que acaba en la entrega."""
    assert_single_final_test(experiments_path())


# --------------------------------------------------------------------------- #
# Lectura para el informe
# --------------------------------------------------------------------------- #


def test_leaderboard_ranks_by_metric(table):
    log_run("elastic_net", {"rmse_mean": 120.5}, path=table)
    log_run("random_forest", {"rmse_mean": 98.2}, path=table)
    log_run("svr", {"rmse_mean": 110.0}, path=table)
    log_run("random_forest", {"rmse": 101.3}, stage="final_test", path=table)

    board = leaderboard(path=table)
    assert list(board["model"]) == ["random_forest", "svr", "elastic_net"]
    assert len(board) == 3          # la fila de test no entra en el ranking
