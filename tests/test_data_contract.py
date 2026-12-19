"""El CSV cumple `conf/data.yaml`, y las correcciones pre-split hacen lo justo.

Parte de estos tests corre contra el fichero real del caso: es pequeno, esta
versionado y es el que acaba en la entrega, asi que verificarlo de verdad vale
mas que verificar un sustituto.
"""

import pandas as pd
import pytest

from annual_spending.config import load_conf
from annual_spending.data.clean import (
    apply_record_fixes,
    describe_fixes,
    drop_non_features,
    quality_report,
    write_interim,
)
from annual_spending.data.load import (
    ContractError,
    contract_problems,
    load_interim,
    load_raw,
    raw_path,
)


@pytest.fixture(scope="module")
def raw():
    return load_raw()


# --------------------------------------------------------------------------- #
# El contrato
# --------------------------------------------------------------------------- #


def test_raw_file_is_in_the_repo():
    assert raw_path().exists(), f"falta {raw_path()}"


def test_real_csv_satisfies_the_contract(raw):
    assert contract_problems(raw) == []


def test_shape_is_the_declared_one(raw):
    conf = load_conf("data")
    assert raw.shape == (conf["n_rows_expected"], conf["n_cols_expected"])


def test_target_is_present_and_numeric(raw):
    target = load_conf("data")["target"]
    assert target in raw.columns
    assert pd.api.types.is_numeric_dtype(raw[target])
    assert raw[target].notna().all()


def test_undeclared_column_is_detected(raw):
    assert contract_problems(raw.assign(columna_intrusa=1)) != []


def test_missing_column_is_detected(raw):
    problems = contract_problems(raw.drop(columns=["edad"]))
    assert any("edad" in p for p in problems)


def test_load_raw_raises_on_a_broken_contract(tmp_path):
    bad = tmp_path / "bad.csv"
    pd.DataFrame({"edad": [30, 40]}).to_csv(bad, index=False)
    with pytest.raises(ContractError):
        load_raw(bad)


def test_non_numeric_value_in_a_numeric_column_is_explained(tmp_path):
    # dtype=str para poder colar un valor no numerico: pandas 3 ya no admite
    # asignar texto dentro de una columna float64.
    df = pd.read_csv(raw_path(), dtype=str)
    df.loc[0, "ingresos_anuales"] = "DESCONOCIDO"
    path = tmp_path / "sucio.csv"
    df.to_csv(path, index=False)

    with pytest.raises(ContractError, match="DESCONOCIDO"):
        load_raw(path)


# --------------------------------------------------------------------------- #
# Tipado: el orden de los ordinales es lo que no se puede perder
# --------------------------------------------------------------------------- #


def test_ordinals_are_ordered_categoricals(raw):
    for col, levels in load_conf("data")["features"]["ordinal"].items():
        assert raw[col].dtype.ordered, f"{col} no es ordinal"
        assert list(raw[col].cat.categories) == list(levels)


def test_ordinal_comparisons_work(raw):
    # Si el orden se hubiera perdido, esto fallaria o daria 0.
    assert (raw["tipo_tarjeta"] > "Clásica").sum() > 0
    assert (raw["nivel_estudios"] >= "Universitarios").sum() > 0


def test_nominals_are_unordered_categoricals(raw):
    for col in load_conf("data")["features"]["nominal"]:
        assert isinstance(raw[col].dtype, pd.CategoricalDtype)
        assert not raw[col].dtype.ordered


def test_interim_roundtrip_preserves_the_ordinal_order(raw, tmp_path):
    """El CSV no guarda el orden: lo repone `apply_schema` al releer."""
    path = tmp_path / "interim.csv"
    write_interim(apply_record_fixes(raw), path)
    back = load_interim(path)

    assert back["tipo_tarjeta"].dtype.ordered
    assert list(back["tipo_tarjeta"].cat.categories) == ["Clásica", "Oro", "Platinum"]


def test_load_interim_explains_how_to_generate_it(tmp_path):
    with pytest.raises(FileNotFoundError, match="notebook 04"):
        load_interim(tmp_path / "no_existe.csv")


# --------------------------------------------------------------------------- #
# Correcciones pre-split
# --------------------------------------------------------------------------- #


def test_sentinel_999_becomes_missing(raw):
    assert (raw["edad"] == 999).sum() == 3

    fixed = apply_record_fixes(raw)
    assert (fixed["edad"] == 999).sum() == 0
    assert fixed["edad"].isna().sum() == 3
    assert fixed["edad"].max() == 85


def test_fixes_do_not_touch_other_columns(raw):
    fixed = apply_record_fixes(raw)
    untouched = [c for c in raw.columns if c != "edad"]
    for col in untouched:
        assert raw[col].isna().sum() == fixed[col].isna().sum(), col


def test_fixes_do_not_drop_rows(raw):
    assert len(apply_record_fixes(raw)) == len(raw)


def test_fixes_do_not_impute(raw):
    """Corregir es marcar como perdido, no estimar el valor."""
    fixed = apply_record_fixes(raw)
    assert fixed["edad"].isna().sum() > raw["edad"].isna().sum()


def test_impossible_range_is_applied(raw):
    out_of_range = raw.copy()
    out_of_range.loc[out_of_range.index[0], "edad"] = 130   # dentro del rango declarado: no
    assert apply_record_fixes(out_of_range)["edad"].iloc[0] != 130


def test_describe_fixes_documents_what_changed(raw):
    report = describe_fixes(raw, apply_record_fixes(raw))
    assert list(report["variable"]) == ["edad"]
    assert report.loc[0, "n_corregidos"] == 3
    assert report.loc[0, "valores"] == [999]


def test_describe_fixes_is_empty_when_nothing_changes(raw):
    assert describe_fixes(raw, raw).empty


# --------------------------------------------------------------------------- #
# Informe de calidad
# --------------------------------------------------------------------------- #


def test_quality_report_covers_every_column(raw):
    report = quality_report(raw)
    assert set(report["variable"]) == set(raw.columns)
    assert "sin declarar" not in set(report["rol"])


def test_quality_report_flags_the_known_missing_values(raw):
    report = quality_report(raw).set_index("variable")
    declared = load_conf("data")["missing_in_raw"]
    for col, n in declared.items():
        assert report.loc[col, "n_perdidos"] == n, col


def test_drop_non_features_removes_the_id(raw):
    assert "id_cliente" not in drop_non_features(raw).columns
