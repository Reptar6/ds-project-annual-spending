"""El split debe ser reproducible: misma semilla, mismas filas."""

import pytest


@pytest.mark.skip(reason="pendiente: implementar annual_spending.data.split")
def test_split_is_deterministic():
    from annual_spending.data.split import make_split
    from annual_spending.data.load import load_interim

    df = load_interim()
    train_a, test_a = make_split(df)
    train_b, test_b = make_split(df)

    assert train_a.index.equals(train_b.index)
    assert test_a.index.equals(test_b.index)


@pytest.mark.skip(reason="pendiente: implementar annual_spending.data.split")
def test_train_and_test_are_disjoint():
    from annual_spending.data.split import make_split
    from annual_spending.data.load import load_interim

    train, test = make_split(load_interim())
    assert not set(train.index) & set(test.index)
