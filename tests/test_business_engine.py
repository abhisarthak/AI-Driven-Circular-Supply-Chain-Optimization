import numpy as np
import pytest

from src.recovery_input import (
    load_returns_csv,
    sample_csv_bytes,
)

from src.business_engine import (
    run_business_scenario,
)

from src.recovery_optimizer import (
    InfeasibleScenario,
)


HEADER = (
    "order_id,order_item_id,price,"
    "freight_value,recovery_condition\n"
)


@pytest.fixture
def capacities():
    return {
        "resell": 8,
        "repair": 8,
        "refurbishment": 8,
        "recycling": 8,
    }


def test_sample_csv():

    df = load_returns_csv(sample_csv_bytes())

    assert len(df) == 8
    assert len(df.columns) == 5


def test_leading_zero_identifiers():

    content = (
        HEADER + "0001,001,200,20,good\n"
    ).encode()

    df = load_returns_csv(content)

    assert df.order_id.iloc[0] == "0001"
    assert df.order_item_id.iloc[0] == "001"


def test_normalized_headers():

    content = (
        HEADER.upper()
        + "A,1,200,20,GOOD\n"
    ).encode()

    df = load_returns_csv(content)

    assert df.recovery_condition.iloc[0] == "good"


def test_utf8_bom():

    df = load_returns_csv(
        b"\xef\xbb\xbf" + sample_csv_bytes()
    )

    assert len(df) == 8


@pytest.mark.parametrize(
    "content",
    [
        b"",
        b"\xff\xfe",
        HEADER.encode(),
        b"order_id,price\nA,100\n",
        (
            HEADER + "A,1,200,20\n"
        ).encode(),
        (
            HEADER + "A,1,200,20,unknown\n"
        ).encode(),
        (
            HEADER + "A,1,-200,20,good\n"
        ).encode(),
        (
            HEADER + "A,1,abc,20,good\n"
        ).encode(),
        (
            HEADER + ",1,200,20,good\n"
        ).encode(),
        (
            HEADER
            + "A,1,200,20,good\n"
            + "A,1,200,20,good\n"
        ).encode(),
        (
            "order_id,order_id,price,"
            "freight_value,recovery_condition\n"
            "A,1,200,20,good\n"
        ).encode(),
        (
            HEADER + '"A,1,200,20,good\n'
        ).encode(),
    ],
)
def test_invalid_csv(content):

    with pytest.raises(ValueError):
        load_returns_csv(content)


def test_file_size_limit(monkeypatch):

    monkeypatch.setattr(
        "src.recovery_input.MAX_FILE_BYTES",
        10,
    )

    with pytest.raises(ValueError):
        load_returns_csv(sample_csv_bytes())


def test_row_limit(monkeypatch):

    monkeypatch.setattr(
        "src.recovery_input.MAX_ROWS",
        2,
    )

    with pytest.raises(ValueError):
        load_returns_csv(sample_csv_bytes())


def test_complete_pipeline(capacities):

    result = run_business_scenario(
        sample_csv_bytes(),
        capacities,
        0,
    )

    assert len(result["assignments"]) == 8

    assert result["summary"]["disposed_items"] == 0

    assert result["summary"]["validation_passed"]


def test_known_financial_result(capacities):

    content = (
        HEADER + "A,1,200,30,excellent\n"
    ).encode()

    result = run_business_scenario(
        content, capacities, 0
    )

    financials = result["financials"]

    assert np.isclose(
        financials["gross_recovery_revenue"],
        140,
    )

    assert np.isclose(
        financials["processing_cost"],
        0,
    )

    assert np.isclose(
        financials["reverse_freight_cost"],
        24,
    )

    assert np.isclose(
        financials["net_recovery_value"],
        116,
    )


def test_financial_reconciliation(capacities):

    result = run_business_scenario(
        sample_csv_bytes(),
        capacities,
        0.25,
    )

    f = result["financials"]

    assert np.isclose(
        f["gross_recovery_revenue"]
        - f["processing_cost"]
        - f["reverse_freight_cost"],
        result["summary"]["objective"],
    )


def test_infeasible_business_scenario(capacities):

    with pytest.raises(InfeasibleScenario):

        run_business_scenario(
            sample_csv_bytes(),
            {p: 0 for p in capacities},
            0,
        )
