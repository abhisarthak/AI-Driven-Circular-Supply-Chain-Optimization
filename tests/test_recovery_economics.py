import numpy as np
import pandas as pd
import pytest

from src.recovery_economics import (
    PathEconomics,
    DEFAULT_ECONOMICS,
    prepare_recovery_data,
)

from src.recovery_optimizer import (
    PATHS,
    solve_recovery,
)


@pytest.fixture
def raw_items():

    return pd.DataFrame({
        "order_id": ["A", "B", "C", "D"],
        "order_item_id": [1, 1, 1, 1],
        "price": [200.0] * 4,
        "freight_value": [30.0] * 4,
        "recovery_condition": [
            "excellent",
            "good",
            "repairable",
            "low",
        ],
    })


def test_known_economic_values(raw_items):

    df = prepare_recovery_data(raw_items)

    expected = [116, 82, 76, -10, -10]

    actual = df.loc[
        0, [f"{p}_net_value" for p in PATHS]
    ].to_numpy(dtype=float)

    np.testing.assert_allclose(
        actual, expected, atol=1e-10, rtol=0
    )


def test_condition_eligibility(raw_items):

    df = prepare_recovery_data(raw_items)

    expected = [
        [1, 0, 0, 1, 1],
        [1, 1, 0, 1, 1],
        [0, 1, 1, 1, 1],
        [0, 0, 0, 1, 1],
    ]

    np.testing.assert_array_equal(
        df[[f"{p}_feasible" for p in PATHS]],
        expected,
    )


def test_custom_economics(raw_items):

    custom = {
        **DEFAULT_ECONOMICS,
        "repair": PathEconomics(
            0.65, 0.20, 0.80, 5.0
        ),
    }

    df = prepare_recovery_data(
        raw_items, custom
    )

    assert np.isclose(
        df.repair_net_value.iloc[0], 61
    )


def test_financial_reconciliation(raw_items):

    df = prepare_recovery_data(raw_items)

    for path in PATHS:

        np.testing.assert_allclose(
            df[f"{path}_net_value"],
            df[f"{path}_revenue"]
            - df[f"{path}_processing_cost"]
            - df[f"{path}_freight_cost"],
        )


@pytest.mark.parametrize(
    "column", ["price", "freight_value"]
)
@pytest.mark.parametrize(
    "value", [-1.0, np.nan, np.inf]
)
def test_invalid_numeric_inputs(
    raw_items, column, value
):

    raw_items.loc[0, column] = value

    with pytest.raises(ValueError):
        prepare_recovery_data(raw_items)


def test_unknown_condition(raw_items):

    raw_items.loc[
        0, "recovery_condition"
    ] = "unknown"

    with pytest.raises(ValueError):
        prepare_recovery_data(raw_items)


def test_missing_column(raw_items):

    with pytest.raises(ValueError):

        prepare_recovery_data(
            raw_items.drop(columns="price")
        )


def test_duplicate_item(raw_items):

    duplicate = pd.concat([
        raw_items, raw_items.head(1)
    ])

    with pytest.raises(ValueError):
        prepare_recovery_data(duplicate)


def test_empty_data(raw_items):

    with pytest.raises(ValueError):
        prepare_recovery_data(raw_items.head(0))


@pytest.mark.parametrize(
    "parameters",
    [
        (-0.1, 0.1, 0.8, 0),
        (1.1, 0.1, 0.8, 0),
        (0.7, -0.1, 0.8, 0),
        (0.7, 0.1, np.inf, 0),
        (0.7, 0.1, 0.8, -1),
    ],
)
def test_invalid_economic_parameters(parameters):

    with pytest.raises(ValueError):
        PathEconomics(*parameters)


def test_input_not_modified(raw_items):

    original = raw_items.copy(deep=True)

    prepare_recovery_data(raw_items)

    pd.testing.assert_frame_equal(
        raw_items, original
    )


def test_end_to_end_optimization(raw_items):

    df = prepare_recovery_data(raw_items)

    result = solve_recovery(
        df,
        {
            "resell": 4,
            "repair": 4,
            "refurbishment": 4,
            "recycling": 4,
        },
        0,
    )

    assert result["summary"]["items"] == 4

    assert np.isclose(
        result["summary"]["objective"],
        304,
    )

    assert result["summary"]["validation_passed"]


@pytest.mark.parametrize(
    "condition",
    [
        "low",
        "low_recovery",
        "LOW_RECOVERY",
        " Low_Recovery ",
    ],
)
def test_historical_condition_compatibility(
    raw_items, condition
):

    raw_items.loc[
        0, "recovery_condition"
    ] = condition

    df = prepare_recovery_data(raw_items)

    assert df.recovery_condition.iloc[0] == "low"

    actual = df.loc[
        0, [f"{p}_feasible" for p in PATHS]
    ].to_numpy(dtype=int)

    np.testing.assert_array_equal(
        actual,
        [0, 0, 0, 1, 1],
    )
