import itertools

import numpy as np
import pandas as pd
import pytest

from src.recovery_optimizer import (
    PATHS,
    solve_recovery,
    InfeasibleScenario,
)


@pytest.fixture
def items():

    df = pd.DataFrame({
        "order_id": ["A", "B", "C"],
        "order_item_id": [1, 1, 1],
    })

    values = [
        [100, 60, 40, 10, -5],
        [90, 80, 30, 10, -5],
        [70, 50, 20, 10, -5],
    ]

    eligibility = [
        [1, 1, 0, 1, 1],
        [1, 1, 0, 1, 1],
        [0, 1, 0, 1, 1],
    ]

    for j, path in enumerate(PATHS):

        df[f"{path}_net_value"] = [
            row[j] for row in values
        ]

        df[f"{path}_feasible"] = [
            row[j] for row in eligibility
        ]

    return df


@pytest.fixture
def capacities():
    return {
        "resell": 1,
        "repair": 1,
        "refurbishment": 0,
        "recycling": 3,
    }


def test_known_optimum(items, capacities):

    result = solve_recovery(
        items, capacities, 0
    )

    assert result["summary"]["objective"] == 190

    assert result["summary"]["disposed_items"] == 0

    assert result["summary"]["validation_passed"]


def test_brute_force_optimality(items, capacities):

    limits = {**capacities, "disposal": 0}

    best = -np.inf

    for choices in itertools.product(
        PATHS, repeat=len(items)
    ):

        if any(
            choices.count(p) > limits[p]
            for p in PATHS
        ):
            continue

        if any(
            items.iloc[i][f"{p}_feasible"] != 1
            for i, p in enumerate(choices)
        ):
            continue

        objective = sum(
            items.iloc[i][f"{p}_net_value"]
            for i, p in enumerate(choices)
        )

        best = max(best, objective)

    result = solve_recovery(
        items, capacities, 0
    )

    assert result["summary"]["objective"] == best


def test_capacity_expansion(items, capacities):

    base = solve_recovery(
        items, capacities, 0
    )

    expanded = solve_recovery(
        items,
        {**capacities, "repair": 2},
        0,
    )

    assert expanded["summary"]["objective"] == 230

    assert (
        expanded["summary"]["objective"]
        >= base["summary"]["objective"]
    )


def test_infeasible_capacity(items, capacities):

    with pytest.raises(InfeasibleScenario):

        solve_recovery(
            items,
            {p: 0 for p in capacities},
            0,
        )


def test_eligibility_infeasibility(items, capacities):

    with pytest.raises(InfeasibleScenario):

        solve_recovery(
            items,
            {
                "resell": 3,
                "repair": 0,
                "refurbishment": 0,
                "recycling": 0,
            },
            0,
        )


def test_duplicate_items(items, capacities):

    duplicate = pd.concat(
        [items, items.head(1)]
    )

    with pytest.raises(ValueError):

        solve_recovery(
            duplicate, capacities, 0
        )


def test_empty_dataset(items, capacities):

    with pytest.raises(ValueError):

        solve_recovery(
            items.head(0), capacities, 0
        )


def test_missing_column(items, capacities):

    with pytest.raises(ValueError):

        solve_recovery(
            items.drop(columns="repair_net_value"),
            capacities,
            0,
        )


@pytest.mark.parametrize(
    "alpha", [-0.1, 1.1, np.nan, np.inf]
)
def test_invalid_disposal_fraction(
    items, capacities, alpha
):

    with pytest.raises(ValueError):

        solve_recovery(
            items, capacities, alpha
        )


def test_invalid_capacity(items, capacities):

    with pytest.raises(ValueError):

        solve_recovery(
            items,
            {**capacities, "repair": -1},
            0,
        )


def test_nonfinite_economics(items, capacities):

    items.loc[0, "repair_net_value"] = np.nan

    with pytest.raises(ValueError):

        solve_recovery(
            items, capacities, 0
        )


def test_invalid_eligibility(items, capacities):

    items["repair_feasible"] = (
        items["repair_feasible"].astype(float)
    )

    items.loc[0, "repair_feasible"] = 0.5

    with pytest.raises(ValueError):

        solve_recovery(
            items, capacities, 0
        )


def test_negative_objective(items, capacities):

    for path in PATHS:
        items[f"{path}_net_value"] = -10

    result = solve_recovery(
        items, capacities, 0
    )

    assert result["summary"]["objective"] == -30


def test_zero_objective(items, capacities):

    for path in PATHS:
        items[f"{path}_net_value"] = 0

    result = solve_recovery(
        items, capacities, 0
    )

    assert result["summary"]["objective"] == 0


def test_output_reconciliation(items, capacities):

    result = solve_recovery(
        items, capacities, 0
    )

    summary = result["summary"]
    allocation = result["assignments"]
    utilization = result["utilization"]

    assert len(allocation) == len(items)

    assert utilization.assigned_items.sum() == len(items)

    assert np.isclose(
        allocation.optimized_net_value.sum(),
        summary["objective"],
    )

    assert np.isclose(
        utilization.net_value.sum(),
        summary["objective"],
    )
