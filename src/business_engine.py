"""End-to-end recovery decision pipeline."""

from dataclasses import asdict

from src.recovery_baselines import compare_strategies

import numpy as np

from src.recovery_input import load_returns_csv

from src.recovery_economics import (
    DEFAULT_ECONOMICS,
    prepare_recovery_data,
)

from src.recovery_optimizer import (
    PATHS,
    solve_recovery,
)


def run_business_scenario(
    content,
    capacities,
    disposal_fraction=0.10,
    economics=None,
):

    if economics is None:
        economics = DEFAULT_ECONOMICS

    raw = load_returns_csv(content)

    prepared = prepare_recovery_data(
        raw,
        economics,
    )

    result = solve_recovery(
        prepared,
        capacities,
        disposal_fraction,
    )

    assignments = result["assignments"].copy()

    assignments = assignments.merge(
        prepared,
        on=["order_id", "order_item_id"],
        how="left",
        validate="one_to_one",
        suffixes=("", "_input"),
    )

    financial_columns = {
        "recovery_revenue": "revenue",
        "processing_cost": "processing_cost",
        "reverse_freight_cost": "freight_cost",
    }

    for output in financial_columns:
        assignments[output] = 0.0

    for path in PATHS:

        mask = assignments.optimal_path.eq(path)

        for output, source in financial_columns.items():

            assignments.loc[mask, output] = (
                assignments.loc[
                    mask,
                    f"{path}_{source}",
                ]
            )

    calculated = (
        assignments.recovery_revenue
        - assignments.processing_cost
        - assignments.reverse_freight_cost
    )

    if not np.allclose(
        calculated,
        assignments.optimized_net_value,
        atol=1e-8,
        rtol=0,
    ):
        raise RuntimeError(
            "Item financial reconciliation failed."
        )

    financials = {
        "gross_recovery_revenue": float(
            assignments.recovery_revenue.sum()
        ),
        "processing_cost": float(
            assignments.processing_cost.sum()
        ),
        "reverse_freight_cost": float(
            assignments.reverse_freight_cost.sum()
        ),
        "net_recovery_value": float(
            calculated.sum()
        ),
    }

    if not np.isclose(
        financials["net_recovery_value"],
        result["summary"]["objective"],
        atol=0.01,
        rtol=0,
    ):
        raise RuntimeError(
            "Total financial reconciliation failed."
        )

    result["assignments"] = assignments[[
        "order_id",
        "order_item_id",
        "price",
        "freight_value",
        "recovery_condition",
        "optimal_path",
        "recovery_revenue",
        "processing_cost",
        "reverse_freight_cost",
        "optimized_net_value",
    ]]

    result["financials"] = financials

    result["configuration"] = {
        "capacities": {
            key: int(value)
            for key, value in capacities.items()
        },
        "disposal_fraction": float(
            disposal_fraction
        ),
        "economics": {
            path: asdict(config)
            for path, config in economics.items()
        },
    }

    result["benchmarks"] = compare_strategies(
        prepared,
        capacities,
        disposal_fraction,
        result,
    )

    return result
