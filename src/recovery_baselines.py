"""Dynamic recovery decision benchmarks."""

import math
import time

import numpy as np
import pandas as pd

from src.recovery_optimizer import PATHS


PREFERENCES = {
    "excellent": (
        "resell", "recycling", "disposal"
    ),
    "good": (
        "resell", "repair",
        "recycling", "disposal"
    ),
    "repairable": (
        "repair", "refurbishment",
        "recycling", "disposal"
    ),
    "low": (
        "recycling", "disposal"
    ),
}

CONDITION_PRIORITY = {
    "excellent": 0,
    "good": 1,
    "repairable": 2,
    "low": 3,
}


def evaluate_baseline(
    prepared,
    capacities,
    disposal_fraction,
    strategy,
):
    """Evaluate a deterministic recovery heuristic.

    A failed greedy assignment is not proof that
    the underlying optimization problem is infeasible.
    """

    start = time.perf_counter()

    if strategy not in {
        "rule_based", "economic_greedy"
    }:
        raise ValueError("Unknown baseline strategy.")

    df = prepared.copy().reset_index(drop=True)

    limits = {
        **capacities,
        "disposal": math.floor(
            disposal_fraction * len(df)
        ),
    }

    remaining = limits.copy()

    values = df[
        [f"{p}_net_value" for p in PATHS]
    ].to_numpy(dtype=float)

    feasible = df[
        [f"{p}_feasible" for p in PATHS]
    ].to_numpy(dtype=bool)

    df["_priority"] = (
        df.recovery_condition.map(
            CONDITION_PRIORITY
        )
    )

    # Both audited heuristics use identical item priority.
    # Only their pathway selection methodology differs.

    order = df.sort_values(
        [
            "_priority",
            "price",
            "order_id",
            "order_item_id",
        ],
        ascending=[
            True, False, True, True
        ],
        kind="stable",
    ).index.to_numpy()

    assigned = {}
    unassigned = []

    for i in order:

        if strategy == "rule_based":

            choices = PREFERENCES[
                df.at[i, "recovery_condition"]
            ]

        else:

            ranked = np.argsort(
                -values[i],
                kind="stable",
            )

            choices = [
                PATHS[j] for j in ranked
                if feasible[i, j]
            ]

        for path in choices:

            j = PATHS.index(path)

            if (
                feasible[i, j]
                and remaining[path] > 0
            ):

                assigned[i] = path
                remaining[path] -= 1
                break

        else:
            unassigned.append(i)

    elapsed = time.perf_counter() - start

    if unassigned:

        return {
            "strategy": strategy,
            "status": "Heuristic incomplete",
            "objective": None,
            "assigned_items": len(assigned),
            "unassigned_items": len(unassigned),
            "disposed_items": None,
            "non_disposal_pct": None,
            "execution_seconds": elapsed,
            "validation_passed": False,
        }

    counts = {
        p: 0 for p in PATHS
    }

    objective = 0.0

    for i, path in assigned.items():

        j = PATHS.index(path)

        if not feasible[i, j]:
            raise RuntimeError(
                "Ineligible baseline assignment."
            )

        counts[path] += 1
        objective += values[i, j]

    if len(assigned) != len(df):
        raise RuntimeError(
            "Incomplete baseline assignment."
        )

    for path in PATHS:

        if counts[path] > limits[path]:
            raise RuntimeError(
                "Baseline capacity exceeded."
            )

    return {
        "strategy": strategy,
        "status": "Feasible",
        "objective": float(objective),
        "assigned_items": len(assigned),
        "unassigned_items": 0,
        "disposed_items": counts["disposal"],
        "non_disposal_pct": (
            100 * (
                len(df) - counts["disposal"]
            ) / len(df)
        ),
        "execution_seconds": elapsed,
        "validation_passed": True,
        **{
            f"{p}_items": counts[p]
            for p in PATHS
        },
    }


def compare_strategies(
    prepared,
    capacities,
    disposal_fraction,
    optimized,
):

    optimum = optimized["summary"]["objective"]

    rows = []

    for strategy in [
        "rule_based",
        "economic_greedy",
    ]:

        row = evaluate_baseline(
            prepared,
            capacities,
            disposal_fraction,
            strategy,
        )

        value = row["objective"]

        row["optimization_gain"] = None
        row["optimization_gain_pct"] = None

        if row["validation_passed"]:

            gain = optimum - value

            if gain < -1e-7:
                raise RuntimeError(
                    "Baseline exceeds verified optimum."
                )

            gain = max(0.0, gain)

            row["optimization_gain"] = gain

            if value > 1e-8:
                row["optimization_gain_pct"] = (
                    100 * gain / value
                )

        rows.append(row)

    summary = optimized["summary"]

    counts = (
        optimized["utilization"]
        .set_index("pathway")
        ["assigned_items"]
        .to_dict()
    )

    rows.append({
        "strategy": "mathematical_optimization",
        "status": summary["status"],
        "objective": optimum,
        "assigned_items": summary["items"],
        "unassigned_items": 0,
        "disposed_items": summary["disposed_items"],
        "non_disposal_pct": summary["non_disposal_pct"],
        "execution_seconds": summary["total_seconds"],
        "validation_passed": summary["validation_passed"],
        "optimization_gain": 0.0,
        "optimization_gain_pct": (
            0.0 if optimum > 1e-8 else None
        ),
        **{
            f"{p}_items": counts[p]
            for p in PATHS
        },
    })

    return pd.DataFrame(rows)
