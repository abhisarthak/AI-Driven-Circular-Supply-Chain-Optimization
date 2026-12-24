"""Reusable capacity-constrained recovery optimizer."""

import math
import time
from numbers import Integral

import numpy as np
import pandas as pd
import pulp


PATHS = (
    "resell",
    "repair",
    "refurbishment",
    "recycling",
    "disposal",
)

PROCESSING_PATHS = PATHS[:-1]

DEFAULT_CAPACITIES = {
    "resell": 1500,
    "repair": 2000,
    "refurbishment": 1500,
    "recycling": 2500,
}


class OptimizationError(RuntimeError):
    """Optimization could not produce a verified solution."""


class InfeasibleScenario(OptimizationError):
    """Business constraints prevent a feasible allocation."""


def solve_recovery(
    data: pd.DataFrame,
    capacities: dict,
    disposal_fraction: float = 0.10,
):
    """Optimize a batch of returned items."""

    start = time.perf_counter()

    if not isinstance(data, pd.DataFrame):
        raise ValueError("Input must be a DataFrame.")

    if data.empty:
        raise ValueError("Return dataset cannot be empty.")

    if not data.columns.is_unique:
        raise ValueError("Duplicate column names.")

    required = [
        "order_id",
        "order_item_id",
        *[f"{p}_net_value" for p in PATHS],
        *[f"{p}_feasible" for p in PATHS],
    ]

    missing = sorted(set(required) - set(data.columns))

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    df = data.copy().reset_index(drop=True)

    keys = ["order_id", "order_item_id"]

    if df[keys].isna().any().any():
        raise ValueError("Missing item identifiers.")

    for key in keys:
        df[key] = df[key].astype(str).str.strip()

        if df[key].eq("").any():
            raise ValueError("Empty item identifiers.")

    if df.duplicated(keys).any():
        raise ValueError("Duplicate item identifiers.")

    if set(capacities) != set(PROCESSING_PATHS):
        raise ValueError("Invalid capacity configuration.")

    for path, capacity in capacities.items():
        if (
            isinstance(capacity, bool)
            or not isinstance(capacity, Integral)
            or capacity < 0
        ):
            raise ValueError(
                f"Invalid capacity for {path}."
            )

    if isinstance(disposal_fraction, bool):
        raise ValueError("Invalid disposal fraction.")

    alpha = float(disposal_fraction)

    if not math.isfinite(alpha) or not 0 <= alpha <= 1:
        raise ValueError(
            "Disposal fraction must be between 0 and 1."
        )

    n = len(df)

    values = df[
        [f"{p}_net_value" for p in PATHS]
    ].to_numpy(dtype=float)

    feasible = df[
        [f"{p}_feasible" for p in PATHS]
    ].to_numpy(dtype=float)

    if not np.isfinite(values).all():
        raise ValueError("Non-finite economic values.")

    if not np.isin(feasible, [0, 1]).all():
        raise ValueError("Eligibility must be binary.")

    feasible = feasible.astype(int)

    limits = {
        **capacities,
        "disposal": math.floor(n * alpha),
    }

    if sum(limits.values()) < n:
        raise InfeasibleScenario(
            "Total available capacity is below "
            "the number of returned items."
        )

    active = np.array([
        limits[p] > 0 for p in PATHS
    ])

    if not (feasible * active).any(axis=1).all():
        raise InfeasibleScenario(
            "Some items have no eligible pathway "
            "with available capacity."
        )

    model = pulp.LpProblem(
        "Live_Recovery_Optimization",
        pulp.LpMaximize,
    )

    x = {
        (i, j): pulp.LpVariable(
            f"x_{i}_{j}",
            cat="Binary",
        )
        for i in range(n)
        for j in range(len(PATHS))
        if feasible[i, j] == 1
    }

    model += pulp.lpSum(
        values[i, j] * var
        for (i, j), var in x.items()
    )

    for i in range(n):
        model += pulp.lpSum(
            x[i, j]
            for j in range(len(PATHS))
            if (i, j) in x
        ) == 1

    for j, path in enumerate(PATHS):
        model += pulp.lpSum(
            x[i, j]
            for i in range(n)
            if (i, j) in x
        ) <= limits[path]

    solver = pulp.PULP_CBC_CMD(
        msg=False,
        gapRel=0,
        threads=1,
    )

    if not solver.available():
        raise OptimizationError(
            "CBC solver is unavailable."
        )

    solve_start = time.perf_counter()

    try:
        model.solve(solver)
    except pulp.PulpSolverError as exc:
        raise OptimizationError(
            f"CBC solver failed: {exc}"
        ) from exc

    solve_seconds = time.perf_counter() - solve_start

    status = pulp.LpStatus[model.status]

    if status == "Infeasible":
        raise InfeasibleScenario(
            "No allocation satisfies all eligibility "
            "and capacity constraints."
        )

    if (
        status != "Optimal"
        or model.sol_status != pulp.LpSolutionOptimal
    ):
        raise OptimizationError(
            f"Optimal solution not established: {status}"
        )

    raw = np.zeros((n, len(PATHS)))

    for (i, j), var in x.items():
        raw[i, j] = pulp.value(var)

    if not np.isfinite(raw).all():
        raise OptimizationError(
            "Non-finite solution values."
        )

    if not np.allclose(
        raw, np.rint(raw), atol=1e-6, rtol=0
    ):
        raise OptimizationError(
            "Non-integral solution."
        )

    matrix = np.rint(raw).astype(int)

    # Independent post-solver validation.

    if not np.isin(matrix, [0, 1]).all():
        raise OptimizationError("Non-binary allocation.")

    if not (matrix.sum(axis=1) == 1).all():
        raise OptimizationError(
            "Item assignment violation."
        )

    if not (matrix <= feasible).all():
        raise OptimizationError(
            "Pathway eligibility violation."
        )

    counts = matrix.sum(axis=0)

    for j, path in enumerate(PATHS):
        if counts[j] > limits[path]:
            raise OptimizationError(
                f"Capacity violation: {path}"
            )

    item_values = (matrix * values).sum(axis=1)

    objective = float(item_values.sum())

    solver_value = pulp.value(model.objective)

    # A zero objective may be represented by
    # an unused dummy variable in PuLP.

    if solver_value is None and np.all(
        values[feasible == 1] == 0
    ):
        solver_value = 0.0

    if solver_value is None or not np.isclose(
        objective,
        solver_value,
        atol=0.01,
        rtol=0,
    ):
        raise OptimizationError(
            "Objective reconciliation failed."
        )

    assignments = df[keys].copy()

    if "recovery_condition" in df.columns:
        assignments["recovery_condition"] = (
            df["recovery_condition"]
        )

    assignments["optimal_path"] = [
        PATHS[j] for j in matrix.argmax(axis=1)
    ]

    assignments["optimized_net_value"] = item_values

    utilization = pd.DataFrame([
        {
            "pathway": path,
            "assigned_items": int(counts[j]),
            "capacity": int(limits[path]),
            "remaining_capacity": int(
                limits[path] - counts[j]
            ),
            "utilization_pct": (
                100 * counts[j] / limits[path]
                if limits[path] > 0 else 0.0
            ),
            "net_value": float(
                (matrix[:, j] * values[:, j]).sum()
            ),
        }
        for j, path in enumerate(PATHS)
    ])

    summary = {
        "status": status,
        "items": n,
        "objective": objective,
        "disposal_cap_items": limits["disposal"],
        "disposed_items": int(counts[-1]),
        "non_disposal_pct": float(
            100 * (1 - counts[-1] / n)
        ),
        "solver_seconds": solve_seconds,
        "total_seconds": time.perf_counter() - start,
        "decision_variables": len(x),
        "constraints": len(model.constraints),
        "validation_passed": True,
    }

    return {
        "summary": summary,
        "assignments": assignments,
        "utilization": utilization,
    }
