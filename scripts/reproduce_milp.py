from pathlib import Path
import time

import numpy as np
import pandas as pd
import pulp

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/audit"

df = pd.read_csv(
    OUTPUT / "simulated_returns.csv"
).reset_index(drop=True)

N = len(df)

assert N == 5567

assert not df.duplicated(
    ["order_id", "order_item_id"]
).any()

PATHS = [
    "resell",
    "repair",
    "refurbishment",
    "recycling",
    "disposal"
]

CAPACITIES = {
    "resell": 1500,
    "repair": 2000,
    "refurbishment": 1500,
    "recycling": 2500
}

VALUES = df[
    [f"{p}_net_value" for p in PATHS]
].to_numpy(dtype=float)

FEASIBLE = df[
    [f"{p}_feasible" for p in PATHS]
].to_numpy(dtype=int)

assert np.isfinite(VALUES).all()
assert np.isin(FEASIBLE, [0, 1]).all()

print("=" * 75)
print("INDEPENDENT MILP REPRODUCTION")
print("=" * 75)

print("PuLP version:", pulp.__version__)
print("Available solvers:", pulp.listSolvers(
    onlyAvailable=True
))

# =====================================================
# 1. INDEPENDENT SOLUTION VALIDATOR
# =====================================================

def validate_solution(matrix, disposal_cap):

    assert matrix.shape == (N, len(PATHS))

    assert np.isin(matrix, [0, 1]).all()

    # Exactly one pathway per item
    assert (matrix.sum(axis=1) == 1).all()

    # No prohibited pathway
    assert (matrix <= FEASIBLE).all()

    counts = matrix.sum(axis=0)

    # Processing capacities
    for path, capacity in CAPACITIES.items():

        j = PATHS.index(path)

        assert counts[j] <= capacity

    # Disposal capacity
    assert counts[4] <= disposal_cap

    objective = float(
        (matrix * VALUES).sum()
    )

    return objective, counts


# =====================================================
# 2. MILP SOLVER
# =====================================================

def solve_scenario(alpha, continuous=False):

    disposal_cap = int(N * alpha)

    model = pulp.LpProblem(
        "Circular_Recovery",
        pulp.LpMaximize
    )

    category = (
        "Continuous" if continuous else "Binary"
    )

    x = {
        (i, j): pulp.LpVariable(
            f"x_{i}_{j}",
            lowBound=0,
            upBound=1,
            cat=category
        )
        for i in range(N)
        for j in range(len(PATHS))
    }

    model += pulp.lpSum(
        VALUES[i, j] * x[i, j]
        for i in range(N)
        for j in range(len(PATHS))
    )

    for i in range(N):

        model += pulp.lpSum(
            x[i, j]
            for j in range(len(PATHS))
        ) == 1

    for i in range(N):

        for j in range(len(PATHS)):

            model += (
                x[i, j] <= int(FEASIBLE[i, j])
            )

    for path, capacity in CAPACITIES.items():

        j = PATHS.index(path)

        model += pulp.lpSum(
            x[i, j] for i in range(N)
        ) <= capacity

    model += pulp.lpSum(
        x[i, 4] for i in range(N)
    ) <= disposal_cap

    variable_count = len(model.variables())
    constraint_count = len(model.constraints)

    assert variable_count == 27835
    assert constraint_count == 33407

    start = time.perf_counter()

    model.solve(
        pulp.PULP_CBC_CMD(
            msg=False,
            gapRel=0,
            threads=1
        )
    )

    elapsed = time.perf_counter() - start

    status = pulp.LpStatus[model.status]

    assert status == "Optimal", status

    raw = np.array([
        [
            pulp.value(x[i, j])
            for j in range(len(PATHS))
        ]
        for i in range(N)
    ], dtype=float)

    assert np.isfinite(raw).all()

    solver_objective = float(
        pulp.value(model.objective)
    )

    if continuous:

        assert np.all(raw >= -1e-6)
        assert np.all(raw <= 1 + 1e-6)
        assert np.allclose(
            raw.sum(axis=1), 1, atol=1e-6
        )
        assert np.all(raw <= FEASIBLE + 1e-6)

        for path, capacity in CAPACITIES.items():
            assert (
                raw[:, PATHS.index(path)].sum()
                <= capacity + 1e-6
            )

        assert (
            raw[:, 4].sum()
            <= disposal_cap + 1e-6
        )

        return {
            "Objective": solver_objective,
            "Status": status,
            "FractionalVariables": int(
                (
                    np.abs(raw - np.rint(raw))
                    > 1e-6
                ).sum()
            ),
            "Seconds": elapsed
        }

    assert np.allclose(
        raw, np.rint(raw), atol=1e-6
    )

    matrix = np.rint(raw).astype(int)

    objective, counts = validate_solution(
        matrix, disposal_cap
    )

    assert np.isclose(
        objective,
        solver_objective,
        rtol=0,
        atol=0.01
    )

    result = {
        "DisposalCapPct": alpha * 100,
        "DisposalCapItems": disposal_cap,
        "Status": status,
        "Variables": variable_count,
        "Constraints": constraint_count,
        "Objective": objective,
        "CircularRecoveryPct":
            (1 - counts[4] / N) * 100,
        "Seconds": elapsed
    }

    result.update({
        path: int(counts[j])
        for j, path in enumerate(PATHS)
    })

    return result, matrix


# =====================================================
# 3. REPRODUCE FIVE HISTORICAL SCENARIOS
# =====================================================

references = {
    0.20: 392359.4873,
    0.10: 391321.0471,
    0.05: 389319.4050,
    0.02: 387540.5665,
    0.00: 385064.1780
}

results = []
solutions = {}

for alpha, expected in references.items():

    print("\n" + "-" * 75)
    print("SOLVING DISPOSAL CAP:", alpha)

    result, matrix = solve_scenario(alpha)

    result["HistoricalObjective"] = expected

    result["Difference"] = (
        result["Objective"] - expected
    )

    result["HistoricalMatch"] = np.isclose(
        result["Objective"],
        expected,
        rtol=0,
        atol=0.01
    )

    print(pd.Series(result).to_string())

    assert result["HistoricalMatch"]

    results.append(result)
    solutions[alpha] = matrix

    print("ALL CONSTRAINT CHECKS: PASS")

scenario_df = pd.DataFrame(results)

# Tightening a constraint cannot increase
# the maximum achievable objective.

assert np.all(
    np.diff(scenario_df["Objective"]) <= 0.01
)

best = scenario_df["Objective"].max()

scenario_df["EconomicCost"] = (
    best - scenario_df["Objective"]
)

scenario_df["EconomicCostPct"] = (
    scenario_df["EconomicCost"] / best * 100
)

print("\nFINAL SCENARIO RESULTS")

print(
    scenario_df.round(6).to_string(index=False)
)

# =====================================================
# 4. LP RELAXATION OPTIMALITY CROSS-CHECK
# =====================================================

print("\nLP RELAXATION: BALANCED SCENARIO")

lp = solve_scenario(
    0.10,
    continuous=True
)

milp_value = scenario_df.loc[
    scenario_df["DisposalCapPct"] == 10,
    "Objective"
].iloc[0]

gap = lp["Objective"] - milp_value

assert gap >= -0.01

print("MILP objective:", milp_value)
print("LP upper bound:", lp["Objective"])
print("Absolute integrality gap:", gap)
print(
    "Fractional LP variables:",
    lp["FractionalVariables"]
)

# =====================================================
# 5. EXPORT VERIFIED RESULTS
# =====================================================

scenario_df.to_csv(
    OUTPUT / "milp_scenario_reproduction.csv",
    index=False
)

balanced = solutions[0.10]

assignments = df[
    [
        "order_id",
        "order_item_id",
        "recovery_condition"
    ]
].copy()

assignments["optimal_path"] = [
    PATHS[j]
    for j in balanced.argmax(axis=1)
]

assignments["optimized_net_value"] = (
    balanced * VALUES
).sum(axis=1)

assignments.to_csv(
    OUTPUT / "milp_balanced_assignments.csv",
    index=False
)

pd.DataFrame([{
    "MILPObjective": milp_value,
    "LPUpperBound": lp["Objective"],
    "IntegralityGap": gap,
    "FractionalLPVariables":
        lp["FractionalVariables"]
}]).to_csv(
    OUTPUT / "milp_lp_relaxation.csv",
    index=False
)

print("\nALL FIVE SCENARIOS REPRODUCED")
print("MILP AUDIT COMPLETE")
