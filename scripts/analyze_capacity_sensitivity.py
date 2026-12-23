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

PATHS = [
    "resell",
    "repair",
    "refurbishment",
    "recycling",
    "disposal"
]

BASE_CAPACITY = {
    "resell": 1500,
    "repair": 2000,
    "refurbishment": 1500,
    "recycling": 2500,
    "disposal": int(N * 0.10)
}

VALUES = df[
    [f"{p}_net_value" for p in PATHS]
].to_numpy(dtype=float)

FEASIBLE = df[
    [f"{p}_feasible" for p in PATHS]
].to_numpy(dtype=int)

print("=" * 75)
print("RECOVERY CAPACITY SENSITIVITY ANALYSIS")
print("=" * 75)

# =====================================================
# 1. NETWORK-STRUCTURED LP FORMULATION
# =====================================================

def solve(capacities):

    model = pulp.LpProblem(
        "Capacity_Sensitivity",
        pulp.LpMaximize
    )

    x = {
        (i, j): pulp.LpVariable(
            f"x_{i}_{j}",
            lowBound=0,
            upBound=int(FEASIBLE[i, j]),
            cat="Continuous"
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

    for j, path in enumerate(PATHS):

        model += (
            pulp.lpSum(
                x[i, j] for i in range(N)
            ) <= capacities[path],
            f"capacity_{path}"
        )

    start = time.perf_counter()

    model.solve(
        pulp.PULP_CBC_CMD(
            msg=False,
            threads=1
        )
    )

    elapsed = time.perf_counter() - start

    assert pulp.LpStatus[model.status] == "Optimal"

    raw = np.array([
        [
            pulp.value(x[i, j])
            for j in range(len(PATHS))
        ]
        for i in range(N)
    ])

    assert np.isfinite(raw).all()

    assert np.allclose(
        raw, np.rint(raw), atol=1e-6
    )

    matrix = np.rint(raw).astype(int)

    assert (matrix.sum(axis=1) == 1).all()
    assert (matrix <= FEASIBLE).all()
    assert np.isin(matrix, [0, 1]).all()

    counts = matrix.sum(axis=0)

    for j, path in enumerate(PATHS):
        assert counts[j] <= capacities[path]

    objective = float(
        (matrix * VALUES).sum()
    )

    assert np.isclose(
        objective,
        pulp.value(model.objective),
        rtol=0,
        atol=0.01
    )

    shadow_prices = {
        path: model.constraints[
            f"capacity_{path}"
        ].pi
        for path in PATHS
    }

    return objective, counts, shadow_prices, elapsed


# =====================================================
# 2. BASELINE RECONCILIATION
# =====================================================

base, counts, shadow, elapsed = solve(
    BASE_CAPACITY
)

assert np.isclose(
    base,
    391321.0471,
    rtol=0,
    atol=0.01
)

print("\nBASELINE OBJECTIVE:", base)

shadow_rows = []

for j, path in enumerate(PATHS):

    shadow_rows.append({
        "Pathway": path,
        "Capacity": BASE_CAPACITY[path],
        "Assigned": int(counts[j]),
        "Slack": BASE_CAPACITY[path] - counts[j],
        "ShadowPrice": shadow[path]
    })

shadow_df = pd.DataFrame(shadow_rows)

print("\nBASELINE SHADOW PRICES")
print(shadow_df.to_string(index=False))

# =====================================================
# 3. ONE-AT-A-TIME CAPACITY EXPANSION
# =====================================================

results = []

for path in PATHS[:-1]:

    for expansion in [0.10, 0.20]:

        capacities = BASE_CAPACITY.copy()

        additional = int(
            capacities[path] * expansion
        )

        capacities[path] += additional

        objective, counts, duals, elapsed = solve(
            capacities
        )

        gain = objective - base

        assert gain >= -0.01

        result = {
            "Pathway": path,
            "ExpansionPct": expansion * 100,
            "OriginalCapacity": BASE_CAPACITY[path],
            "NewCapacity": capacities[path],
            "AdditionalCapacity": additional,
            "Objective": objective,
            "EconomicGain": gain,
            "EconomicGainPct": gain / base * 100,
            "GainPerAdditionalCapacity":
                gain / additional,
            "NonDisposalPct":
                (1 - counts[4] / N) * 100,
            "Seconds": elapsed
        }

        result.update({
            p: int(counts[j])
            for j, p in enumerate(PATHS)
        })

        results.append(result)

        print(
            f"{path:15s}",
            f"+{expansion * 100:.0f}%",
            f"Objective={objective:.2f}",
            f"Gain={gain:.2f}"
        )

# =====================================================
# 4. RANK EXPANSION OPTIONS
# =====================================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    "EconomicGain",
    ascending=False
)

print("\nCAPACITY EXPANSION RESULTS")

print(
    results_df.round(6).to_string(index=False)
)

print("\nHIGHEST ECONOMIC GAIN")
print(results_df.iloc[0].to_string())

print("\nHIGHEST GAIN PER ADDITIONAL CAPACITY")

print(
    results_df.sort_values(
        "GainPerAdditionalCapacity",
        ascending=False
    ).iloc[0].to_string()
)

# =====================================================
# 5. EXPORT
# =====================================================

results_df.to_csv(
    OUTPUT / "capacity_sensitivity.csv",
    index=False
)

shadow_df.to_csv(
    OUTPUT / "capacity_shadow_prices.csv",
    index=False
)

print("\nALL OPTIMALITY AND FEASIBILITY CHECKS PASSED")
print("CAPACITY SENSITIVITY COMPLETE")
