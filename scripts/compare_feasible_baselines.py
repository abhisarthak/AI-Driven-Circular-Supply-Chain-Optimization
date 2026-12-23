from pathlib import Path
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/audit"

df = pd.read_csv(
    OUTPUT / "simulated_returns.csv"
).reset_index(drop=True)

N = len(df)

assert N == 5567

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
print("FAIR BASELINE COMPARISON")
print("=" * 75)

# =====================================================
# 1. COMMON SOLUTION VALIDATOR
# =====================================================

def validate(matrix):

    assert matrix.shape == (N, len(PATHS))
    assert np.isin(matrix, [0, 1]).all()
    assert (matrix.sum(axis=1) == 1).all()
    assert (matrix <= FEASIBLE).all()

    counts = matrix.sum(axis=0)

    for j, path in enumerate(PATHS):

        assert counts[j] <= CAPACITIES[path], (
            path, counts[j], CAPACITIES[path]
        )

    return counts


def summarize(name, matrix, elapsed):

    counts = validate(matrix)

    objective = float(
        (matrix * VALUES).sum()
    )

    result = {
        "Method": name,
        "Feasible": True,
        "Objective": objective,
        "NonDisposalPct":
            (1 - counts[4] / N) * 100,
        "Seconds": elapsed
    }

    result.update({
        path: int(counts[j])
        for j, path in enumerate(PATHS)
    })

    return result


# =====================================================
# 2. DETERMINISTIC ITEM PRIORITY
# =====================================================

condition_priority = {
    "excellent": 0,
    "good": 1,
    "repairable": 2,
    "low_recovery": 3
}

df["condition_priority"] = (
    df["recovery_condition"]
    .map(condition_priority)
)

assert df["condition_priority"].notna().all()

order = df.sort_values(
    [
        "condition_priority",
        "price",
        "order_id",
        "order_item_id"
    ],
    ascending=[True, False, True, True]
).index.to_numpy()

# =====================================================
# 3. RULE-BASED FEASIBLE HEURISTIC
# =====================================================

preferences = {
    "excellent": [
        "resell", "recycling", "disposal"
    ],
    "good": [
        "resell", "repair",
        "recycling", "disposal"
    ],
    "repairable": [
        "repair", "refurbishment",
        "recycling", "disposal"
    ],
    "low_recovery": [
        "recycling", "disposal"
    ]
}


def build_heuristic(economic=False):

    start = time.perf_counter()

    remaining = CAPACITIES.copy()

    matrix = np.zeros(
        (N, len(PATHS)),
        dtype=int
    )

    for i in order:

        condition = df.at[
            i, "recovery_condition"
        ]

        if economic:

            ranked = np.argsort(
                -VALUES[i],
                kind="stable"
            )

            candidates = [
                PATHS[j] for j in ranked
            ]

        else:

            candidates = preferences[condition]

        assigned = False

        for path in candidates:

            j = PATHS.index(path)

            if (
                FEASIBLE[i, j] == 1
                and remaining[path] > 0
            ):

                matrix[i, j] = 1
                remaining[path] -= 1
                assigned = True
                break

        if not assigned:

            raise RuntimeError(
                f"No feasible assignment for item {i}"
            )

    elapsed = time.perf_counter() - start

    validate(matrix)

    return matrix, elapsed


rule_matrix, rule_time = build_heuristic(
    economic=False
)

greedy_matrix, greedy_time = build_heuristic(
    economic=True
)

# =====================================================
# 4. LOAD VERIFIED MILP SOLUTION
# =====================================================

optimal = pd.read_csv(
    OUTPUT / "milp_balanced_assignments.csv"
)

assert len(optimal) == N

aligned = df[
    ["order_id", "order_item_id"]
].merge(
    optimal[
        [
            "order_id",
            "order_item_id",
            "optimal_path"
        ]
    ],
    on=["order_id", "order_item_id"],
    how="left",
    validate="one_to_one"
)

assert aligned["optimal_path"].notna().all()

milp_matrix = np.zeros(
    (N, len(PATHS)),
    dtype=int
)

for i, path in enumerate(
    aligned["optimal_path"]
):

    milp_matrix[i, PATHS.index(path)] = 1

validate(milp_matrix)

# =====================================================
# 5. COMPARE ALL FEASIBLE METHODS
# =====================================================

results = pd.DataFrame([
    summarize(
        "Rule-Based Heuristic",
        rule_matrix,
        rule_time
    ),
    summarize(
        "Economic Greedy",
        greedy_matrix,
        greedy_time
    ),
    summarize(
        "MILP",
        milp_matrix,
        np.nan
    )
])

optimal_value = results.loc[
    results["Method"] == "MILP",
    "Objective"
].iloc[0]

assert np.isclose(
    optimal_value,
    391321.0471,
    rtol=0,
    atol=0.01
)

assert (
    results["Objective"]
    <= optimal_value + 0.01
).all()

results["AbsoluteGapToMILP"] = (
    optimal_value - results["Objective"]
)

results["OptimalityGapPct"] = (
    results["AbsoluteGapToMILP"]
    / optimal_value * 100
)

results["MILPImprovementPct"] = (
    results["AbsoluteGapToMILP"]
    / results["Objective"] * 100
)

print("\nFEASIBLE BENCHMARK RESULTS")

print(
    results.round(6).to_string(index=False)
)

heuristics = results.loc[
    results["Method"] != "MILP"
]

best_baseline = heuristics.sort_values(
    "Objective",
    ascending=False
).iloc[0]

print("\nSTRONGEST FEASIBLE BASELINE")

print("Method:", best_baseline["Method"])

print(
    "Baseline objective:",
    best_baseline["Objective"]
)

print("MILP objective:", optimal_value)

print(
    "Absolute improvement:",
    best_baseline["AbsoluteGapToMILP"]
)

print(
    "Percentage improvement:",
    best_baseline["MILPImprovementPct"]
)

print("\nHISTORICAL BASELINE")

print("Historical objective: 372804.9074")
print("Status: INFEASIBLE")
print("Excluded from fair comparison")

# =====================================================
# 6. EXPORT REPRODUCIBLE RESULTS
# =====================================================

results.to_csv(
    OUTPUT / "feasible_baseline_comparison.csv",
    index=False
)

assignments = df[
    [
        "order_id",
        "order_item_id",
        "recovery_condition"
    ]
].copy()

for name, matrix in [
    ("rule_based", rule_matrix),
    ("economic_greedy", greedy_matrix),
    ("milp", milp_matrix)
]:

    assignments[f"{name}_path"] = [
        PATHS[j]
        for j in matrix.argmax(axis=1)
    ]

    assignments[f"{name}_net_value"] = (
        matrix * VALUES
    ).sum(axis=1)

assignments.to_csv(
    OUTPUT / "feasible_baseline_assignments.csv",
    index=False
)

print("\nALL FEASIBILITY CHECKS PASSED")
print("FAIR BASELINE COMPARISON COMPLETE")
