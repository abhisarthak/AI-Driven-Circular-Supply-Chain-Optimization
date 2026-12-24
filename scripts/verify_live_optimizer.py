from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.recovery_optimizer import (
    solve_recovery,
    DEFAULT_CAPACITIES,
    InfeasibleScenario,
)

df = pd.read_csv(
    ROOT / "results/audit/simulated_returns.csv"
)

OUTPUT = ROOT / "results/audit/live_optimizer"
OUTPUT.mkdir(parents=True, exist_ok=True)

references = {
    0.20: 392359.4873,
    0.10: 391321.0471,
    0.05: 389319.4050,
    0.02: 387540.5665,
    0.00: 385064.1780,
}

rows = []

for alpha, expected in references.items():

    result = solve_recovery(
        df,
        DEFAULT_CAPACITIES,
        alpha,
    )

    summary = result["summary"]

    difference = summary["objective"] - expected

    assert np.isclose(
        summary["objective"],
        expected,
        atol=0.01,
        rtol=0,
    )

    rows.append({
        "disposal_cap_pct": alpha * 100,
        **summary,
        "historical_objective": expected,
        "difference": difference,
        "historical_match": True,
    })

    print(
        f"Disposal cap: {alpha:.0%}",
        "| Objective:",
        round(summary["objective"], 4),
        "| Variables:",
        summary["decision_variables"],
        "| Constraints:",
        summary["constraints"],
        "| Total seconds:",
        round(summary["total_seconds"], 4),
        "| PASS",
    )

    if alpha == 0.10:

        result["assignments"].to_csv(
            OUTPUT / "balanced_assignments.csv",
            index=False,
        )

        result["utilization"].to_csv(
            OUTPUT / "balanced_utilization.csv",
            index=False,
        )

report = pd.DataFrame(rows)

assert np.all(
    np.diff(report["objective"]) <= 0.01
)

report.to_csv(
    OUTPUT / "historical_reconciliation.csv",
    index=False,
)

print("\n===== HISTORICAL RECONCILIATION =====")
print(report.round(6).to_string(index=False))

print("\n===== VARIABLE DATASET SIZE =====")

for n in [1, 10, 100, 1000]:

    sample = df.head(n)

    result = solve_recovery(
        sample,
        {p: n for p in DEFAULT_CAPACITIES},
        0.10,
    )

    assert len(result["assignments"]) == n

    print("Items:", n, "| PASS")

print("\n===== INFEASIBLE SCENARIO =====")

try:
    solve_recovery(
        df.head(10),
        {p: 0 for p in DEFAULT_CAPACITIES},
        0.10,
    )
except InfeasibleScenario as exc:
    print("Correctly rejected:", exc)
else:
    raise AssertionError(
        "Infeasible scenario was not rejected."
    )

print("\nLIVE OPTIMIZER VERIFICATION PASSED")
