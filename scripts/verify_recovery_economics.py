from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.recovery_economics import (
    prepare_recovery_data,
    DEFAULT_ECONOMICS,
    PathEconomics,
)

from src.recovery_optimizer import (
    PATHS,
    DEFAULT_CAPACITIES,
    solve_recovery,
)

original = pd.read_csv(
    ROOT / "results/audit/simulated_returns.csv"
)

prepared = prepare_recovery_data(original)

assert len(prepared) == len(original)

rows = []

for path in PATHS:

    value = f"{path}_net_value"
    feasible = f"{path}_feasible"

    error = np.abs(
        prepared[value].to_numpy()
        - original[value].to_numpy()
    )

    mismatches = (
        prepared[feasible].to_numpy()
        != original[feasible].to_numpy()
    ).sum()

    assert error.max() < 1e-8
    assert mismatches == 0

    rows.append({
        "pathway": path,
        "items_verified": len(original),
        "maximum_value_error": error.max(),
        "eligibility_mismatches": mismatches,
        "passed": True,
    })

report = pd.DataFrame(rows)

print("===== ECONOMIC RECONCILIATION =====")
print(report.to_string(index=False))

print(
    "\nEconomic calculations verified:",
    len(original) * len(PATHS)
)

print(
    "Eligibility calculations verified:",
    len(original) * len(PATHS)
)

print("\n===== INTEGRATED OPTIMIZATION =====")

base = solve_recovery(
    prepared,
    DEFAULT_CAPACITIES,
    0.10,
)

assert np.isclose(
    base["summary"]["objective"],
    391321.0471,
    atol=0.01,
    rtol=0,
)

print(
    "Default economic objective:",
    base["summary"]["objective"]
)

print("\n===== CUSTOM ECONOMIC SCENARIO =====")

custom = {
    **DEFAULT_ECONOMICS,
    "repair": PathEconomics(
        revenue_fraction=0.65,
        processing_fraction=0.20,
        freight_multiplier=0.80,
    ),
}

custom_data = prepare_recovery_data(
    original, custom
)

changed = solve_recovery(
    custom_data,
    DEFAULT_CAPACITIES,
    0.10,
)

assert (
    changed["summary"]["objective"]
    <= base["summary"]["objective"] + 0.01
)

comparison = pd.DataFrame([
    {
        "scenario": "Default economics",
        **base["summary"],
    },
    {
        "scenario": "Higher repair cost",
        **changed["summary"],
    },
])

print(comparison.round(6).to_string(index=False))

OUTPUT = ROOT / "results/audit/recovery_economics"
OUTPUT.mkdir(parents=True, exist_ok=True)

report.to_csv(
    OUTPUT / "economic_reconciliation.csv",
    index=False,
)

comparison.to_csv(
    OUTPUT / "economic_scenario_comparison.csv",
    index=False,
)

changed["utilization"].to_csv(
    OUTPUT / "custom_scenario_utilization.csv",
    index=False,
)

print("\nRECOVERY ECONOMICS VERIFICATION PASSED")
