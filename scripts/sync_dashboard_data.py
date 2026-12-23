from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / "results/audit"
DASHBOARD = ROOT / "data/dashboard"

print("=" * 75)
print("DASHBOARD DATA SYNCHRONIZATION")
print("=" * 75)

# 1. Load independently verified optimization results

scenarios = pd.read_csv(
    AUDIT / "milp_scenario_reproduction.csv"
)

assert len(scenarios) == 5
assert scenarios["Status"].eq("Optimal").all()
assert scenarios["HistoricalMatch"].all()

names = {
    20: "Profit Focused (20%)",
    10: "Balanced (10%)",
    5: "Green (5%)",
    2: "Highly Circular (2%)",
    0: "Zero Disposal (0%)"
}

scenarios["scenario"] = (
    scenarios["DisposalCapPct"].map(names)
)

assert scenarios["scenario"].notna().all()

dashboard_scenarios = scenarios.rename(
    columns={
        "Objective": "objective_value",
        "CircularRecoveryPct":
            "circular_recovery_rate",
        "disposal": "disposal_items",
        "EconomicCost": "economic_cost_vs_best",
        "EconomicCostPct": "economic_cost_pct",
        "DisposalCapPct": "max_disposal_pct"
    }
)

columns = [
    "scenario",
    "objective_value",
    "circular_recovery_rate",
    "disposal_items",
    "resell",
    "repair",
    "refurbishment",
    "recycling",
    "economic_cost_vs_best",
    "economic_cost_pct",
    "max_disposal_pct"
]

dashboard_scenarios = dashboard_scenarios[
    columns
]

# 2. Reconcile historical dashboard values

old = pd.read_csv(
    DASHBOARD / "scenario_comparison.csv"
)

merged = old.merge(
    dashboard_scenarios,
    on="scenario",
    suffixes=("_old", "_new"),
    validate="one_to_one"
)

assert len(merged) == 5

for column in columns:

    if column == "scenario":
        continue

    if column not in old.columns:
        continue

    assert np.allclose(
        merged[f"{column}_old"],
        merged[f"{column}_new"],
        rtol=0,
        atol=0.00001
    ), column

print("Historical scenario reconciliation: PASS")

dashboard_scenarios.to_csv(
    DASHBOARD / "scenario_comparison.csv",
    index=False
)

# 3. Export additional verified datasets

files = [
    "feasible_baseline_comparison.csv",
    "capacity_sensitivity.csv",
    "capacity_shadow_prices.csv",
    "ml_baseline_metrics.csv",
    "temporal_split_summary.csv",
    "temporal_validation_metrics.csv",
    "temporal_test_metrics.csv",
    "milp_lp_relaxation.csv",
    "return_risk_summary.csv"
]

for filename in files:

    frame = pd.read_csv(AUDIT / filename)

    assert not frame.empty

    frame.to_csv(
        DASHBOARD / filename,
        index=False
    )

    print(
        "Synchronized:",
        filename,
        frame.shape
    )

# 4. Final verification

baseline = pd.read_csv(
    DASHBOARD / "feasible_baseline_comparison.csv"
)

assert baseline["Feasible"].all()

greedy = baseline.loc[
    baseline["Method"] == "Economic Greedy"
].iloc[0]

assert np.isclose(
    greedy["MILPImprovementPct"],
    0.4805985311786897
)

capacity = pd.read_csv(
    DASHBOARD / "capacity_sensitivity.csv"
)

assert len(capacity) == 8

assert np.isclose(
    capacity["EconomicGain"].max(),
    3814.9272
)

temporal = pd.read_csv(
    DASHBOARD / "temporal_test_metrics.csv"
)

assert len(temporal) == 1

print("\nVERIFIED DASHBOARD METRICS")

print(
    "Feasible baseline improvement:",
    greedy["MILPImprovementPct"]
)

print(
    "Maximum capacity expansion gain:",
    capacity["EconomicGain"].max()
)

print(
    "Chronological ROC AUC:",
    temporal["ROC_AUC"].iloc[0]
)

print("\nALL SYNCHRONIZATION CHECKS PASSED")
print("DASHBOARD DATA READY")
