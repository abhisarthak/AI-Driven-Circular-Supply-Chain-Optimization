from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/audit"
OUTPUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(
    ROOT / "data/processed/master_supply_chain_data.csv"
)

assert len(df) == 110189

assert not df.duplicated(
    ["order_id", "order_item_id"]
).any()

assert df["price"].notna().all()
assert df["freight_value"].notna().all()

print("=" * 75)
print("RETURN SIMULATION REPRODUCTION")
print("=" * 75)

# 1. Return risk score

df["return_risk_score"] = 0

df.loc[
    df["average_review_score"] <= 2,
    "return_risk_score"
] += 3

df.loc[
    df["average_review_score"] == 3,
    "return_risk_score"
] += 1

df.loc[
    df["is_late_delivery"] == 1,
    "return_risk_score"
] += 2

price_75 = df["price"].quantile(0.75)

df.loc[
    df["price"] >= price_75,
    "return_risk_score"
] += 1

probability_map = {
    0: 0.02,
    1: 0.04,
    2: 0.07,
    3: 0.12,
    4: 0.18,
    5: 0.25,
    6: 0.35
}

df["return_probability"] = (
    df["return_risk_score"].map(probability_map)
)

assert df["return_probability"].notna().all()

# 2. Reproduce historical random simulation

np.random.seed(42)

df["is_returned"] = np.random.binomial(
    n=1,
    p=df["return_probability"]
)

print("\nPrice 75th percentile:", price_75)

print("\nRETURN RISK DISTRIBUTION")

risk_summary = df.groupby(
    "return_risk_score"
).agg(
    Items=("is_returned", "size"),
    Probability=("return_probability", "first"),
    SimulatedReturns=("is_returned", "sum")
)

risk_summary["ExpectedReturns"] = (
    risk_summary["Items"]
    * risk_summary["Probability"]
)

print(risk_summary.to_string())

p = df["return_probability"].to_numpy()

expected = p.sum()
variance = (p * (1 - p)).sum()
std = np.sqrt(variance)

observed = int(df["is_returned"].sum())

print("\nSIMULATION STATISTICS")
print("Total items:", len(df))
print("Expected returns:", expected)
print("Simulated returns:", observed)
print("Simulated return rate:", observed / len(df))
print("Return count standard deviation:", std)
print("Standardized deviation:", (observed - expected) / std)

print(
    "Approximate 95% simulation interval:",
    expected - 1.96 * std,
    expected + 1.96 * std
)

# 3. Recovery condition score

df["recovery_score"] = 0

df.loc[
    df["average_review_score"] >= 4,
    "recovery_score"
] += 3

df.loc[
    df["average_review_score"] == 3,
    "recovery_score"
] += 2

df.loc[
    df["average_review_score"] <= 2,
    "recovery_score"
] += 1

df.loc[
    df["is_late_delivery"] == 0,
    "recovery_score"
] += 1

price_median = df["price"].median()

df.loc[
    df["price"] >= price_median,
    "recovery_score"
] += 1

df["recovery_condition"] = np.select(
    [
        df["recovery_score"] >= 5,
        df["recovery_score"] >= 4,
        df["recovery_score"] >= 2
    ],
    [
        "excellent",
        "good",
        "repairable"
    ],
    default="low_recovery"
)

returns = df.loc[
    df["is_returned"] == 1
].copy()

print("\nRECOVERY CONDITION DISTRIBUTION")
print(returns["recovery_condition"].value_counts())

print("\nLATE DELIVERY DISTRIBUTION")
print(returns["is_late_delivery"].value_counts())

# 4. Final historical pathway economics

P = returns["price"]
F = returns["freight_value"]

returns["reverse_logistics_cost"] = 0.80 * F

returns["resell_net_value"] = (
    0.70 * P - 0.80 * F
)

returns["repair_net_value"] = (
    0.53 * P - 0.80 * F
)

returns["refurbishment_net_value"] = (
    0.50 * P - 0.80 * F
)

returns["recycling_net_value"] = (
    0.07 * P - 0.80 * F
)

returns["disposal_net_value"] = -0.05 * P

# 5. Pathway feasibility

pathways = [
    "resell",
    "repair",
    "refurbishment",
    "recycling",
    "disposal"
]

allowed = {
    "excellent": [
        "resell", "recycling", "disposal"
    ],
    "good": [
        "resell", "repair", "recycling", "disposal"
    ],
    "repairable": [
        "repair", "refurbishment",
        "recycling", "disposal"
    ],
    "low_recovery": [
        "recycling", "disposal"
    ]
}

for path in pathways:

    returns[f"{path}_feasible"] = (
        returns["recovery_condition"]
        .map(lambda condition: int(
            path in allowed[condition]
        ))
    )

print("\nFEASIBILITY DISTRIBUTION")

for path in pathways:
    print(
        path,
        returns[f"{path}_feasible"].sum()
    )

# 6. Reproduce original heuristic

baseline_map = {
    "excellent": "resell",
    "good": "refurbishment",
    "repairable": "repair",
    "low_recovery": "recycling"
}

returns["baseline_path"] = (
    returns["recovery_condition"].map(baseline_map)
)

returns["baseline_net_value"] = [
    row[f"{row['baseline_path']}_net_value"]
    for _, row in returns.iterrows()
]

returns["baseline_feasible"] = [
    row[f"{row['baseline_path']}_feasible"]
    for _, row in returns.iterrows()
]

baseline_total = returns["baseline_net_value"].sum()

print("\nHISTORICAL BASELINE")
print(returns["baseline_path"].value_counts())

print("Baseline recovery value:", baseline_total)

print(
    "Prohibited pathway assignments:",
    (returns["baseline_feasible"] == 0).sum()
)

capacities = {
    "resell": 1500,
    "repair": 2000,
    "refurbishment": 1500,
    "recycling": 2500,
    "disposal": int(len(returns) * 0.10)
}

print("\nCAPACITY VIOLATIONS")

counts = returns["baseline_path"].value_counts()

for path, capacity in capacities.items():

    assigned = counts.get(path, 0)

    print(
        path,
        "assigned:", assigned,
        "capacity:", capacity,
        "excess:", max(0, assigned - capacity)
    )

# 7. Historical reconciliation

assert len(returns) == 5567

assert returns["is_late_delivery"].sum() == 1700

assert np.isclose(
    baseline_total,
    372804.9074,
    rtol=0,
    atol=0.01
)

assert (returns["baseline_feasible"] == 0).sum() == 1117

print("\nHISTORICAL REPRODUCTION: PASS")

# 8. Export audited simulation

columns = [
    "order_id",
    "order_item_id",
    "price",
    "freight_value",
    "average_review_score",
    "is_late_delivery",
    "return_risk_score",
    "return_probability",
    "recovery_score",
    "recovery_condition",
    "reverse_logistics_cost",
    "baseline_path",
    "baseline_net_value",
    "baseline_feasible"
]

columns += [
    f"{path}_net_value" for path in pathways
]

columns += [
    f"{path}_feasible" for path in pathways
]

returns[columns].to_csv(
    OUTPUT / "simulated_returns.csv",
    index=False
)

risk_summary.to_csv(
    OUTPUT / "return_risk_summary.csv"
)

print("\nRETURN SIMULATION AUDIT COMPLETE")
