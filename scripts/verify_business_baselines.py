from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.business_engine import run_business_scenario

from src.recovery_input import (
    sample_csv_bytes,
    REQUIRED_COLUMNS,
)

from src.recovery_optimizer import DEFAULT_CAPACITIES

from src.recovery_economics import (
    DEFAULT_ECONOMICS,
    PathEconomics,
)

OUTPUT = ROOT / "results/audit/business_baselines"
OUTPUT.mkdir(parents=True, exist_ok=True)

historical = pd.read_csv(
    ROOT / "results/audit/simulated_returns.csv",
    dtype={
        "order_id": str,
        "order_item_id": str,
    },
)

content = historical[
    list(REQUIRED_COLUMNS)
].to_csv(index=False).encode("utf-8")

custom = {
    **DEFAULT_ECONOMICS,
    "repair": PathEconomics(
        0.65, 0.20, 0.80
    ),
}

scenarios = [
    (
        "External sample",
        sample_csv_bytes(),
        {
            "resell": 3,
            "repair": 2,
            "refurbishment": 2,
            "recycling": 4,
        },
        0.25,
        DEFAULT_ECONOMICS,
    ),
    (
        "Historical balanced",
        content,
        DEFAULT_CAPACITIES,
        0.10,
        DEFAULT_ECONOMICS,
    ),
    (
        "Higher repair cost",
        content,
        DEFAULT_CAPACITIES,
        0.10,
        custom,
    ),
    (
        "Zero disposal",
        content,
        DEFAULT_CAPACITIES,
        0.0,
        DEFAULT_ECONOMICS,
    ),
]

reports = []

for name, data, capacities, cap, economics in scenarios:

    result = run_business_scenario(
        data,
        capacities,
        cap,
        economics,
    )

    report = result["benchmarks"].copy()

    report.insert(0, "scenario", name)

    reports.append(report)

    print(f"\n===== {name.upper()} =====")

    print(report.round(6).to_string(index=False))

    assert result["summary"]["validation_passed"]

    valid = report[
        report.validation_passed
    ]

    assert (
        valid.objective
        <= result["summary"]["objective"] + 1e-7
    ).all()

    if name == "Historical balanced":

        assert np.isclose(
            result["summary"]["objective"],
            391321.0471,
            atol=0.01,
            rtol=0,
        )

        expected = {
            "rule_based": 384990.6112,
            "economic_greedy": 389449.3592,
        }

        for strategy, target in expected.items():

            row = report[
                report.strategy.eq(strategy)
            ].iloc[0]

            assert row.validation_passed

            assert np.isclose(
                row.objective,
                target,
                atol=0.01,
                rtol=0,
            ), (
                strategy,
                row.objective,
                target,
            )

combined = pd.concat(
    reports,
    ignore_index=True,
)

combined.to_csv(
    OUTPUT / "dynamic_baseline_comparison.csv",
    index=False,
)

assert len(combined) == 12

print("\nScenarios evaluated:", len(scenarios))
print("Strategy evaluations:", len(combined))

print("DYNAMIC BASELINE VERIFICATION PASSED")
