from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.recovery_input import (
    sample_csv_bytes,
    REQUIRED_COLUMNS,
)

from src.business_engine import (
    run_business_scenario,
)

from src.recovery_optimizer import (
    DEFAULT_CAPACITIES,
)

OUTPUT = ROOT / "results/audit/business_engine"
OUTPUT.mkdir(parents=True, exist_ok=True)

sample = sample_csv_bytes()

(OUTPUT / "sample_returns.csv").write_bytes(
    sample
)

print("===== EXTERNAL SAMPLE DATA =====")

print(sample.decode())

result = run_business_scenario(
    sample,
    {
        "resell": 3,
        "repair": 2,
        "refurbishment": 2,
        "recycling": 4,
    },
    disposal_fraction=0.25,
)

print("===== OPTIMAL ITEM DECISIONS =====")

print(
    result["assignments"]
    .round(4)
    .to_string(index=False)
)

print("\n===== FINANCIAL SUMMARY =====")

for key, value in result["financials"].items():
    print(key, round(value, 4))

print("\n===== CAPACITY UTILIZATION =====")

print(
    result["utilization"]
    .round(4)
    .to_string(index=False)
)

assert result["summary"]["items"] == 8
assert result["summary"]["validation_passed"]

result["assignments"].to_csv(
    OUTPUT / "sample_assignments.csv",
    index=False,
)

result["utilization"].to_csv(
    OUTPUT / "sample_utilization.csv",
    index=False,
)

print("\n===== HISTORICAL CSV RECONCILIATION =====")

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

reproduced = run_business_scenario(
    content,
    DEFAULT_CAPACITIES,
    disposal_fraction=0.10,
)

assert reproduced["summary"]["items"] == 5567

assert np.isclose(
    reproduced["summary"]["objective"],
    391321.0471,
    atol=0.01,
    rtol=0,
)

print(
    "Historical objective:",
    reproduced["summary"]["objective"],
)

print(
    "Historical financials:",
    reproduced["financials"],
)

pd.DataFrame([
    {
        "scenario": "External sample",
        **result["summary"],
        **result["financials"],
    },
    {
        "scenario": "Historical simulated returns",
        **reproduced["summary"],
        **reproduced["financials"],
    },
]).to_csv(
    OUTPUT / "pipeline_verification.csv",
    index=False,
)

print("\nEND-TO-END BUSINESS PIPELINE VERIFIED")
