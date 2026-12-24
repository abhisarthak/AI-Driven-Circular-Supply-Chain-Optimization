from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.return_simulation import (
    prepare_simulation_population,
    simulate_returns,
)

from src.business_engine import run_business_scenario

from src.recovery_input import REQUIRED_COLUMNS

from src.recovery_optimizer import DEFAULT_CAPACITIES


source = pd.read_csv(
    ROOT / "data/processed/master_supply_chain_data.csv"
)

historical = pd.read_csv(
    ROOT / "results/audit/simulated_returns.csv",
    dtype={
        "order_id": str,
        "order_item_id": str,
    },
)

population = prepare_simulation_population(source)

reproduced = simulate_returns(population, 42)

assert len(population) == 110189
assert len(reproduced) == 5567

columns = [
    "order_id",
    "order_item_id",
    "return_risk_score",
    "return_probability",
    "recovery_score",
    "recovery_condition",
]

pd.testing.assert_frame_equal(
    reproduced[columns].reset_index(drop=True),
    historical[columns].reset_index(drop=True),
    check_dtype=False,
    check_exact=False,
    atol=1e-12,
    rtol=0,
)

pd.testing.assert_frame_equal(
    reproduced,
    simulate_returns(population, 42),
)

content = reproduced[
    list(REQUIRED_COLUMNS)
].to_csv(index=False).encode("utf-8")

result = run_business_scenario(
    content,
    DEFAULT_CAPACITIES,
    0.10,
)

assert result["summary"]["validation_passed"]

assert np.isclose(
    result["summary"]["objective"],
    391321.0471,
    atol=0.01,
    rtol=0,
)

print("===== SEED 42 REPRODUCTION =====")

print("Source population:", len(population))

print(
    "Expected returns:",
    population.return_probability.sum(),
)

print("Reproduced returns:", len(reproduced))
print("Item identity reconciliation: PASS")
print("Risk score reconciliation: PASS")
print("Recovery condition reconciliation: PASS")
print("Same-seed reproducibility: PASS")

print(
    "MILP objective:",
    result["summary"]["objective"],
)

print(
    result["benchmarks"]
    .round(6)
    .to_string(index=False)
)

print("\nSEED 42 VERIFICATION PASSED")
