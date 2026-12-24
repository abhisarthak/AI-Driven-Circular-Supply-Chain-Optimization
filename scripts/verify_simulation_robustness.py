from pathlib import Path
import sys
import time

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

from src.recovery_optimizer import (
    DEFAULT_CAPACITIES,
    InfeasibleScenario,
)


OUTPUT = ROOT / "results/audit/simulation_robustness"
OUTPUT.mkdir(parents=True, exist_ok=True)

source = pd.read_csv(
    ROOT / "data/processed/master_supply_chain_data.csv"
)

population = prepare_simulation_population(source)

assert len(population) == 110189

SEEDS = range(30)

scenario_rows = []
strategy_rows = []

start = time.perf_counter()

for seed in SEEDS:

    returns = simulate_returns(
        population, seed
    )

    n = len(returns)

    scenario = {
        "seed": seed,
        "returned_items": n,
        "return_rate_pct": (
            100 * n / len(population)
        ),
        "disposal_cap_items": int(n * 0.10),
    }

    content = returns[
        list(REQUIRED_COLUMNS)
    ].to_csv(index=False).encode("utf-8")

    try:

        result = run_business_scenario(
            content,
            DEFAULT_CAPACITIES,
            0.10,
        )

    except InfeasibleScenario as exc:

        scenario_rows.append({
            **scenario,
            "status": "Infeasible",
            "reason": str(exc),
        })

        for strategy in [
            "rule_based",
            "economic_greedy",
            "mathematical_optimization",
        ]:

            strategy_rows.append({
                "seed": seed,
                "strategy": strategy,
                "status": "Scenario infeasible",
                "validation_passed": False,
            })

        print(
            f"Seed {seed:02d} | "
            f"Returns: {n} | Infeasible",
            flush=True,
        )

        continue

    summary = result["summary"]

    assert summary["validation_passed"]

    benchmarks = result["benchmarks"].copy()

    benchmarks.insert(0, "seed", seed)

    valid = benchmarks[
        benchmarks.validation_passed
    ]

    assert (
        valid.objective
        <= summary["objective"] + 1e-7
    ).all()

    assert (
        valid.disposed_items
        <= scenario["disposal_cap_items"]
    ).all()

    assert (valid.assigned_items == n).all()

    for path, capacity in DEFAULT_CAPACITIES.items():

        assert (
            valid[f"{path}_items"] <= capacity
        ).all()

    strategy_rows.extend(
        benchmarks.to_dict("records")
    )

    greedy = benchmarks[
        benchmarks.strategy.eq("economic_greedy")
    ].iloc[0]

    rule = benchmarks[
        benchmarks.strategy.eq("rule_based")
    ].iloc[0]

    scenario_rows.append({
        **scenario,
        "status": summary["status"],
        "objective": summary["objective"],
        "net_value_per_item": (
            summary["objective"] / n
        ),
        "non_disposal_pct": (
            summary["non_disposal_pct"]
        ),
        "rule_feasible": rule.validation_passed,
        "greedy_feasible": greedy.validation_passed,
        "gain_vs_rule": rule.optimization_gain,
        "gain_vs_rule_pct": rule.optimization_gain_pct,
        "gain_vs_greedy": greedy.optimization_gain,
        "gain_vs_greedy_pct": greedy.optimization_gain_pct,
        "solver_seconds": summary["solver_seconds"],
    })

    gain = greedy.optimization_gain_pct

    gain_text = (
        f"{gain:.4f}%"
        if pd.notna(gain)
        else "N/A"
    )

    print(
        f"Seed {seed:02d} | "
        f"Returns: {n} | "
        f"MILP: {summary['objective']:,.2f} | "
        f"Greedy gain: {gain_text}",
        flush=True,
    )


scenarios = pd.DataFrame(scenario_rows)
strategies = pd.DataFrame(strategy_rows)

assert len(scenarios) == 30
assert len(strategies) == 90

scenarios.to_csv(
    OUTPUT / "seed_scenario_results.csv",
    index=False,
)

strategies.to_csv(
    OUTPUT / "seed_strategy_results.csv",
    index=False,
)

optimal = scenarios[
    scenarios.status.eq("Optimal")
]

metrics = [
    "returned_items",
    "return_rate_pct",
    "objective",
    "net_value_per_item",
    "non_disposal_pct",
    "gain_vs_rule",
    "gain_vs_rule_pct",
    "gain_vs_greedy",
    "gain_vs_greedy_pct",
    "solver_seconds",
]

statistics = []

for metric in metrics:

    # Return counts include all generated populations.
    # Financial metrics include only valid observations.

    dataset = (
        scenarios
        if metric in [
            "returned_items",
            "return_rate_pct",
        ]
        else optimal
    )

    values = pd.to_numeric(
        dataset.get(
            metric,
            pd.Series(dtype=float),
        ),
        errors="coerce",
    ).dropna()

    if values.empty:
        continue

    statistics.append({
        "metric": metric,
        "observations": len(values),
        "mean": values.mean(),
        "median": values.median(),
        "std": values.std(ddof=1),
        "min": values.min(),
        "p05": values.quantile(0.05),
        "p95": values.quantile(0.95),
        "max": values.max(),
    })

stats = pd.DataFrame(statistics)

stats.to_csv(
    OUTPUT / "robustness_statistics.csv",
    index=False,
)

print("\n===== ROBUSTNESS STATISTICS =====")

print(stats.round(6).to_string(index=False))

print("\n===== STRATEGY FEASIBILITY =====")

feasibility = (
    strategies.groupby(
        ["strategy", "status"]
    )
    .size()
    .reset_index(name="scenarios")
)

print(feasibility.to_string(index=False))

feasibility.to_csv(
    OUTPUT / "strategy_feasibility.csv",
    index=False,
)

print("\n===== EXPERIMENT SUMMARY =====")

print("Seeds evaluated:", len(scenarios))
print("Strategy evaluations:", len(strategies))
print("Optimal scenarios:", len(optimal))

print(
    "Infeasible scenarios:",
    scenarios.status.eq("Infeasible").sum(),
)

print(
    "Total execution seconds:",
    round(time.perf_counter() - start, 3),
)

print("\nSIMULATION ROBUSTNESS EXPERIMENT COMPLETE")
