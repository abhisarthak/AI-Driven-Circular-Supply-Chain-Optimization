import numpy as np
import pandas as pd

from src.business_engine import run_business_scenario

from src.recovery_input import sample_csv_bytes

from src.recovery_economics import prepare_recovery_data

from src.recovery_baselines import evaluate_baseline


CAPACITIES = {
    "resell": 3,
    "repair": 2,
    "refurbishment": 2,
    "recycling": 4,
}


def test_all_strategies_present():

    result = run_business_scenario(
        sample_csv_bytes(),
        CAPACITIES,
        0.25,
    )

    assert set(result["benchmarks"].strategy) == {
        "rule_based",
        "economic_greedy",
        "mathematical_optimization",
    }


def test_optimizer_dominates_feasible_baselines():

    result = run_business_scenario(
        sample_csv_bytes(),
        CAPACITIES,
        0.25,
    )

    valid = result["benchmarks"]

    valid = valid[valid.validation_passed]

    assert (
        valid.objective
        <= result["summary"]["objective"] + 1e-7
    ).all()


def test_baseline_capacity_compliance():

    result = run_business_scenario(
        sample_csv_bytes(),
        CAPACITIES,
        0.25,
    )

    for _, row in result["benchmarks"].iterrows():

        if row.validation_passed:

            for path, capacity in CAPACITIES.items():

                assert row[f"{path}_items"] <= capacity

            assert row.disposed_items <= 2
            assert row.assigned_items == 8


def test_negative_baseline_percentage():

    content = (
        "order_id,order_item_id,price,"
        "freight_value,recovery_condition\n"
        "A,1,100,100,low\n"
    ).encode()

    result = run_business_scenario(
        content,
        CAPACITIES,
        0,
    )

    report = result["benchmarks"]

    assert (report.objective < 0).all()

    assert report.optimization_gain_pct.isna().all()


def test_incomplete_heuristic_report():

    raw = pd.DataFrame({
        "order_id": ["A", "B"],
        "order_item_id": ["1", "1"],
        "price": [100, 100],
        "freight_value": [10, 10],
        "recovery_condition": ["low", "low"],
    })

    prepared = prepare_recovery_data(raw)

    result = evaluate_baseline(
        prepared,
        {
            "resell": 0,
            "repair": 0,
            "refurbishment": 0,
            "recycling": 1,
        },
        0,
        "rule_based",
    )

    assert not result["validation_passed"]
    assert result["unassigned_items"] == 1
    assert result["objective"] is None


def test_deterministic_benchmark():

    first = run_business_scenario(
        sample_csv_bytes(),
        CAPACITIES,
        0.25,
    )["benchmarks"]

    second = run_business_scenario(
        sample_csv_bytes(),
        CAPACITIES,
        0.25,
    )["benchmarks"]

    np.testing.assert_allclose(
        first.objective,
        second.objective,
        equal_nan=True,
    )


def test_zero_disposal():

    result = run_business_scenario(
        sample_csv_bytes(),
        CAPACITIES,
        0,
    )

    valid = result["benchmarks"]

    valid = valid[valid.validation_passed]

    assert (valid.disposed_items == 0).all()


def test_economic_greedy_item_priority():

    raw = pd.DataFrame({
        "order_id": ["A", "B"],
        "order_item_id": ["1", "1"],
        "price": [100.0, 200.0],
        "freight_value": [0.0, 0.0],
        "recovery_condition": [
            "excellent", "good"
        ],
    })

    prepared = prepare_recovery_data(raw)

    result = evaluate_baseline(
        prepared,
        {
            "resell": 1,
            "repair": 1,
            "refurbishment": 0,
            "recycling": 2,
        },
        0,
        "economic_greedy",
    )

    assert result["validation_passed"]

    # Excellent item receives resale first:
    # 100 * 0.70 = 70
    # Good item receives repair:
    # 200 * 0.53 = 106

    assert np.isclose(
        result["objective"],
        176.0,
    )

    assert result["resell_items"] == 1
    assert result["repair_items"] == 1


def test_historical_economic_greedy_reconciliation():

    from pathlib import Path

    from src.recovery_optimizer import (
        DEFAULT_CAPACITIES,
    )

    root = Path(__file__).resolve().parents[1]

    historical = pd.read_csv(
        root / "results/audit/simulated_returns.csv",
        dtype={
            "order_id": str,
            "order_item_id": str,
        },
    )

    prepared = prepare_recovery_data(historical)

    result = evaluate_baseline(
        prepared,
        DEFAULT_CAPACITIES,
        0.10,
        "economic_greedy",
    )

    assert result["validation_passed"]

    assert np.isclose(
        result["objective"],
        389449.3592,
        atol=0.01,
        rtol=0,
    )

    expected = {
        "resell": 1500,
        "repair": 2000,
        "refurbishment": 1190,
        "recycling": 321,
        "disposal": 556,
    }

    for path, count in expected.items():

        assert result[f"{path}_items"] == count
