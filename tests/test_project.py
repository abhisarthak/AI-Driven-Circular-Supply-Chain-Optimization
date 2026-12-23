from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/dashboard"
AUDIT = ROOT / "results/audit"


def test_order_data():

    df = pd.read_csv(
        DATA / "order_level_data.csv"
    )

    assert len(df) == 96470
    assert df["order_id"].is_unique
    assert df["num_items"].sum() == 110189
    assert df["is_late_delivery"].sum() == 7826


def test_return_simulation():

    df = pd.read_csv(
        AUDIT / "simulated_returns.csv"
    )

    assert len(df) == 5567

    assert not df.duplicated(
        ["order_id", "order_item_id"]
    ).any()

    assert df["is_late_delivery"].sum() == 1700

    assert np.isclose(
        df["baseline_net_value"].sum(),
        372804.9074
    )


def test_optimization_scenarios():

    df = pd.read_csv(
        AUDIT / "milp_scenario_reproduction.csv"
    )

    assert len(df) == 5
    assert df["Status"].eq("Optimal").all()
    assert df["HistoricalMatch"].all()

    assert df["Variables"].eq(27835).all()
    assert df["Constraints"].eq(33407).all()

    paths = [
        "resell", "repair", "refurbishment",
        "recycling", "disposal"
    ]

    assert df[paths].sum(axis=1).eq(5567).all()

    assert (df["resell"] <= 1500).all()
    assert (df["repair"] <= 2000).all()
    assert (df["refurbishment"] <= 1500).all()
    assert (df["recycling"] <= 2500).all()

    assert (
        df["disposal"] <= df["DisposalCapItems"]
    ).all()

    ordered = df.sort_values(
        "DisposalCapPct"
    )

    assert (
        np.diff(ordered["Objective"]) >= -0.01
    ).all()


def test_balanced_item_assignments():

    returns = pd.read_csv(
        AUDIT / "simulated_returns.csv"
    )

    assignments = pd.read_csv(
        AUDIT / "milp_balanced_assignments.csv"
    )

    df = returns.merge(
        assignments[
            [
                "order_id",
                "order_item_id",
                "optimal_path",
                "optimized_net_value"
            ]
        ],
        on=["order_id", "order_item_id"],
        validate="one_to_one"
    )

    assert len(df) == len(returns) == 5567

    for path in [
        "resell", "repair", "refurbishment",
        "recycling", "disposal"
    ]:

        subset = df.loc[
            df["optimal_path"] == path
        ]

        assert subset[
            f"{path}_feasible"
        ].eq(1).all()

        assert np.allclose(
            subset["optimized_net_value"],
            subset[f"{path}_net_value"]
        )

    assert np.isclose(
        df["optimized_net_value"].sum(),
        391321.0471
    )


def test_lp_optimality():

    df = pd.read_csv(
        AUDIT / "milp_lp_relaxation.csv"
    )

    assert len(df) == 1

    assert abs(
        df["IntegralityGap"].iloc[0]
    ) < 0.01

    assert df[
        "FractionalLPVariables"
    ].iloc[0] == 0


def test_feasible_benchmarks():

    df = pd.read_csv(
        AUDIT / "feasible_baseline_comparison.csv"
    )

    assert len(df) == 3
    assert df["Feasible"].all()

    greedy = df.loc[
        df["Method"] == "Economic Greedy"
    ].iloc[0]

    milp = df.loc[
        df["Method"] == "MILP"
    ].iloc[0]

    assert milp["Objective"] >= greedy["Objective"]

    assert np.isclose(
        greedy["MILPImprovementPct"],
        0.4805985311786897
    )


def test_capacity_sensitivity():

    df = pd.read_csv(
        AUDIT / "capacity_sensitivity.csv"
    )

    assert len(df) == 8

    assert (df["EconomicGain"] >= -0.01).all()

    best = df.loc[
        df["EconomicGain"].idxmax()
    ]

    assert best["Pathway"] == "resell"
    assert best["ExpansionPct"] == 20

    assert np.isclose(
        best["EconomicGain"],
        3814.9272
    )


def test_temporal_ml_results():

    df = pd.read_csv(
        AUDIT / "temporal_test_metrics.csv"
    )

    assert len(df) == 1

    assert np.isclose(
        df["ROC_AUC"].iloc[0],
        0.516534126726135
    )


@pytest.mark.parametrize("page", [
    "Executive Overview",
    "Delivery Analytics",
    "ML Evaluation",
    "Recovery Optimization",
    "Policy Trade-offs",
    "Capacity Planning"
])
def test_dashboard_page(page):

    app = AppTest.from_file(
        str(DATA / "app.py"),
        default_timeout=60
    )

    app.run()

    assert len(app.exception) == 0

    app.sidebar.radio[0].set_value(page).run()

    assert len(app.exception) == 0, [
        error.message
        for error in app.exception
    ]
