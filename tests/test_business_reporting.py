import io
import json
import zipfile

import numpy as np
import pandas as pd
import pytest

from src.business_engine import run_business_scenario
from src.business_reporting import (
    build_business_reports,
    safe_csv,
)
from src.recovery_input import sample_csv_bytes


@pytest.fixture(scope="module")
def result():

    return run_business_scenario(
        sample_csv_bytes(),
        {
            "resell": 3,
            "repair": 2,
            "refurbishment": 2,
            "recycling": 4,
        },
        0.25,
    )


@pytest.fixture(scope="module")
def reports(result):

    return build_business_reports(result)


def read_csv(content):

    return pd.read_csv(io.BytesIO(content))


def test_report_files(reports):

    assert len(reports) == 6

    assert all(
        isinstance(content, bytes)
        and len(content) > 0
        for content in reports.values()
    )


def test_assignment_export(reports):

    data = read_csv(
        reports["recovery_assignments.csv"]
    )

    assert len(data) == 8

    assert np.isclose(
        data.optimized_net_value.sum(),
        1041.80,
    )


def test_financial_reconciliation(reports):

    data = read_csv(
        reports["financial_summary.csv"]
    ).set_index("metric")["value"]

    calculated = (
        data["gross_recovery_revenue"]
        - data["processing_cost"]
        - data["reverse_freight_cost"]
    )

    assert np.isclose(
        calculated,
        data["net_recovery_value"],
    )


def test_strategy_export(reports):

    data = read_csv(
        reports["strategy_comparison.csv"]
    )

    assert len(data) == 3

    assert data.validation_passed.all()


def test_capacity_export(reports):

    data = read_csv(
        reports["capacity_utilization.csv"]
    )

    assert len(data) == 5

    assert data.assigned_items.sum() == 8

    assert (
        data.assigned_items <= data.capacity
    ).all()


def test_configuration_export(reports):

    config = json.loads(
        reports["scenario_configuration.json"]
    )

    assert config["currency"] == "BRL"

    assert (
        config["configuration"]["disposal_fraction"]
        == 0.25
    )

    assert config["summary"]["validation_passed"]


def test_complete_archive(reports):

    with zipfile.ZipFile(
        io.BytesIO(
            reports["business_decision_report.zip"]
        )
    ) as archive:

        assert archive.testzip() is None

        assert len(archive.namelist()) == 6

        for filename, content in reports.items():

            if not filename.endswith(".zip"):

                assert archive.read(filename) == content


def test_spreadsheet_formula_protection():

    data = pd.DataFrame({
        "identifier": [
            "=1+1",
            "+SUM(A1:A2)",
            "-1+2",
            "@SUM(A1)",
            " =1+1",
            "ORD001",
        ],
        "value": [-5, 1, 2, 3, 4, 5],
    })

    exported = read_csv(safe_csv(data))

    assert exported.identifier.iloc[:5].str.startswith(
        "'"
    ).all()

    assert exported.identifier.iloc[5] == "ORD001"

    assert exported.value.iloc[0] == -5


def test_unvalidated_result_rejected():

    with pytest.raises(ValueError):

        build_business_reports({
            "summary": {
                "validation_passed": False
            }
        })
