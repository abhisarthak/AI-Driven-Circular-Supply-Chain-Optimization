"""Export validated business decision results."""

import io
import json
import zipfile

import pandas as pd


def safe_csv(data):

    frame = data.copy()

    # Protect spreadsheet users from formula injection
    # through externally supplied text fields.

    def sanitize(value):

        if isinstance(value, str):

            if value.lstrip().startswith(
                ("=", "+", "-", "@")
            ) or value.startswith(("\t", "\r", "\n")):

                return "'" + value

        return value

    for column in frame.columns:

        frame[column] = frame[column].map(sanitize)

    return frame.to_csv(
        index=False
    ).encode("utf-8-sig")


def build_business_reports(result, currency="BRL"):

    summary = result["summary"]

    if not summary["validation_passed"]:
        raise ValueError(
            "Cannot export an unvalidated recovery plan."
        )

    financials = pd.DataFrame([
        {
            "metric": metric,
            "value": value,
            "currency": currency,
        }
        for metric, value
        in result["financials"].items()
    ])

    configuration = {
        "currency": currency,
        "configuration": result["configuration"],
        "summary": summary,
        "pipeline_seconds": result.get(
            "pipeline_seconds"
        ),
        "disclaimer": (
            "Modeled decision-support results, "
            "not realized financial savings."
        ),
    }

    files = {
        "recovery_assignments.csv": safe_csv(
            result["assignments"]
        ),
        "financial_summary.csv": safe_csv(
            financials
        ),
        "strategy_comparison.csv": safe_csv(
            result["benchmarks"]
        ),
        "capacity_utilization.csv": safe_csv(
            result["utilization"]
        ),
        "scenario_configuration.json": json.dumps(
            configuration,
            indent=2,
            allow_nan=False,
        ).encode("utf-8"),
    }

    buffer = io.BytesIO()

    with zipfile.ZipFile(
        buffer,
        mode="w",
        compression=zipfile.ZIP_DEFLATED,
    ) as archive:

        for filename, content in files.items():

            archive.writestr(filename, content)

        archive.writestr(
            "README.txt",
            (
                "CIRCULAR SUPPLY CHAIN DECISION REPORT\n\n"
                f"Currency: {currency}\n"
                f"Products assigned: {summary['items']}\n"
                f"Solver status: {summary['status']}\n\n"
                "All recommendations are conditional on "
                "the supplied data and economic assumptions.\n"
                "Financial results are modeled, "
                "not realized savings.\n\n"
                "CSV text beginning with spreadsheet "
                "formula characters is escaped for safety.\n"
            ),
        )

    files["business_decision_report.zip"] = (
        buffer.getvalue()
    )

    return files
