"""Manager-operated live recovery decision workspace."""

from pathlib import Path
import hashlib
import json
import time

import pandas as pd
import plotly.express as px
import streamlit as st

from src.business_engine import run_business_scenario

from src.business_reporting import build_business_reports


from src.recovery_input import (
    load_returns_csv,
    sample_csv_bytes,
    MAX_ROWS,
    MAX_FILE_BYTES,
)

from src.recovery_economics import (
    DEFAULT_ECONOMICS,
    PathEconomics,
    REQUIRED_COLUMNS,
)

from src.recovery_optimizer import (
    PATHS,
    DEFAULT_CAPACITIES,
    OptimizationError,
    InfeasibleScenario,
)


ROOT = Path(__file__).resolve().parents[1]

HISTORICAL = (
    ROOT / "results/audit/simulated_returns.csv"
)

LABELS = {
    "resell": "Resale",
    "repair": "Repair",
    "refurbishment": "Refurbishment",
    "recycling": "Recycling",
    "disposal": "Disposal",
}

STRATEGY_LABELS = {
    "rule_based": "Rule-based",
    "economic_greedy": "Economic greedy",
    "mathematical_optimization": "Optimization",
}


def money(value, currency):

    return f"{currency} {value:,.2f}"


def configuration_signature(
    content,
    capacities,
    disposal_fraction,
    economics,
    source,
    currency,
):

    config = {
        "capacities": capacities,
        "disposal_fraction": disposal_fraction,
        "economics": {
            path: vars(value)
            for path, value in economics.items()
        },
        "source": source,
        "currency": currency,
    }

    digest = hashlib.sha256(content)

    digest.update(
        json.dumps(
            config,
            sort_keys=True,
        ).encode("utf-8")
    )

    return digest.hexdigest()


def render_business_workspace():

    st.subheader(
        "Turn returned products into actionable "
        "recovery decisions"
    )

    st.write(
        "Upload returned-product data, configure "
        "operating constraints and calculate the "
        "best feasible recovery allocation."
    )

    st.caption(
        "Decision-support prototype. Financial results "
        "depend on supplied data and economic assumptions."
    )

    # 1. Data source

    st.header("1. Business data")

    source = st.radio(
        "Select data source",
        [
            "Quick demonstration",
            "Historical simulation",
            "Upload business CSV",
        ],
        horizontal=True,
        key="business_source",
    )

    st.download_button(
        "Download sample CSV template",
        data=sample_csv_bytes(),
        file_name="returns_template.csv",
        mime="text/csv",
        key="business_template",
    )

    if source == "Quick demonstration":

        content = sample_csv_bytes()

        st.info(
            "Eight illustrative returned products. "
            "Suitable for a quick functional demonstration."
        )

    elif source == "Historical simulation":

        if not HISTORICAL.exists():

            st.error(
                "Historical demonstration data is unavailable."
            )

            return

        content = HISTORICAL.read_bytes()

        st.warning(
            "Historical order attributes are real Olist data. "
            "Return selection and recovery conditions "
            "are simulated."
        )

    else:

        uploaded = st.file_uploader(
            "Upload returned-product CSV",
            type=["csv"],
            key="business_upload",
        )

        st.caption(
            f"Maximum {MAX_ROWS:,} rows and "
            f"{MAX_FILE_BYTES // (1024 * 1024)} MB."
        )

        if uploaded is None:

            st.info(
                "Upload a CSV to continue."
            )

            return

        content = uploaded.getvalue()

    with st.expander("Required CSV format"):

        st.code(
            ",".join(REQUIRED_COLUMNS),
            language="text",
        )

        st.write(
            "Accepted recovery conditions: excellent, "
            "good, repairable, low."
        )

        st.caption(
            "All monetary inputs must use the same currency. "
            "Recovery condition should be supplied by "
            "the business or its inspection process."
        )

    try:

        raw = load_returns_csv(content)

    except ValueError as exc:

        st.error(f"Input validation failed: {exc}")

        return

    st.success(
        f"Input validated: {len(raw):,} returned products."
    )

    c1, c2, c3 = st.columns(3)

    c1.metric("Returned products", f"{len(raw):,}")

    c2.metric(
        "Unique orders",
        f"{raw.order_id.nunique():,}",
    )

    c3.metric(
        "Recovery conditions",
        raw.recovery_condition.nunique(),
    )

    with st.expander("Preview validated input"):

        st.dataframe(
            raw.head(20),
            hide_index=True,
            width="stretch",
        )

    # 2. Business configuration

    st.header("2. Operating constraints")

    if source == "Quick demonstration":

        defaults = {
            "resell": 3,
            "repair": 2,
            "refurbishment": 2,
            "recycling": 4,
        }

    else:

        defaults = DEFAULT_CAPACITIES

    st.caption(
        "Capacity means the maximum number of items "
        "that can be processed during this batch."
    )

    columns = st.columns(4)

    capacities = {}

    for column, (path, default) in zip(
        columns,
        defaults.items(),
    ):

        capacities[path] = int(
            column.number_input(
                f"{LABELS[path]} capacity",
                min_value=0,
                max_value=MAX_ROWS,
                value=int(default),
                step=1,
                key=f"business_capacity_{source}_{path}",
            )
        )

    disposal_pct = st.slider(
        "Maximum disposal (%)",
        min_value=0,
        max_value=100,
        value=25 if source == "Quick demonstration" else 10,
        step=1,
        key=f"business_disposal_{source}",
    )

    disposal_fraction = disposal_pct / 100

    disposal_limit = int(
        len(raw) * disposal_fraction
    )

    st.caption(
        f"At most {disposal_limit:,} products "
        "may be assigned to disposal."
    )

    total_capacity = (
        sum(capacities.values())
        + disposal_limit
    )

    if total_capacity < len(raw):

        st.warning(
            "Total processing capacity is insufficient. "
            "Increase capacity or revise the disposal policy."
        )

    if source == "Historical simulation":

        currency = "BRL"

    else:

        currency = st.selectbox(
            "Currency of input values",
            ["BRL", "INR", "USD", "EUR", "MU"],
            key="business_currency",
        )

    st.caption(
        "Currency selection changes display labels only. "
        "No currency conversion is performed. "
        "MU means generic monetary units."
    )

    # 3. Economics

    st.header("3. Recovery economics")

    st.write(
        "Review the assumed recovery revenue, processing "
        "cost and reverse freight cost for each pathway."
    )

    economics = {}

    with st.expander(
        "Configure economic assumptions",
        expanded=False,
    ):

        st.caption(
            "Revenue and processing percentages apply "
            "to product price. Freight multiplier applies "
            "to the original freight value. Fixed cost "
            "applies to each assigned item."
        )

        for path in PATHS:

            default = DEFAULT_ECONOMICS[path]

            st.markdown(f"**{LABELS[path]}**")

            c1, c2, c3, c4 = st.columns(4)

            revenue = c1.number_input(
                "Recovery revenue (%)",
                min_value=0.0,
                max_value=100.0,
                value=100.0 * default.revenue_fraction,
                step=1.0,
                key=f"business_revenue_{path}",
            )

            processing = c2.number_input(
                "Processing cost (%)",
                min_value=0.0,
                value=100.0 * default.processing_fraction,
                step=1.0,
                key=f"business_processing_{path}",
            )

            freight = c3.number_input(
                "Freight multiplier",
                min_value=0.0,
                value=float(default.freight_multiplier),
                step=0.05,
                key=f"business_freight_{path}",
            )

            fixed = c4.number_input(
                "Fixed cost per item",
                min_value=0.0,
                value=float(default.fixed_cost),
                step=1.0,
                key=f"business_fixed_{path}",
            )

            economics[path] = PathEconomics(
                revenue_fraction=revenue / 100,
                processing_fraction=processing / 100,
                freight_multiplier=freight,
                fixed_cost=fixed,
            )

    st.caption(
        "Default economic parameters are illustrative, "
        "not independently verified commercial costs."
    )

    # 4. Execute live scenario

    st.header("4. Calculate recovery decisions")

    signature = configuration_signature(
        content,
        capacities,
        disposal_fraction,
        economics,
        source,
        currency,
    )

    if st.button(
        "Run live optimization",
        type="primary",
        key="business_run",
        disabled=total_capacity < len(raw),
    ):

        st.session_state.pop(
            "business_result", None
        )

        st.session_state.pop(
            "business_signature", None
        )

        try:

            start = time.perf_counter()

            with st.spinner(
                "Calculating feasible recovery decisions..."
            ):

                result = run_business_scenario(
                    content,
                    capacities,
                    disposal_fraction,
                    economics,
                )

            result["pipeline_seconds"] = (
                time.perf_counter() - start
            )

            st.session_state.business_result = result

            st.session_state.business_signature = (
                signature
            )

        except InfeasibleScenario as exc:

            st.error(
                f"No feasible recovery plan: {exc}"
            )

            return

        except (ValueError, OptimizationError) as exc:

            st.error(
                f"Scenario could not be completed: {exc}"
            )

            return

    result = st.session_state.get(
        "business_result"
    )

    if result is None:

        st.info(
            "Run optimization to generate a recovery plan."
        )

        return

    if (
        st.session_state.get("business_signature")
        != signature
    ):

        st.warning(
            "Inputs have changed. Run optimization again "
            "to generate updated results."
        )

        return

    render_business_results(result, currency)


def render_business_results(result, currency):

    summary = result["summary"]
    financials = result["financials"]

    benchmarks = result["benchmarks"].copy()

    greedy = benchmarks.loc[
        benchmarks.strategy.eq("economic_greedy")
    ].iloc[0]

    st.success(
        "Optimal recovery plan calculated and validated."
    )

    st.header("5. Management results")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Net recovery value",
        money(summary["objective"], currency),
    )

    c2.metric(
        "Gain over economic greedy",
        money(
            greedy.optimization_gain,
            currency,
        )
        if pd.notna(greedy.optimization_gain)
        else "N/A",
    )

    c3.metric(
        "Non-disposal rate",
        f"{summary['non_disposal_pct']:.2f}%",
    )

    c4.metric(
        "Products assigned",
        f"{summary['items']:,}",
    )

    st.caption(
        f"Solver runtime: "
        f"{summary['solver_seconds']:.3f} seconds | "
        f"Full decision pipeline: "
        f"{result['pipeline_seconds']:.3f} seconds"
    )

    st.subheader("Financial breakdown")

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Gross recovery revenue",
        money(
            financials["gross_recovery_revenue"],
            currency,
        ),
    )

    c2.metric(
        "Processing cost",
        money(
            financials["processing_cost"],
            currency,
        ),
    )

    c3.metric(
        "Reverse freight cost",
        money(
            financials["reverse_freight_cost"],
            currency,
        ),
    )

    st.caption(
        "Net recovery value = gross recovery revenue "
        "− processing cost − reverse freight cost."
    )

    st.subheader("Decision strategy comparison")

    benchmarks["Strategy"] = (
        benchmarks.strategy.map(STRATEGY_LABELS)
    )

    valid = benchmarks.loc[
        benchmarks.validation_passed
    ]

    fig = px.bar(
        valid,
        x="Strategy",
        y="objective",
        color="Strategy",
        labels={
            "objective": f"Net recovery value ({currency})"
        },
    )

    fig.update_layout(showlegend=False)

    st.plotly_chart(
        fig,
        width="stretch",
    )

    st.dataframe(
        benchmarks[[
            "Strategy",
            "status",
            "objective",
            "non_disposal_pct",
            "optimization_gain",
            "optimization_gain_pct",
        ]],
        hide_index=True,
        width="stretch",
    )

    if not benchmarks.validation_passed.all():

        st.warning(
            "An incomplete heuristic is not a feasible "
            "benchmark. Its financial comparison is omitted."
        )

    st.caption(
        "Strategy comparisons use identical supplied "
        "economics and capacity limits. Actual disposal "
        "rates may differ."
    )

    st.subheader("Capacity utilization")

    utilization = result["utilization"].copy()

    utilization["Pathway"] = (
        utilization.pathway.map(LABELS)
    )

    fig = px.bar(
        utilization,
        x="Pathway",
        y=["assigned_items", "remaining_capacity"],
        barmode="stack",
        labels={"value": "Items", "variable": "Capacity"},
    )

    st.plotly_chart(
        fig,
        width="stretch",
    )

    st.dataframe(
        utilization[[
            "Pathway",
            "assigned_items",
            "capacity",
            "remaining_capacity",
            "utilization_pct",
            "net_value",
        ]],
        hide_index=True,
        width="stretch",
    )

    saturated = utilization.loc[
        utilization.capacity.gt(0)
        & utilization.remaining_capacity.eq(0)
        & utilization.pathway.ne("disposal"),
        "Pathway",
    ].tolist()

    if saturated:

        st.info(
            "Fully utilized processing pathways: "
            + ", ".join(saturated)
            + ". Additional capacity may be worth evaluating; "
            "full utilization alone does not establish "
            "positive investment returns."
        )

    st.subheader("Item-level recovery decisions")

    assignments = result["assignments"]

    pathway = st.selectbox(
        "Filter recovery pathway",
        ["All"] + list(PATHS),
        key="business_path_filter",
    )

    if pathway == "All":

        visible = assignments

    else:

        visible = assignments.loc[
            assignments.optimal_path.eq(pathway)
        ]

    st.caption(
        f"Showing {len(visible):,} matching products."
    )

    st.dataframe(
        visible,
        hide_index=True,
        width="stretch",
    )

    st.caption(
        "These are recommended allocations under the "
        "configured assumptions, not executed transactions "
        "or realized financial savings."
    )


    st.header("6. Download business decisions")

    st.write(
        "Export the complete recovery plan for "
        "management review and operational execution."
    )

    reports = build_business_reports(
        result,
        currency,
    )

    st.download_button(
        "Download complete business report",
        data=reports["business_decision_report.zip"],
        file_name="business_decision_report.zip",
        mime="application/zip",
        type="primary",
        key="business_report_zip",
    )

    with st.expander("Download individual reports"):

        for filename, content in reports.items():

            if filename.endswith(".zip"):
                continue

            st.download_button(
                filename,
                data=content,
                file_name=filename,
                mime=(
                    "application/json"
                    if filename.endswith(".json")
                    else "text/csv"
                ),
                key=f"business_export_{filename}",
            )

    st.caption(
        "Reports contain the full validated recovery plan, "
        "regardless of the current pathway filter."
    )
