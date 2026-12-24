from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


import pandas as pd
import plotly.express as px
import streamlit as st

from src.business_dashboard import (
    render_business_workspace,
)

DATA = Path(__file__).resolve().parent

st.set_page_config(
    page_title="Circular Supply Chain Intelligence",
    page_icon="♻️",
    layout="wide"
)


@st.cache_data
def load(name):
    return pd.read_csv(DATA / f"{name}.csv")


def money(value):
    return f"R${value:,.2f}"


orders = load("order_level_data")
scenarios = load("scenario_comparison")
benchmarks = load("feasible_baseline_comparison")
capacity = load("capacity_sensitivity")
shadow = load("capacity_shadow_prices")
historical_ml = load("ml_baseline_metrics")
temporal_ml = load("temporal_test_metrics")
validation_ml = load("temporal_validation_metrics")

balanced = scenarios.loc[
    scenarios["max_disposal_pct"] == 10
].iloc[0]

greedy = benchmarks.loc[
    benchmarks["Method"] == "Economic Greedy"
].iloc[0]

best_capacity = capacity.loc[
    capacity["EconomicGain"].idxmax()
]

st.sidebar.title("Supply Chain Intelligence")

page = st.sidebar.radio(
    "Navigation",
    [
        "Live Recovery Workspace",
        "Executive Overview",
        "Delivery Analytics",
        "ML Evaluation",
        "Recovery Optimization",
        "Policy Trade-offs",
        "Capacity Planning"
    ]
)

st.sidebar.divider()

st.sidebar.caption(
    "Research prototype | Olist e-commerce data"
)

st.sidebar.caption(
    "Returns, recovery conditions, capacities "
    "and recovery economics are scenario assumptions."
)

st.title(page)

# =====================================================
# 1. EXECUTIVE OVERVIEW
# =====================================================

if page == "Live Recovery Workspace":

    render_business_workspace()

elif page == "Executive Overview":

    st.subheader(
        "AI-Driven Circular Supply Chain Optimization"
    )

    st.write(
        "A decision-support framework combining "
        "e-commerce analytics, machine learning, "
        "reverse logistics optimization and "
        "capacity planning."
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Historical orders",
        f"{len(orders):,}"
    )

    c2.metric(
        "Historical order items",
        f"{orders['num_items'].sum():,}"
    )

    c3.metric(
        "Late delivery rate",
        f"{orders['is_late_delivery'].mean():.2%}"
    )

    c4.metric(
        "Simulated returns",
        "5,567"
    )

    st.divider()

    st.subheader("Balanced recovery policy")

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Modeled recovery value",
        money(balanced["objective_value"])
    )

    c2.metric(
        "Non-disposal rate",
        f"{balanced['circular_recovery_rate']:.2f}%"
    )

    c3.metric(
        "Gain over feasible greedy",
        f"{greedy['MILPImprovementPct']:.2f}%"
    )

    st.subheader("Verified decision insights")

    st.write(
        "- Five optimal disposal-policy scenarios.\n"
        "- 27,835 binary decision variables and "
        "33,407 explicit constraints.\n"
        "- Zero-disposal policy diverts 921 additional "
        "items at a modeled economic cost of 1.86%.\n"
        "- Reselling capacity has the highest tested "
        "expansion benefit."
    )

    st.warning(
        "The chronological ML evaluation shows weak "
        "generalization. The predictive component "
        "is not recommended for operational deployment."
    )

    st.info(
        "Optimization results are conditional on "
        "simulated returns and assumed recovery values. "
        "They do not represent realized company savings."
    )

# =====================================================
# 2. DELIVERY ANALYTICS
# =====================================================

elif page == "Delivery Analytics":

    st.subheader("Historical delivery performance")

    customer = load("customer_delay")
    seller = load("seller_delay")
    monthly = load("month_delay")

    minimum = st.slider(
        "Minimum orders per state",
        min_value=1,
        max_value=500,
        value=100
    )

    for frame, state, title in [
        (
            customer,
            "customer_state",
            "Customer geography"
        ),
        (
            seller,
            "seller_state",
            "Seller geography"
        )
    ]:

        filtered = frame.loc[
            frame["Total_Orders"] >= minimum
        ].sort_values(
            "Late_Delivery_Rate (%)",
            ascending=False
        )

        fig = px.bar(
            filtered,
            x=state,
            y="Late_Delivery_Rate (%)",
            hover_data=[
                "Total_Orders",
                "Late_Deliveries"
            ],
            title=title
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    fig = px.line(
        monthly.sort_values("purchase_month"),
        x="purchase_month",
        y="Late_Delivery_Rate (%)",
        markers=True,
        title="Delivery delay by calendar month"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.caption(
        "Calendar-month results aggregate across years. "
        "Seller geography uses the first seller state "
        "recorded in the order-level aggregation. "
        "These patterns are descriptive, not causal."
    )

# =====================================================
# 3. MACHINE LEARNING EVALUATION
# =====================================================

elif page == "ML Evaluation":

    st.subheader(
        "Historical random-split benchmark"
    )

    st.dataframe(
        historical_ml.round(4),
        use_container_width=True,
        hide_index=True
    )

    importance = load("feature_importance")

    st.plotly_chart(
        px.bar(
            importance.sort_values("Importance (%)"),
            x="Importance (%)",
            y="Feature_Group",
            orientation="h",
            title="Historical XGBoost feature importance"
        ),
        use_container_width=True
    )

    st.caption(
        "Feature importance is model-specific "
        "and does not establish causality."
    )

    intervention = load("intervention_results")

    st.subheader(
        "Historical threshold-policy simulation"
    )

    st.dataframe(
        intervention.round(4),
        hide_index=True,
        use_container_width=True
    )

    st.caption(
        "Thresholds were explored on the historical "
        "random-split test set. These results are "
        "exploratory and do not establish realized "
        "workload savings or prevented late deliveries."
    )

    st.divider()

    st.subheader("Chronological validation")

    st.dataframe(
        load("temporal_split_summary"),
        hide_index=True,
        use_container_width=True
    )

    st.dataframe(
        validation_ml.round(4),
        hide_index=True,
        use_container_width=True
    )

    test = temporal_ml.iloc[0]

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Selected model",
        test["Model"]
    )

    c2.metric(
        "Chronological ROC AUC",
        f"{test['ROC_AUC']:.4f}"
    )

    c3.metric(
        "Average precision",
        f"{test['AP']:.4f}"
    )

    c4.metric(
        "Risk concentration lift",
        f"{test['RiskLift']:.3f}x"
    )

    st.dataframe(
        temporal_ml.round(4),
        hide_index=True,
        use_container_width=True
    )

    st.error(
        "Chronological ROC AUC is close to 0.5 "
        "and risk concentration lift is below 1. "
        "The model does not demonstrate sufficient "
        "out-of-time predictive usefulness."
    )

    st.caption(
        "Model selection and the monitoring threshold "
        "were determined on chronological validation "
        "data. The final period was evaluated with "
        "the frozen threshold. The same historical "
        "dataset was previously used in random-split "
        "experiments."
    )

# =====================================================
# 4. RECOVERY OPTIMIZATION
# =====================================================

elif page == "Recovery Optimization":

    st.subheader(
        "Simulated return population"
    )

    risk = load("return_risk_summary")

    st.dataframe(
        risk.round(4),
        hide_index=True,
        use_container_width=True
    )

    st.caption(
        "Return probabilities are assumed, "
        "not estimated from observed returns."
    )

    st.subheader(
        "Feasible optimization benchmarks"
    )

    st.plotly_chart(
        px.bar(
            benchmarks,
            x="Method",
            y="Objective",
            color="Method",
            title="Modeled net recovery value"
        ),
        use_container_width=True
    )

    st.dataframe(
        benchmarks.round(4),
        hide_index=True,
        use_container_width=True
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "MILP objective",
        money(balanced["objective_value"])
    )

    c2.metric(
        "Additional recovery value",
        money(greedy["AbsoluteGapToMILP"])
    )

    c3.metric(
        "Improvement over greedy",
        f"{greedy['MILPImprovementPct']:.4f}%"
    )

    st.subheader("Optimality verification")

    st.dataframe(
        load("milp_lp_relaxation"),
        hide_index=True,
        use_container_width=True
    )

    st.success(
        "All five MILP scenarios achieved optimal "
        "solver status and passed independent "
        "assignment and capacity checks."
    )

    st.caption(
        "The historical infeasible heuristic was "
        "excluded from the corrected benchmark."
    )

# =====================================================
# 5. POLICY TRADE-OFFS
# =====================================================

elif page == "Policy Trade-offs":

    st.subheader(
        "Economic value versus non-disposal rate"
    )

    st.plotly_chart(
        px.line(
            scenarios.sort_values(
                "circular_recovery_rate"
            ),
            x="circular_recovery_rate",
            y="objective_value",
            markers=True,
            hover_name="scenario",
            labels={
                "circular_recovery_rate":
                    "Non-disposal rate (%)",
                "objective_value":
                    "Modeled recovery value (R$)"
            }
        ),
        use_container_width=True
    )

    cap = st.select_slider(
        "Maximum permitted disposal (%)",
        options=[0, 2, 5, 10, 20],
        value=10
    )

    selected = scenarios.loc[
        scenarios["max_disposal_pct"] == cap
    ].iloc[0]

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Recovery value",
        money(selected["objective_value"])
    )

    c2.metric(
        "Non-disposal rate",
        f"{selected['circular_recovery_rate']:.2f}%"
    )

    c3.metric(
        "Items disposed",
        int(selected["disposal_items"])
    )

    c4.metric(
        "Economic sacrifice",
        f"{selected['economic_cost_pct']:.2f}%"
    )

    paths = [
        "resell",
        "repair",
        "refurbishment",
        "recycling",
        "disposal_items"
    ]

    allocation = pd.DataFrame({
        "Pathway": paths,
        "Items": [
            int(selected[p]) for p in paths
        ]
    })

    st.plotly_chart(
        px.bar(
            allocation,
            x="Pathway",
            y="Items",
            color="Pathway",
            title="Optimal recovery allocation"
        ),
        use_container_width=True
    )

    st.dataframe(
        scenarios.round(4),
        hide_index=True,
        use_container_width=True
    )

    st.caption(
        "The selector retrieves precomputed optimal "
        "scenarios rather than solving a new MILP. "
        "Non-disposal rate is a circularity proxy, "
        "not a measured environmental impact."
    )

# =====================================================
# 6. CAPACITY PLANNING
# =====================================================

elif page == "Capacity Planning":

    st.subheader(
        "Recovery capacity expansion experiments"
    )

    plot_data = capacity.copy()

    plot_data["Expansion"] = (
        plot_data["ExpansionPct"]
        .astype(int)
        .astype(str) + "%"
    )

    st.plotly_chart(
        px.bar(
            plot_data,
            x="Pathway",
            y="EconomicGain",
            color="Expansion",
            barmode="group",
            title="Additional modeled recovery value"
        ),
        use_container_width=True
    )

    st.dataframe(
        capacity.round(4),
        hide_index=True,
        use_container_width=True
    )

    st.subheader("Resource shadow prices")

    st.dataframe(
        shadow.round(4),
        hide_index=True,
        use_container_width=True
    )

    st.subheader(
        "Illustrative expansion break-even analysis"
    )

    pathway = st.selectbox(
        "Recovery pathway",
        capacity["Pathway"].unique()
    )

    expansion = st.radio(
        "Capacity expansion (%)",
        [10, 20],
        horizontal=True
    )

    option = capacity.loc[
        (capacity["Pathway"] == pathway)
        & (capacity["ExpansionPct"] == expansion)
    ].iloc[0]

    cost = st.number_input(
        "Assumed cost per additional slot (R$)",
        min_value=0.0,
        value=10.0,
        step=0.5
    )

    expense = (
        cost * option["AdditionalCapacity"]
    )

    net = option["EconomicGain"] - expense

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Additional recovery value",
        money(option["EconomicGain"])
    )

    c2.metric(
        "Break-even cost per slot",
        money(
            option["GainPerAdditionalCapacity"]
        )
    )

    c3.metric(
        "Modeled net incremental benefit",
        money(net)
    )

    st.info(
        "Reselling capacity produces the highest "
        "economic gain among the tested expansion "
        "options under the 10% disposal policy."
    )

    st.caption(
        "Shadow prices describe local marginal values. "
        "The break-even calculator assumes a "
        "single-batch expansion cost. Actual investment "
        "ROI requires capital costs, operating costs "
        "and a defined planning horizon."
    )

st.divider()

st.caption(
    "Circular Supply Chain Intelligence | "
    "Reproducible research prototype"
)
