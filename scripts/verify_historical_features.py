from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

OUTPUT = ROOT / "results/audit/ml_development"

SMOOTHING = 20.0
INITIAL_PRIOR = 0.08

features = pd.read_csv(
    OUTPUT / "historical_features.csv"
).set_index("order_id")

population = pd.read_csv(
    ROOT / "data/dashboard/order_level_data.csv",
    usecols=["order_id", "is_late_delivery"]
)

path = next(
    (ROOT / "data/raw").rglob(
        "olist_orders_dataset.csv"
    )
)

orders = pd.read_csv(path)

dates = [
    "order_purchase_timestamp",
    "order_approved_at",
    "order_delivered_customer_date"
]

for col in dates:
    orders[col] = pd.to_datetime(
        orders[col], errors="coerce"
    )

orders = population.merge(
    orders[["order_id"] + dates],
    on="order_id",
    validate="one_to_one"
)

valid = (
    orders.order_approved_at.notna()
    & (
        orders.order_approved_at
        >= orders.order_purchase_timestamp
    )
    & (
        orders.order_approved_at
        <= orders.order_delivered_customer_date
    )
)

orders = orders.loc[valid].copy()

assert len(orders) == 96395
assert set(orders.order_id) == set(features.index)

master = pd.read_csv(
    ROOT / "data/processed/master_supply_chain_data.csv",
    usecols=[
        "order_id",
        "seller_id",
        "seller_state",
        "customer_state"
    ]
)

master = master.loc[
    master.order_id.isin(orders.order_id)
].drop_duplicates()

master["route"] = (
    master.seller_state
    + "->"
    + master.customer_state
)

seller_membership = master[
    ["order_id", "seller_id"]
].drop_duplicates()

route_membership = master[
    ["order_id", "route"]
].drop_duplicates()

seller_map = (
    seller_membership.groupby("order_id")
    ["seller_id"].agg(list).to_dict()
)

route_map = (
    route_membership.groupby("order_id")
    ["route"].agg(list).to_dict()
)

sample = orders.sample(
    n=100, random_state=42
)

checks = []

for row in sample.itertuples(index=False):

    t = row.order_approved_at

    # Independent brute-force historical reconstruction.

    history = orders.loc[
        orders.order_delivered_customer_date < t,
        ["order_id", "is_late_delivery",
         "order_delivered_customer_date"]
    ]

    assert row.order_id not in set(history.order_id)

    prior = (
        history.is_late_delivery.mean()
        if len(history) else INITIAL_PRIOR
    )

    sellers = seller_membership.merge(
        history[["order_id", "is_late_delivery"]],
        on="order_id",
        validate="many_to_one"
    )

    routes = route_membership.merge(
        history[["order_id", "is_late_delivery"]],
        on="order_id",
        validate="many_to_one"
    )

    seller_n = []
    seller_risk = []

    for seller in seller_map[row.order_id]:

        subset = sellers.loc[
            sellers.seller_id == seller
        ]

        n = len(subset)
        late = subset.is_late_delivery.sum()

        seller_n.append(n)

        seller_risk.append(
            (late + SMOOTHING * prior)
            / (n + SMOOTHING)
        )

    route_n = []
    route_risk = []

    for route in route_map[row.order_id]:

        subset = routes.loc[
            routes.route == route
        ]

        n = len(subset)
        late = subset.is_late_delivery.sum()

        route_n.append(n)

        route_risk.append(
            (late + SMOOTHING * prior)
            / (n + SMOOTHING)
        )

    recent = history.loc[
        history.order_delivered_customer_date
        >= t - pd.Timedelta(days=30)
    ]

    recent_rate = (
        recent.is_late_delivery.sum()
        + SMOOTHING * prior
    ) / (
        len(recent) + SMOOTHING
    )

    expected = {
        "historical_seller_count": np.mean(seller_n),
        "historical_seller_risk_mean": np.mean(seller_risk),
        "historical_seller_risk_max": np.max(seller_risk),
        "historical_route_count": np.mean(route_n),
        "historical_route_risk_mean": np.mean(route_risk),
        "historical_route_risk_max": np.max(route_risk),
        "recent_global_late_rate": recent_rate
    }

    for name, value in expected.items():

        actual = features.loc[row.order_id, name]

        error = abs(actual - value)

        checks.append({
            "order_id": row.order_id,
            "feature": name,
            "expected": value,
            "actual": actual,
            "absolute_error": error,
            "passed": np.isclose(
                actual, value,
                atol=1e-10, rtol=0
            )
        })

report = pd.DataFrame(checks)

assert len(report) == 700

report.to_csv(
    OUTPUT / "historical_feature_verification.csv",
    index=False
)

print("Independently sampled orders:", len(sample))
print("Feature calculations verified:", len(report))
print("Maximum absolute error:",
      report.absolute_error.max())
print("Passed:", report.passed.sum())
print("Failed:", (~report.passed).sum())

assert report.passed.all()

print("INDEPENDENT HISTORICAL VERIFICATION PASSED")
