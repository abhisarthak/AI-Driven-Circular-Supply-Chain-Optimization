from pathlib import Path
from collections import defaultdict, deque
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/audit/ml_development"
OUTPUT.mkdir(parents=True, exist_ok=True)

SMOOTHING = 20.0
INITIAL_PRIOR = 0.08
RECENT_DAYS = 30


def load_raw(name):
    paths = list((ROOT / "data/raw").rglob(name))
    assert len(paths) == 1
    return pd.read_csv(paths[0])


population = pd.read_csv(
    ROOT / "data/dashboard/order_level_data.csv",
    usecols=["order_id", "is_late_delivery"]
)

orders = load_raw("olist_orders_dataset.csv")

dates = [
    "order_purchase_timestamp",
    "order_approved_at",
    "order_delivered_customer_date",
    "order_estimated_delivery_date"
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
    orders["order_approved_at"].notna()
    & (
        orders["order_approved_at"]
        >= orders["order_purchase_timestamp"]
    )
    & (
        orders["order_approved_at"]
        <= orders["order_delivered_customer_date"]
    )
)

orders = orders.loc[valid].copy()

assert len(orders) == 96395

orders["prediction_time"] = orders["order_approved_at"]

# Independently verify labels.

actual_labels = (
    orders["order_delivered_customer_date"]
    > orders["order_estimated_delivery_date"]
).astype(int)

assert (
    actual_labels == orders["is_late_delivery"]
).all()

# Build unique seller and route memberships.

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

assert master.notna().all().all()

seller_map = (
    master.groupby("order_id")["seller_id"]
    .agg(lambda x: tuple(sorted(set(x))))
    .to_dict()
)

master["route"] = (
    master["seller_state"]
    + "->"
    + master["customer_state"]
)

route_map = (
    master.groupby("order_id")["route"]
    .agg(lambda x: tuple(sorted(set(x))))
    .to_dict()
)

assert set(seller_map) == set(orders.order_id)
assert set(route_map) == set(orders.order_id)

# Prediction events and completed-outcome events.

predictions = orders.sort_values(
    ["prediction_time", "order_id"]
)

completed = list(
    orders.sort_values([
        "order_delivered_customer_date",
        "order_id"
    ])[[
        "order_id",
        "order_delivered_customer_date",
        "is_late_delivery"
    ]].itertuples(index=False, name=None)
)

seller_count = defaultdict(int)
seller_late = defaultdict(int)

route_count = defaultdict(int)
route_late = defaultdict(int)

global_count = 0
global_late = 0

recent = deque()
recent_late = 0

pointer = 0
rows = []

for row in predictions.itertuples(index=False):

    t = row.prediction_time

    # Only outcomes strictly earlier than prediction.

    while (
        pointer < len(completed)
        and completed[pointer][1] < t
    ):
        oid, delivered_at, late = completed[pointer]
        late = int(late)

        global_count += 1
        global_late += late

        recent.append((delivered_at, late))
        recent_late += late

        for seller in seller_map[oid]:
            seller_count[seller] += 1
            seller_late[seller] += late

        for route in route_map[oid]:
            route_count[route] += 1
            route_late[route] += late

        pointer += 1

    if pointer:
        assert completed[pointer - 1][1] < t

    if pointer < len(completed):
        assert completed[pointer][1] >= t

    cutoff = t - pd.Timedelta(days=RECENT_DAYS)

    while recent and recent[0][0] < cutoff:
        _, old_late = recent.popleft()
        recent_late -= old_late

    prior = (
        global_late / global_count
        if global_count else INITIAL_PRIOR
    )

    sellers = seller_map[row.order_id]
    routes = route_map[row.order_id]

    seller_n = [
        seller_count[s] for s in sellers
    ]

    seller_risk = [
        (
            seller_late[s] + SMOOTHING * prior
        ) / (
            seller_count[s] + SMOOTHING
        )
        for s in sellers
    ]

    route_n = [
        route_count[r] for r in routes
    ]

    route_risk = [
        (
            route_late[r] + SMOOTHING * prior
        ) / (
            route_count[r] + SMOOTHING
        )
        for r in routes
    ]

    recent_rate = (
        recent_late + SMOOTHING * prior
    ) / (
        len(recent) + SMOOTHING
    )

    rows.append({
        "order_id": row.order_id,
        "historical_seller_count": np.mean(seller_n),
        "historical_seller_risk_mean": np.mean(seller_risk),
        "historical_seller_risk_max": np.max(seller_risk),
        "historical_route_count": np.mean(route_n),
        "historical_route_risk_mean": np.mean(route_risk),
        "historical_route_risk_max": np.max(route_risk),
        "recent_global_late_rate": recent_rate
    })

features = pd.DataFrame(rows)

assert len(features) == 96395
assert features.order_id.is_unique
assert features.notna().all().all()

assert set(features.order_id) == set(orders.order_id)

risk_columns = [
    "historical_seller_risk_mean",
    "historical_seller_risk_max",
    "historical_route_risk_mean",
    "historical_route_risk_max",
    "recent_global_late_rate"
]

for col in risk_columns:
    assert features[col].between(0, 1).all()

for col in [
    "historical_seller_count",
    "historical_route_count"
]:
    assert (features[col] >= 0).all()

assert (
    features["historical_seller_risk_max"]
    >= features["historical_seller_risk_mean"] - 1e-10
).all()

assert (
    features["historical_route_risk_max"]
    >= features["historical_route_risk_mean"] - 1e-10
).all()

features.to_csv(
    OUTPUT / "historical_features.csv",
    index=False
)

print("Orders:", len(features))
print("Historical features:", len(features.columns) - 1)
print("Unique sellers:", len(seller_count))
print("Unique routes:", len(route_count))

print("\nOrders with no seller history:",
      (features["historical_seller_count"] == 0).sum())

print("Orders with no route history:",
      (features["historical_route_count"] == 0).sum())

print("\n===== FEATURE DISTRIBUTION =====")

print(
    features.drop(columns="order_id")
    .describe(
        percentiles=[0.5, 0.9, 0.95, 0.99]
    )
    .round(6)
    .to_string()
)

print("\nMissing values:", features.isna().sum().sum())
print("Strict temporal event checks: PASSED")
print("HISTORICAL FEATURE ENGINEERING COMPLETE")
