from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/audit/ml_development"
OUTPUT.mkdir(parents=True, exist_ok=True)


def load_raw(name):
    paths = list((ROOT / "data/raw").rglob(name))
    assert len(paths) == 1, (name, paths)
    return pd.read_csv(paths[0])


# 1. Load source data

geo = load_raw("olist_geolocation_dataset.csv")
customers = load_raw("olist_customers_dataset.csv")
sellers = load_raw("olist_sellers_dataset.csv")
orders = load_raw("olist_orders_dataset.csv")
items = load_raw("olist_order_items_dataset.csv")

population = pd.read_csv(
    ROOT / "data/dashboard/order_level_data.csv",
    usecols=["order_id"]
)

assert population.order_id.is_unique
assert len(population) == 96470

print("Raw geographic records:", len(geo))

# 2. Clean geographic coordinates
# Broad geographic bounds for Brazil.

geo = geo.drop_duplicates()

valid = (
    geo["geolocation_lat"].between(-34, 6)
    & geo["geolocation_lng"].between(-74, -28)
)

print("Invalid geographic records:", (~valid).sum())

geo = geo.loc[valid].copy()

# Robust postal-code and state representative coordinates.

centroids = (
    geo.groupby([
        "geolocation_zip_code_prefix",
        "geolocation_state"
    ])
    .agg(
        latitude=("geolocation_lat", "median"),
        longitude=("geolocation_lng", "median"),
        coordinate_records=("geolocation_lat", "size")
    )
    .reset_index()
)

print("Postal-code/state groups:", len(centroids))

# 3. Attach customer coordinates

customer_geo = customers.merge(
    centroids,
    left_on=[
        "customer_zip_code_prefix",
        "customer_state"
    ],
    right_on=[
        "geolocation_zip_code_prefix",
        "geolocation_state"
    ],
    how="left",
    validate="many_to_one"
)

customer_geo = customer_geo.rename(columns={
    "latitude": "customer_lat",
    "longitude": "customer_lon"
})

# 4. Attach seller coordinates

seller_geo = sellers.merge(
    centroids,
    left_on=[
        "seller_zip_code_prefix",
        "seller_state"
    ],
    right_on=[
        "geolocation_zip_code_prefix",
        "geolocation_state"
    ],
    how="left",
    validate="many_to_one"
)

seller_geo = seller_geo.rename(columns={
    "latitude": "seller_lat",
    "longitude": "seller_lon"
})

# 5. Construct item-level geographic dataset

data = items.merge(
    population,
    on="order_id",
    validate="many_to_one"
)

data = data.merge(
    orders[["order_id", "customer_id"]],
    on="order_id",
    validate="many_to_one"
)

data = data.merge(
    customer_geo[[
        "customer_id",
        "customer_state",
        "customer_lat",
        "customer_lon"
    ]],
    on="customer_id",
    how="left",
    validate="many_to_one"
)

data = data.merge(
    seller_geo[[
        "seller_id",
        "seller_state",
        "seller_lat",
        "seller_lon"
    ]],
    on="seller_id",
    how="left",
    validate="many_to_one"
)

assert len(data) == 110189

assert not data.duplicated(
    ["order_id", "order_item_id"]
).any()

assert data.customer_state.notna().all()
assert data.seller_state.notna().all()

# 6. Haversine distance

lat1 = np.radians(data["customer_lat"])
lon1 = np.radians(data["customer_lon"])
lat2 = np.radians(data["seller_lat"])
lon2 = np.radians(data["seller_lon"])

dlat = lat2 - lat1
dlon = lon2 - lon1

a = (
    np.sin(dlat / 2) ** 2
    + np.cos(lat1)
    * np.cos(lat2)
    * np.sin(dlon / 2) ** 2
)

a = np.clip(a, 0, 1)

data["distance_km"] = (
    2 * 6371.0088 * np.arcsin(np.sqrt(a))
)

data["distance_available"] = (
    data["distance_km"].notna().astype(int)
)

data["interstate_item"] = (
    data["customer_state"]
    != data["seller_state"]
).astype(int)

# 7. Aggregate to order level

features = (
    data.groupby("order_id")
    .agg(
        mean_distance_km=("distance_km", "mean"),
        max_distance_km=("distance_km", "max"),
        min_distance_km=("distance_km", "min"),
        interstate_item_ratio=("interstate_item", "mean"),
        distance_coverage=("distance_available", "mean")
    )
    .reset_index()
)

# 8. Validation

assert len(features) == 96470
assert features.order_id.is_unique

assert set(features.order_id) == set(population.order_id)

assert features["distance_coverage"].between(0, 1).all()

assert features["interstate_item_ratio"].between(0, 1).all()

known = features.dropna(subset=["mean_distance_km"])

assert (known["min_distance_km"] >= 0).all()

assert (
    known["min_distance_km"]
    <= known["mean_distance_km"] + 1e-8
).all()

assert (
    known["mean_distance_km"]
    <= known["max_distance_km"] + 1e-8
).all()

# 9. Save results

features.to_csv(
    OUTPUT / "geographic_features.csv",
    index=False
)

print("\n===== GEOGRAPHIC COVERAGE =====")

print("Item records:", len(data))

print("Orders:", len(features))

print(
    "Customer coordinate coverage:",
    data["customer_lat"].notna().mean()
)

print(
    "Seller coordinate coverage:",
    data["seller_lat"].notna().mean()
)

print(
    "Item distance coverage:",
    data["distance_available"].mean()
)

print(
    "Fully covered orders:",
    (features["distance_coverage"] == 1).sum()
)

print(
    "Partially covered orders:",
    features["distance_coverage"].between(
        0, 1, inclusive="neither"
    ).sum()
)

print(
    "Orders without distances:",
    (features["distance_coverage"] == 0).sum()
)

print("\n===== FEATURE DISTRIBUTION =====")

print(features.drop(columns="order_id").describe(
    percentiles=[0.5, 0.9, 0.95, 0.99]
).round(4).to_string())

print("\n===== MISSING VALUES =====")

print(features.isna().sum())

print("\nGEOGRAPHIC FEATURE ENGINEERING COMPLETE")
