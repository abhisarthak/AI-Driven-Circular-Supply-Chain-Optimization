from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    log_loss
)
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/audit/ml_historical"
OUTPUT.mkdir(parents=True, exist_ok=True)

SEED = 42
BUDGET = 0.25

# 1. Load existing validated order population

df = pd.read_csv(
    ROOT / "data/dashboard/order_level_data.csv"
)

paths = list(
    (ROOT / "data/raw").rglob(
        "olist_orders_dataset.csv"
    )
)

assert len(paths) == 1

orders = pd.read_csv(paths[0])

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

df = df.drop(columns=dates, errors="ignore")

df = df.merge(
    orders[["order_id"] + dates],
    on="order_id",
    validate="one_to_one"
)

assert len(df) == 96470

valid = (
    df["order_approved_at"].notna()
    & (
        df["order_approved_at"]
        >= df["order_purchase_timestamp"]
    )
    & (
        df["order_approved_at"]
        <= df["order_delivered_customer_date"]
    )
)

df = df.loc[valid].copy()

assert len(df) == 96395

df["prediction_time"] = df["order_approved_at"]

df = df.sort_values(
    ["prediction_time", "order_id"]
).reset_index(drop=True)

# Attach validated geographic features

geo = pd.read_csv(
    ROOT / "results/audit/ml_development/geographic_features.csv"
)

assert geo.order_id.is_unique
assert len(geo) == 96470

assert set(df.order_id).issubset(set(geo.order_id))

df = df.merge(
    geo,
    on="order_id",
    how="left",
    validate="one_to_one"
)

assert len(df) == 96395
assert df["distance_coverage"].notna().all()

# Attach historical performance features

history = pd.read_csv(
    ROOT / "results/audit/ml_development/historical_features.csv"
)

assert history.order_id.is_unique
assert len(history) == 96395

assert set(history.order_id) == set(df.order_id)

df = df.merge(
    history,
    on="order_id",
    how="left",
    validate="one_to_one"
)

assert len(df) == 96395

# 2. Feature engineering

df["promised_days"] = (
    df["order_estimated_delivery_date"]
    - df["order_purchase_timestamp"]
).dt.total_seconds() / 86400

df["remaining_days"] = (
    df["order_estimated_delivery_date"]
    - df["order_approved_at"]
).dt.total_seconds() / 86400

df["approval_hours"] = (
    df["order_approved_at"]
    - df["order_purchase_timestamp"]
).dt.total_seconds() / 3600

df["freight_ratio"] = (
    df["total_freight_value"]
    / df["total_product_value"].replace(0, np.nan)
)

df["interstate"] = (
    df["customer_state"] != df["seller_state"]
).astype(int)

df["payment_type_clean"] = (
    df["payment_type"].fillna("unknown")
    .map(lambda x: "_".join(
        sorted(m.strip() for m in str(x).split(","))
    ))
)

# 3. Feature configurations

base_numeric = [
    "num_items",
    "num_unique_products",
    "num_sellers",
    "total_product_value",
    "avg_product_price",
    "max_product_price",
    "total_freight_value",
    "total_product_weight_g",
    "total_product_volume_cm3",
    "avg_photos_qty",
    "total_payment_value",
    "total_payment_installments",
    "purchase_month",
    "purchase_quarter",
    "purchase_hour"
]

categorical = [
    "customer_state",
    "seller_state",
    "payment_type_clean",
    "purchase_weekday"
]

commitment = [
    "promised_days",
    "remaining_days",
    "approval_hours"
]

logistics = [
    "freight_ratio",
    "interstate"
]

geographic = [
    "mean_distance_km",
    "max_distance_km",
    "min_distance_km",
    "interstate_item_ratio",
    "distance_coverage"
]

historical = [
    "historical_seller_count",
    "historical_seller_risk_mean",
    "historical_seller_risk_max",
    "historical_route_count",
    "historical_route_risk_mean",
    "historical_route_risk_max",
    "recent_global_late_rate"
]

assert df[historical].notna().all().all()

configurations = {
    "E4_Historical": (
        base_numeric
        + commitment
        + logistics
        + geographic
        + historical
    )
}

target = "is_late_delivery"

# 4. Expanding-window development evaluation
# All evaluation periods precede the old final test.

windows = [
    ("W1", "2017-11-01", "2018-01-01"),
    ("W2", "2018-01-01", "2018-03-01"),
    ("W3", "2018-03-01", "2018-05-01")
]

models = {
    "Logistic Regression": LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        random_state=SEED
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=300,
        max_depth=15,
        min_samples_split=10,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=SEED,
        n_jobs=-1
    ),
    "XGBoost": XGBClassifier(
        n_estimators=500,
        learning_rate=0.05,
        max_depth=6,
        min_child_weight=5,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=SEED,
        n_jobs=-1
    )
}

results = []
split_rows = []

for window, start, end in windows:

    start = pd.Timestamp(start)
    end = pd.Timestamp(end)

    train = df.loc[
        (df["prediction_time"] < start)
        & (
            df["order_delivered_customer_date"]
            < start
        )
    ].copy()

    val = df.loc[
        (df["prediction_time"] >= start)
        & (df["prediction_time"] < end)
        & (
            df["order_delivered_customer_date"]
            < pd.Timestamp("2018-06-21 08:41:07")
        )
    ].copy()

    assert len(train) > 0
    assert len(val) > 0
    assert train[target].nunique() == 2
    assert val[target].nunique() == 2

    assert set(train.order_id).isdisjoint(val.order_id)

    assert train[
        "order_delivered_customer_date"
    ].max() < start

    assert val["prediction_time"].max() < pd.Timestamp(
        "2018-06-21 08:41:07"
    )

    y_train = train[target]
    y_val = val[target]

    prevalence = float(y_val.mean())

    split_rows.append({
        "Window": window,
        "Start": start,
        "End": end,
        "TrainingOrders": len(train),
        "ValidationOrders": len(val),
        "TrainingLateRate": y_train.mean(),
        "ValidationLateRate": prevalence
    })

    print("\nWINDOW:", window, start, end)
    print("Training orders:", len(train))
    print("Validation orders:", len(val))
    print("Validation late rate:", prevalence)

    for config, numeric in configurations.items():

        features = numeric + categorical

        preprocessor = ColumnTransformer([
            (
                "num",
                Pipeline([
                    ("imputer", SimpleImputer(
                        strategy="median"
                    )),
                    ("scaler", StandardScaler())
                ]),
                numeric
            ),
            (
                "cat",
                Pipeline([
                    ("imputer", SimpleImputer(
                        strategy="most_frequent"
                    )),
                    ("onehot", OneHotEncoder(
                        handle_unknown="ignore"
                    ))
                ]),
                categorical
            )
        ])

        for name, estimator in models.items():

            pipeline = Pipeline([
                ("preprocessor", clone(preprocessor)),
                ("model", clone(estimator))
            ])

            pipeline.fit(train[features], y_train)

            prob = pipeline.predict_proba(
                val[features]
            )[:, 1].astype(float)

            assert np.isfinite(prob).all()

            # Fixed-budget retrospective ranking.
            # This is not a streaming alert policy.

            k = int(len(val) * BUDGET)

            ranked = np.lexsort((
                val["order_id"].to_numpy(),
                -prob
            ))

            selected = ranked[:k]

            tp = int(
                y_val.to_numpy()[selected].sum()
            )

            precision = tp / k
            recall = tp / int(y_val.sum())

            f1 = (
                2 * precision * recall
                / (precision + recall)
                if precision + recall > 0 else 0
            )

            ap = average_precision_score(y_val, prob)

            row = {
                "Window": window,
                "Configuration": config,
                "Model": name,
                "Features": len(features),
                "ROC_AUC": roc_auc_score(y_val, prob),
                "AP": ap,
                "APLift": ap / prevalence,
                "Brier": brier_score_loss(y_val, prob),
                "LogLoss": log_loss(y_val, prob),
                "BaselineBrier": brier_score_loss(
                    y_val,
                    np.full(len(val), y_train.mean())
                ),
                "Precision": precision,
                "Recall": recall,
                "F1": f1,
                "RiskLift": precision / prevalence,
                "Alerts": k,
                "LateDetected": tp,
                "RandomExpectedDetected": k * prevalence
            }

            results.append(row)

            print(
                config, "|", name,
                "| AUC:", round(row["ROC_AUC"], 4),
                "| AP:", round(ap, 4),
                "| Lift:", round(row["RiskLift"], 4)
            )

# 5. Summarize development performance

results = pd.DataFrame(results)

assert len(results) == 9

summary = (
    results.groupby(
        ["Configuration", "Model", "Features"]
    )
    .agg(
        MeanAUC=("ROC_AUC", "mean"),
        MinAUC=("ROC_AUC", "min"),
        MeanAP=("AP", "mean"),
        MeanAPLift=("APLift", "mean"),
        MeanRecall=("Recall", "mean"),
        MeanF1=("F1", "mean"),
        MeanRiskLift=("RiskLift", "mean"),
        MinRiskLift=("RiskLift", "min"),
        MeanBrier=("Brier", "mean"),
        MeanBaselineBrier=("BaselineBrier", "mean")
    )
    .reset_index()
    .sort_values("MeanAPLift", ascending=False)
)

results.to_csv(
    OUTPUT / "feature_experiments.csv",
    index=False
)

summary.to_csv(
    OUTPUT / "feature_experiment_summary.csv",
    index=False
)

pd.DataFrame(split_rows).to_csv(
    OUTPUT / "development_windows.csv",
    index=False
)

print("\n===== DEVELOPMENT SUMMARY =====")
print(summary.round(6).to_string(index=False))

print("\nTotal experiments:", len(results))
print("Original final test period evaluated: NO")
print("FEATURE EXPERIMENTS COMPLETE")
