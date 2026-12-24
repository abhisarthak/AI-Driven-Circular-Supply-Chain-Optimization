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
OUTPUT = ROOT / "results/audit/ml_calibration"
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

configurations = {
    "E3_Geographic": (
        base_numeric
        + commitment
        + logistics
        + geographic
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


from scipy.special import logit
from sklearn.metrics import precision_score, recall_score

numeric = configurations["E3_Geographic"]
features = numeric + categorical

results = []
splits = []

def build_model(weight):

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

    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", LogisticRegression(
            class_weight=weight,
            max_iter=1000,
            random_state=SEED
        ))
    ])


def logits(prob):
    return logit(
        np.clip(prob, 1e-6, 1 - 1e-6)
    ).reshape(-1, 1)


for window, start, end in windows:

    start = pd.Timestamp(start)
    end = pd.Timestamp(end)

    calibration_start = start - pd.Timedelta(days=60)

    train = df.loc[
        (df.prediction_time < calibration_start)
        & (
            df.order_delivered_customer_date
            < calibration_start
        )
    ].copy()

    calibration = df.loc[
        (df.prediction_time >= calibration_start)
        & (df.prediction_time < start)
        & (df.order_delivered_customer_date < start)
    ].copy()

    full_train = df.loc[
        (df.prediction_time < start)
        & (df.order_delivered_customer_date < start)
    ].copy()

    val = df.loc[
        (df.prediction_time >= start)
        & (df.prediction_time < end)
        & (
            df.order_delivered_customer_date
            < pd.Timestamp("2018-06-21 08:41:07")
        )
    ].copy()

    assert train[target].nunique() == 2
    assert calibration[target].nunique() == 2
    assert val[target].nunique() == 2

    assert set(train.order_id).isdisjoint(
        calibration.order_id
    )

    assert set(full_train.order_id).isdisjoint(
        val.order_id
    )

    assert set(calibration.order_id).isdisjoint(
        val.order_id
    )

    assert (
        train.order_delivered_customer_date.max()
        < calibration_start
    )

    assert (
        calibration.order_delivered_customer_date.max()
        < start
    )

    y_train = train[target]
    y_cal = calibration[target]
    y_val = val[target]

    prevalence = float(y_val.mean())

    splits.append({
        "Window": window,
        "TrainingOrders": len(train),
        "CalibrationOrders": len(calibration),
        "FullTrainingOrders": len(full_train),
        "ValidationOrders": len(val),
        "TrainingLateRate": y_train.mean(),
        "CalibrationLateRate": y_cal.mean(),
        "ValidationLateRate": prevalence
    })

    print("\nWINDOW:", window)
    print("Training:", len(train))
    print("Calibration:", len(calibration))
    print("Full training:", len(full_train))
    print("Validation:", len(val))

    balanced = build_model("balanced")
    balanced.fit(train[features], y_train)

    unweighted = build_model(None)
    unweighted.fit(train[features], y_train)

    full_balanced = build_model("balanced")
    full_balanced.fit(
        full_train[features],
        full_train[target]
    )

    full_unweighted = build_model(None)
    full_unweighted.fit(
        full_train[features],
        full_train[target]
    )

    cal_prob = balanced.predict_proba(
        calibration[features]
    )[:, 1]

    raw_prob = balanced.predict_proba(
        val[features]
    )[:, 1]

    # Sigmoid calibration on separate chronological data.

    calibrator = LogisticRegression(
        C=1e6,
        max_iter=1000,
        random_state=SEED
    )

    calibrator.fit(logits(cal_prob), y_cal)

    calibrated_prob = calibrator.predict_proba(
        logits(raw_prob)
    )[:, 1]

    predictions = {
        "Balanced_LR_Matched": raw_prob,

        "Unweighted_LR_Matched":
            unweighted.predict_proba(
                val[features]
            )[:, 1],

        "Sigmoid_Calibrated_LR":
            calibrated_prob,

        "Balanced_LR_Full":
            full_balanced.predict_proba(
                val[features]
            )[:, 1],

        "Unweighted_LR_Full":
            full_unweighted.predict_proba(
                val[features]
            )[:, 1],

        "Constant_Training_Prevalence":
            np.full(
                len(val),
                full_train[target].mean()
            ),

        "Constant_Recent_Prevalence":
            np.full(len(val), y_cal.mean()),

        "Business_Rule_Remaining_Days":
            -val.remaining_days.to_numpy()
    }

    k = int(len(val) * BUDGET)

    for name, score in predictions.items():

        score = np.asarray(score, dtype=float)

        assert np.isfinite(score).all()

        ranked = np.lexsort((
            val.order_id.to_numpy(),
            -score
        ))

        selected = ranked[:k]

        flagged = np.zeros(len(val), dtype=int)
        flagged[selected] = 1

        precision = precision_score(
            y_val, flagged, zero_division=0
        )

        recall = recall_score(
            y_val, flagged, zero_division=0
        )

        is_rule = name.startswith("Business_Rule")
        is_constant = name.startswith("Constant_")

        ap = average_precision_score(
            y_val, score
        )

        row = {
            "Window": window,
            "Method": name,
            "ROC_AUC": roc_auc_score(y_val, score),
            "AP": ap,
            "APLift": ap / prevalence,

            # Constants cannot meaningfully rank orders.
            # Report expected random-budget performance.
            "Precision": (
                prevalence if is_constant
                else precision
            ),

            "Recall": (
                k / len(val) if is_constant
                else recall
            ),

            "RiskLift": (
                1.0 if is_constant
                else precision / prevalence
            ),

            "Brier": (
                np.nan if is_rule
                else brier_score_loss(y_val, score)
            ),

            "LogLoss": (
                np.nan if is_rule
                else log_loss(y_val, score)
            ),

            "MeanPredictedProbability": (
                np.nan if is_rule else score.mean()
            ),

            "ActualLateRate": prevalence,

            "Alerts": k
        }

        results.append(row)

        print(
            name,
            "| AUC:", round(row["ROC_AUC"], 4),
            "| AP:", round(ap, 4),
            "| Recall:", round(row["Recall"], 4),
            "| Brier:", round(row["Brier"], 4)
        )

    print(
        "Calibration coefficient:",
        calibrator.coef_[0, 0]
    )

results = pd.DataFrame(results)

assert len(results) == 24

summary = (
    results.groupby("Method")
    .agg(
        MeanAUC=("ROC_AUC", "mean"),
        MinAUC=("ROC_AUC", "min"),
        MeanAP=("AP", "mean"),
        MeanAPLift=("APLift", "mean"),
        MeanRecall=("Recall", "mean"),
        MeanRiskLift=("RiskLift", "mean"),
        MinRiskLift=("RiskLift", "min"),
        MeanBrier=("Brier", "mean"),
        MeanLogLoss=("LogLoss", "mean")
    )
    .reset_index()
    .sort_values("MeanAPLift", ascending=False)
)

results.to_csv(
    OUTPUT / "calibration_experiments.csv",
    index=False
)

summary.to_csv(
    OUTPUT / "calibration_summary.csv",
    index=False
)

pd.DataFrame(splits).to_csv(
    OUTPUT / "calibration_windows.csv",
    index=False
)

print("\n===== CALIBRATION COMPARISON =====")
print(summary.round(6).to_string(index=False))

print("\nTotal evaluations:", len(results))
print("Original final test period evaluated: NO")
print("CALIBRATION EXPERIMENT COMPLETE")
