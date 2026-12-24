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
OUTPUT = ROOT / "results/audit/ml_final"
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



import json
import joblib
from sklearn.metrics import (
    confusion_matrix,
    f1_score
)

CUTOFF = pd.Timestamp("2018-06-21 08:41:07")
VALIDATION_START = pd.Timestamp("2018-04-15 20:17:11")

# 1. Establish chronological populations

train = df.loc[
    (df.prediction_time < VALIDATION_START)
    & (
        df.order_delivered_customer_date
        < VALIDATION_START
    )
].copy()

validation = df.loc[
    (df.prediction_time >= VALIDATION_START)
    & (df.prediction_time < CUTOFF)
    & (df.order_delivered_customer_date < CUTOFF)
].copy()

test = df.loc[
    df.prediction_time >= CUTOFF
].copy()

assert len(train) == 64403
assert len(validation) == 12611
assert len(test) == 14468

assert set(train.order_id).isdisjoint(validation.order_id)
assert set(train.order_id).isdisjoint(test.order_id)
assert set(validation.order_id).isdisjoint(test.order_id)

assert train.order_delivered_customer_date.max() < VALIDATION_START
assert validation.order_delivered_customer_date.max() < CUTOFF

assert len(features) == 29
assert len(set(features)) == 29

y_train = train[target]
y_val = validation[target]
y_test = test[target]

print("Training orders:", len(train))
print("Validation orders:", len(validation))
print("Test orders:", len(test))

print("Training late rate:", y_train.mean())
print("Validation late rate:", y_val.mean())
print("Test late rate:", y_test.mean())

# 2. Fit frozen model configuration

model = build_model(None)

model.fit(train[features], y_train)

val_prob = model.predict_proba(
    validation[features]
)[:, 1].astype(float)

test_prob = model.predict_proba(
    test[features]
)[:, 1].astype(float)

assert np.isfinite(val_prob).all()
assert np.isfinite(test_prob).all()

# 3. Freeze threshold using validation only

k_val = int(len(validation) * BUDGET)

threshold = np.sort(val_prob)[::-1][k_val - 1]

if (val_prob >= threshold).sum() > k_val:
    threshold = np.nextafter(threshold, np.inf)

assert (val_prob >= threshold).sum() <= k_val

print("Frozen validation threshold:", threshold)

# 4. Evaluate two different monitoring policies

prevalence = float(y_test.mean())
k_test = int(len(test) * BUDGET)

def evaluate(name, score, flagged, probability=True):

    flagged = np.asarray(flagged, dtype=int)

    tn, fp, fn, tp = confusion_matrix(
        y_test, flagged, labels=[0, 1]
    ).ravel()

    precision = precision_score(
        y_test, flagged, zero_division=0
    )

    recall = recall_score(
        y_test, flagged, zero_division=0
    )

    ap = average_precision_score(y_test, score)

    return {
        "Policy": name,
        "ROC_AUC": roc_auc_score(y_test, score),
        "AP": ap,
        "APLift": ap / prevalence,
        "Precision": precision,
        "Recall": recall,
        "F1": f1_score(
            y_test, flagged, zero_division=0
        ),
        "RiskLift": precision / prevalence,
        "Alerts": int(flagged.sum()),
        "WorkloadPct": flagged.mean() * 100,
        "RandomExpectedDetected": (
            flagged.sum() * prevalence
        ),
        "TP": int(tp),
        "FP": int(fp),
        "TN": int(tn),
        "FN": int(fn),
        "Brier": (
            brier_score_loss(y_test, score)
            if probability else np.nan
        ),
        "LogLoss": (
            log_loss(y_test, score)
            if probability else np.nan
        )
    }


def top_budget(score):

    ranked = np.lexsort((
        test.order_id.to_numpy(),
        -np.asarray(score)
    ))

    flagged = np.zeros(len(test), dtype=int)
    flagged[ranked[:k_test]] = 1

    return flagged


fixed_flags = (test_prob >= threshold).astype(int)
batch_flags = top_budget(test_prob)

rule_score = -test.remaining_days.to_numpy()
rule_flags = top_budget(rule_score)

results = pd.DataFrame([
    evaluate(
        "Frozen_Validation_Threshold",
        test_prob,
        fixed_flags
    ),
    evaluate(
        "Retrospective_Top_25_Percent",
        test_prob,
        batch_flags
    ),
    evaluate(
        "Business_Rule_Top_25_Percent",
        rule_score,
        rule_flags,
        probability=False
    )
])

# 5. Constant-prevalence probability benchmark

constant = np.full(
    len(test),
    y_train.mean()
)

baseline = {
    "ROC_AUC": 0.5,
    "AP": prevalence,
    "Brier": brier_score_loss(y_test, constant),
    "LogLoss": log_loss(y_test, constant),
    "ExpectedRandomRecall": k_test / len(test),
    "ExpectedRandomDetected": k_test * prevalence
}

# 6. Save prediction-level evidence

predictions = test[[
    "order_id",
    "prediction_time",
    target
]].copy()

predictions["risk_score"] = test_prob
predictions["fixed_threshold_flag"] = fixed_flags
predictions["batch_top25_flag"] = batch_flags
predictions["business_rule_flag"] = rule_flags

assert len(predictions) == 14468
assert predictions.order_id.is_unique

assert batch_flags.sum() == k_test
assert rule_flags.sum() == k_test

for row in results.itertuples(index=False):

    assert row.TP + row.FP + row.TN + row.FN == len(test)
    assert row.TP + row.FN == int(y_test.sum())
    assert row.TP + row.FP == row.Alerts

results.to_csv(
    OUTPUT / "final_ml_metrics.csv",
    index=False
)

predictions.to_csv(
    OUTPUT / "final_ml_predictions.csv",
    index=False
)

metadata = {
    "model": "Logistic Regression",
    "configuration": "E3_Geographic",
    "class_weight": None,
    "features": features,
    "numeric_features": numeric,
    "categorical_features": categorical,
    "training_orders": len(train),
    "validation_orders": len(validation),
    "test_orders": len(test),
    "validation_start": str(VALIDATION_START),
    "test_start": str(CUTOFF),
    "threshold": float(threshold),
    "monitoring_budget": BUDGET,
    "probability_calibration": "Not established",
    "evaluation": "Previously examined retrospective period",
    "baseline": baseline
}

with open(
    OUTPUT / "final_ml_metadata.json",
    "w"
) as f:
    json.dump(metadata, f, indent=2)

model_path = OUTPUT / "delivery_risk_model.joblib"

joblib.dump(model, model_path)

# Verify serialized model reproduces predictions.

loaded = joblib.load(model_path)

np.testing.assert_allclose(
    loaded.predict_proba(test[features])[:, 1],
    test_prob,
    rtol=0,
    atol=1e-12
)

print("\n===== FINAL RETROSPECTIVE EVALUATION =====")

print(results.round(6).to_string(index=False))

print("\n===== CONSTANT BASELINE =====")

print(json.dumps(baseline, indent=2))

print("\nModel serialization: VERIFIED")
print("Model configuration: FROZEN")
print("Independent prospective validation: NOT AVAILABLE")
print("FINAL ML EVALUATION COMPLETE")
