from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import (
    OneHotEncoder,
    StandardScaler
)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    brier_score_loss,
    log_loss
)

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/audit"
OUTPUT.mkdir(parents=True, exist_ok=True)

SEED = 42
MONITORING_BUDGET = 0.25

VALIDATION_START = pd.Timestamp(
    "2018-04-15 20:17:11"
)

TEST_START = pd.Timestamp(
    "2018-06-21 08:41:07"
)

print("=" * 75)
print("CHRONOLOGICAL ML VALIDATION")
print("=" * 75)

# =====================================================
# 1. LOAD AND RECONCILE DATA
# =====================================================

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
    how="left",
    validate="one_to_one"
)

assert len(df) == 96470
assert df["order_id"].is_unique

# =====================================================
# 2. TIMESTAMP QUALITY FILTER
# =====================================================

valid_timestamp = (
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

print("\nTimestamp anomalies excluded:",
      (~valid_timestamp).sum())

df = df.loc[valid_timestamp].copy()

# Prediction time is order approval.
df["prediction_time"] = df["order_approved_at"]

df = df.sort_values(
    ["prediction_time", "order_id"]
).reset_index(drop=True)

# =====================================================
# 3. FEATURE CONFIGURATION
# =====================================================

def clean_payment_type(x):

    if pd.isna(x):
        return "unknown"

    methods = [
        m.strip() for m in str(x).split(",")
    ]

    return "_".join(sorted(methods))


df["payment_type_clean"] = (
    df["payment_type"].apply(clean_payment_type)
)

numerical = [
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

features = numerical + categorical

assert len(features) == 19

target = "is_late_delivery"

# =====================================================
# 4. CHRONOLOGICAL SPLIT
# =====================================================

train = df.loc[
    (df["prediction_time"] < VALIDATION_START)
    & (
        df["order_delivered_customer_date"]
        < VALIDATION_START
    )
].copy()

val = df.loc[
    (df["prediction_time"] >= VALIDATION_START)
    & (df["prediction_time"] < TEST_START)
    & (
        df["order_delivered_customer_date"]
        < TEST_START
    )
].copy()

test = df.loc[
    df["prediction_time"] >= TEST_START
].copy()

assert train["prediction_time"].max() < (
    val["prediction_time"].min()
)

assert val["prediction_time"].max() < (
    test["prediction_time"].min()
)

assert train["order_delivered_customer_date"].max() < (
    VALIDATION_START
)

assert val["order_delivered_customer_date"].max() < (
    TEST_START
)

assert set(train.order_id).isdisjoint(val.order_id)
assert set(train.order_id).isdisjoint(test.order_id)
assert set(val.order_id).isdisjoint(test.order_id)

split_rows = []

for name, part in [
    ("Training", train),
    ("Validation", val),
    ("Testing", test)
]:

    assert part[target].nunique() == 2

    row = {
        "Split": name,
        "Orders": len(part),
        "LateOrders": int(part[target].sum()),
        "LateRate": part[target].mean(),
        "Start": part["prediction_time"].min(),
        "End": part["prediction_time"].max()
    }

    split_rows.append(row)

print("\nFINAL TEMPORAL SPLIT")
print(pd.DataFrame(split_rows).to_string(index=False))

X_train = train[features]
y_train = train[target]

X_val = val[features]
y_val = val[target]

X_test = test[features]
y_test = test[target]

# =====================================================
# 5. PREPROCESSING
# =====================================================

preprocessor = ColumnTransformer([
    (
        "num",
        Pipeline([
            ("imputer", SimpleImputer(
                strategy="median"
            )),
            ("scaler", StandardScaler())
        ]),
        numerical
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

# =====================================================
# 6. MODEL CONFIGURATIONS
# =====================================================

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

# =====================================================
# 7. EVALUATION FUNCTIONS
# =====================================================

def probability_metrics(y, prob):

    return {
        "ROC_AUC": roc_auc_score(y, prob),
        "AP": average_precision_score(y, prob),
        "Brier": brier_score_loss(y, prob),
        "LogLoss": log_loss(y, prob)
    }


def operational_metrics(y, prob, threshold):

    pred = (prob >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y, pred, labels=[0, 1]
    ).ravel()

    alerts = tp + fp

    precision = precision_score(
        y, pred, zero_division=0
    )

    return {
        "Threshold": threshold,
        "Accuracy": accuracy_score(y, pred),
        "Precision": precision,
        "Recall": recall_score(
            y, pred, zero_division=0
        ),
        "F1": f1_score(
            y, pred, zero_division=0
        ),
        "Alerts": alerts,
        "WorkloadPct": alerts / len(y) * 100,
        "WorkloadReductionPct":
            (1 - alerts / len(y)) * 100,
        "RiskLift": precision / y.mean(),
        "TP": tp,
        "FP": fp,
        "TN": tn,
        "FN": fn
    }


def select_threshold(prob, budget):

    # Select the largest feasible alert group
    # without exceeding the validation budget.
    scores = np.sort(prob)[::-1]

    k = int(len(scores) * budget)

    if k == 0:
        return np.nextafter(scores[0], np.inf)

    if k >= len(scores):
        return scores[-1]

    threshold = scores[k - 1]

    # Handle tied probabilities conservatively.
    if (prob >= threshold).sum() > k:
        threshold = np.nextafter(
            threshold, np.inf
        )

    assert (prob >= threshold).mean() <= budget

    return float(threshold)

# =====================================================
# 8. TRAIN AND VALIDATE MODELS
# =====================================================

validation_results = []
fitted = {}
thresholds = {}

for name, estimator in models.items():

    print("\nTRAINING:", name)

    pipeline = Pipeline([
        ("preprocessor", clone(preprocessor)),
        ("model", estimator)
    ])

    pipeline.fit(X_train, y_train)

    val_prob = pipeline.predict_proba(
        X_val
    )[:, 1].astype(float)

    assert np.isfinite(val_prob).all()

    threshold = select_threshold(
        val_prob,
        MONITORING_BUDGET
    )

    metrics = {
        "Model": name,
        **probability_metrics(y_val, val_prob),
        **operational_metrics(
            y_val, val_prob, threshold
        )
    }

    validation_results.append(metrics)

    fitted[name] = pipeline
    thresholds[name] = threshold

validation_df = pd.DataFrame(validation_results)

print("\nVALIDATION RESULTS")
print(validation_df.round(6).to_string(index=False))

# Select model using validation AP only.
selected_model = validation_df.sort_values(
    "AP", ascending=False
).iloc[0]["Model"]

print("\nSELECTED MODEL:", selected_model)
print("Selection criterion: Validation AP")
print("Monitoring budget:", MONITORING_BUDGET)

# =====================================================
# 9. FINAL HELD-OUT TEST EVALUATION
# =====================================================

pipeline = fitted[selected_model]
threshold = thresholds[selected_model]

test_prob = pipeline.predict_proba(
    X_test
)[:, 1].astype(float)

test_result = {
    "Model": selected_model,
    **probability_metrics(y_test, test_prob),
    **operational_metrics(
        y_test, test_prob, threshold
    )
}

test_df = pd.DataFrame([test_result])

print("\nFINAL HELD-OUT TEST RESULTS")
print(test_df.round(6).to_string(index=False))

print("\nCONSTANT-PREVALENCE BASELINE")

baseline_prob = np.full(
    len(y_test), y_train.mean()
)

print("Test prevalence:", y_test.mean())

print(
    "Baseline Brier:",
    brier_score_loss(y_test, baseline_prob)
)

print(
    "Baseline LogLoss:",
    log_loss(y_test, baseline_prob)
)

# =====================================================
# 10. SAVE RESULTS
# =====================================================

pd.DataFrame(split_rows).to_csv(
    OUTPUT / "temporal_split_summary.csv",
    index=False
)

validation_df.to_csv(
    OUTPUT / "temporal_validation_metrics.csv",
    index=False
)

test_df.to_csv(
    OUTPUT / "temporal_test_metrics.csv",
    index=False
)

pd.DataFrame({
    "order_id": test["order_id"].values,
    "prediction_time":
        test["prediction_time"].values,
    "actual": y_test.values,
    "probability": test_prob,
    "flagged": (
        test_prob >= threshold
    ).astype(int)
}).to_csv(
    OUTPUT / "temporal_test_predictions.csv",
    index=False
)

print("\nTEMPORAL VALIDATION COMPLETE")
