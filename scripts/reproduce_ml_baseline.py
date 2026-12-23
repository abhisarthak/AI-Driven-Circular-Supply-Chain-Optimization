from pathlib import Path
import time

import numpy as np
import pandas as pd
import sklearn
import xgboost

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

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

DATA = ROOT / "data/dashboard/order_level_data.csv"

OUTPUT = ROOT / "results/audit"
OUTPUT.mkdir(parents=True, exist_ok=True)

SEED = 42

print("=" * 75)
print("INDEPENDENT ML BASELINE REPRODUCTION")
print("=" * 75)

print("NumPy:", np.__version__)
print("Pandas:", pd.__version__)
print("Scikit-learn:", sklearn.__version__)
print("XGBoost:", xgboost.__version__)

# ============================================================
# 1. LOAD DATA
# ============================================================

df = pd.read_csv(DATA)

assert len(df) == 96470
assert df["order_id"].is_unique
assert df["is_late_delivery"].sum() == 7826

# Reproduce original payment cleaning
def clean_payment_type(x):
    if pd.isna(x):
        return "unknown"

    methods = [m.strip() for m in str(x).split(",")]
    return "_".join(sorted(methods))


df["payment_type_clean"] = (
    df["payment_type"].apply(clean_payment_type)
)

# ============================================================
# 2. FEATURE CONFIGURATION
# ============================================================

numerical_features = [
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

categorical_features = [
    "customer_state",
    "seller_state",
    "payment_type_clean",
    "purchase_weekday"
]

feature_columns = (
    numerical_features + categorical_features
)

X = df[feature_columns].copy()
y = df["is_late_delivery"].copy()

assert X.shape == (96470, 19)
assert len(numerical_features) == 15
assert len(categorical_features) == 4

# ============================================================
# 3. ORIGINAL RANDOM SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=SEED,
    stratify=y
)

assert len(X_train) == 77176
assert len(X_test) == 19294
assert y_test.sum() == 1565

assert set(X_train.index).isdisjoint(X_test.index)

print("\nDATA SPLIT")
print("Training:", X_train.shape)
print("Testing:", X_test.shape)
print("Training positives:", y_train.sum())
print("Testing positives:", y_test.sum())

# ============================================================
# 4. PREPROCESSING
# ============================================================

def build_preprocessor():

    numerical_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_transformer = Pipeline([
        ("imputer", SimpleImputer(
            strategy="most_frequent"
        )),
        ("onehot", OneHotEncoder(
            handle_unknown="ignore"
        ))
    ])

    return ColumnTransformer([
        ("num", numerical_transformer,
         numerical_features),

        ("cat", categorical_transformer,
         categorical_features)
    ])

# ============================================================
# 5. ORIGINAL MODEL CONFIGURATIONS
# ============================================================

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

reference = {
    "Logistic Regression": {
        "Accuracy": 0.6371,
        "Precision": 0.1239,
        "Recall": 0.5719,
        "F1": 0.2036,
        "ROC_AUC": 0.6496,
        "AP": 0.1428
    },

    "Random Forest": {
        "Accuracy": 0.7844,
        "Precision": 0.1913,
        "Recall": 0.5137,
        "F1": 0.2788,
        "ROC_AUC": 0.7280,
        "AP": 0.2203
    },

    "XGBoost": {
        "Accuracy": 0.9185,
        "Precision": 0.4429,
        "Recall": 0.0198,
        "F1": 0.0379,
        "ROC_AUC": 0.7338,
        "AP": 0.2244
    }
}

# ============================================================
# 6. TRAIN AND EVALUATE
# ============================================================

results = []
comparisons = []
fitted_models = {}
probabilities = {}

for name, estimator in models.items():

    print("\n" + "=" * 75)
    print("TRAINING:", name)
    print("=" * 75)

    pipeline = Pipeline([
        ("preprocessor", build_preprocessor()),
        ("model", estimator)
    ])

    start = time.perf_counter()

    pipeline.fit(X_train, y_train)

    elapsed = time.perf_counter() - start

    pred = pipeline.predict(X_test)
    prob = pipeline.predict_proba(X_test)[:, 1]

    assert np.isfinite(prob).all()
    assert ((prob >= 0) & (prob <= 1)).all()

    tn, fp, fn, tp = confusion_matrix(
        y_test, pred, labels=[0, 1]
    ).ravel()

    metrics = {
        "Accuracy": accuracy_score(y_test, pred),
        "Precision": precision_score(
            y_test, pred, zero_division=0
        ),
        "Recall": recall_score(
            y_test, pred, zero_division=0
        ),
        "F1": f1_score(
            y_test, pred, zero_division=0
        ),
        "ROC_AUC": roc_auc_score(y_test, prob),
        "AP": average_precision_score(y_test, prob)
    }

    results.append({
        "Model": name,
        **metrics,
        "Brier": brier_score_loss(y_test, prob),
        "LogLoss": log_loss(y_test, prob),
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp,
        "TrainingSeconds": elapsed
    })

    for metric, value in metrics.items():

        expected = reference[name][metric]

        comparisons.append({
            "Model": name,
            "Metric": metric,
            "Reference": expected,
            "Reproduced": value,
            "Difference": value - expected,
            "Match4Decimals": (
                round(value, 4) == expected
            )
        })

        print(
            f"{metric:<12} "
            f"Reference={expected:.4f} "
            f"Reproduced={value:.4f}"
        )

    print("\nConfusion matrix:")
    print([[tn, fp], [fn, tp]])

    print("Training seconds:", round(elapsed, 2))

    print(
        "Encoded feature count:",
        len(
            pipeline.named_steps["preprocessor"]
            .get_feature_names_out()
        )
    )

    fitted_models[name] = pipeline
    probabilities[name] = prob

# ============================================================
# 7. MODEL RECONCILIATION
# ============================================================

results_df = pd.DataFrame(results)
comparison_df = pd.DataFrame(comparisons)

print("\n" + "=" * 75)
print("REPRODUCED MODEL PERFORMANCE")
print("=" * 75)

print(results_df.round(6).to_string(index=False))

print("\nREFERENCE COMPARISON")

print(comparison_df.round(6).to_string(index=False))

print(
    "\nExact four-decimal matches:",
    comparison_df["Match4Decimals"].sum(),
    "/",
    len(comparison_df)
)

# ============================================================
# 8. XGBOOST THRESHOLD REPRODUCTION
# ============================================================

xgb_prob = probabilities["XGBoost"]

threshold_results = []

for threshold in np.arange(0.05, 0.71, 0.05):

    pred = (xgb_prob >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_test, pred, labels=[0, 1]
    ).ravel()

    alerts = tp + fp
    workload = alerts / len(y_test)

    threshold_results.append({
        "Threshold": round(threshold, 2),
        "Precision": precision_score(
            y_test, pred, zero_division=0
        ),
        "Recall": recall_score(
            y_test, pred, zero_division=0
        ),
        "F1": f1_score(
            y_test, pred, zero_division=0
        ),
        "Alerts": alerts,
        "TP": tp,
        "FP": fp,
        "TN": tn,
        "FN": fn,
        "WorkloadPct": workload * 100,
        "WorkloadReductionPct": (1-workload)*100
    })

threshold_df = pd.DataFrame(threshold_results)

print("\n" + "=" * 75)
print("XGBOOST HISTORICAL THRESHOLD ANALYSIS")
print("=" * 75)

print(threshold_df.round(6).to_string(index=False))

# ============================================================
# 9. FEATURE IMPORTANCE
# ============================================================

xgb_pipeline = fitted_models["XGBoost"]

names = (
    xgb_pipeline.named_steps["preprocessor"]
    .get_feature_names_out()
)

importance = (
    xgb_pipeline.named_steps["model"]
    .feature_importances_
)

importance_df = pd.DataFrame({
    "Feature": names,
    "Importance": importance
}).sort_values("Importance", ascending=False)

customer_importance = importance_df.loc[
    importance_df["Feature"].str.startswith(
        "cat__customer_state_"
    ),
    "Importance"
].sum()

seller_importance = importance_df.loc[
    importance_df["Feature"].str.startswith(
        "cat__seller_state_"
    ),
    "Importance"
].sum()

print("\nGEOGRAPHICAL FEATURE IMPORTANCE")

print("Customer:", customer_importance * 100)
print("Seller:", seller_importance * 100)

print(
    "Combined:",
    (customer_importance + seller_importance) * 100
)

# ============================================================
# 10. SAVE INDEPENDENT AUDIT OUTPUTS
# ============================================================

results_df.to_csv(
    OUTPUT / "ml_baseline_metrics.csv",
    index=False
)

comparison_df.to_csv(
    OUTPUT / "ml_baseline_reconciliation.csv",
    index=False
)

threshold_df.to_csv(
    OUTPUT / "xgboost_threshold_reproduction.csv",
    index=False
)

importance_df.to_csv(
    OUTPUT / "xgboost_feature_importance.csv",
    index=False
)

predictions = pd.DataFrame({
    "order_id": df.loc[X_test.index, "order_id"].values,
    "actual": y_test.values,
    "logistic_probability": probabilities[
        "Logistic Regression"
    ],
    "rf_probability": probabilities[
        "Random Forest"
    ],
    "xgb_probability": xgb_prob
})

predictions.to_csv(
    OUTPUT / "ml_baseline_predictions.csv",
    index=False
)

print("\nOUTPUT FILES")

for path in sorted(OUTPUT.glob("*.csv")):
    print(path.relative_to(ROOT))

print("\nBASELINE REPRODUCTION COMPLETE")
