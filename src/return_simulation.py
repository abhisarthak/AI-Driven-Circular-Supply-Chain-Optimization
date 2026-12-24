"""Reproducible historical return simulation."""

from numbers import Integral

import numpy as np
import pandas as pd


PROBABILITY_MAP = {
    0: 0.02,
    1: 0.04,
    2: 0.07,
    3: 0.12,
    4: 0.18,
    5: 0.25,
    6: 0.35,
}


def prepare_simulation_population(data):

    required = [
        "order_id",
        "order_item_id",
        "price",
        "freight_value",
        "average_review_score",
        "is_late_delivery",
    ]

    if data.empty:
        raise ValueError("Empty source population.")

    if not data.columns.is_unique:
        raise ValueError("Duplicate columns.")

    missing = set(required) - set(data.columns)

    if missing:
        raise ValueError(
            f"Missing columns: {sorted(missing)}"
        )

    df = data[required].copy().reset_index(drop=True)

    keys = ["order_id", "order_item_id"]

    if df[keys].isna().any().any():
        raise ValueError("Missing identifiers.")

    for key in keys:
        df[key] = df[key].astype(str).str.strip()

        if df[key].eq("").any():
            raise ValueError("Empty identifiers.")

    if df.duplicated(keys).any():
        raise ValueError("Duplicate source items.")

    for column in ["price", "freight_value"]:

        df[column] = pd.to_numeric(
            df[column], errors="raise"
        ).astype(float)

        if not np.isfinite(df[column]).all():
            raise ValueError(
                f"Non-finite values in {column}."
            )

        if df[column].lt(0).any():
            raise ValueError(
                f"Negative values in {column}."
            )

    if not df.is_late_delivery.isin([0, 1]).all():
        raise ValueError("Invalid delivery indicator.")

    review = pd.to_numeric(
        df.average_review_score,
        errors="raise",
    )

    observed = review.dropna()

    if not observed.between(1, 5).all():
        raise ValueError("Invalid review score.")

    late = df.is_late_delivery

    price_75 = df.price.quantile(0.75)
    price_median = df.price.median()

    df["return_risk_score"] = (
        3 * review.le(2).fillna(False).astype(int)
        + review.eq(3).fillna(False).astype(int)
        + 2 * late.eq(1).astype(int)
        + df.price.ge(price_75).astype(int)
    )

    df["return_probability"] = (
        df.return_risk_score.map(PROBABILITY_MAP)
    )

    df["recovery_score"] = (
        3 * review.ge(4).fillna(False).astype(int)
        + 2 * review.eq(3).fillna(False).astype(int)
        + review.le(2).fillna(False).astype(int)
        + late.eq(0).astype(int)
        + df.price.ge(price_median).astype(int)
    )

    df["recovery_condition"] = np.select(
        [
            df.recovery_score.ge(5),
            df.recovery_score.ge(4),
            df.recovery_score.ge(2),
        ],
        [
            "excellent",
            "good",
            "repairable",
        ],
        default="low_recovery",
    )

    return df


def simulate_returns(population, seed):

    if (
        isinstance(seed, bool)
        or not isinstance(seed, Integral)
        or not 0 <= seed < 2**32
    ):
        raise ValueError("Invalid random seed.")

    probabilities = (
        population.return_probability
        .to_numpy(dtype=float)
    )

    if not np.isfinite(probabilities).all():
        raise ValueError("Non-finite probabilities.")

    if (
        (probabilities < 0).any()
        or (probabilities > 1).any()
    ):
        raise ValueError("Invalid probabilities.")

    rng = np.random.RandomState(int(seed))

    selected = rng.binomial(
        n=1,
        p=probabilities,
    ).astype(bool)

    return (
        population.loc[selected]
        .copy()
        .reset_index(drop=True)
    )
