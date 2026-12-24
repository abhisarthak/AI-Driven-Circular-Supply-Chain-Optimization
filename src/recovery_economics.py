"""Configurable recovery economics and eligibility."""

from dataclasses import dataclass
import math

import numpy as np
import pandas as pd

from src.recovery_optimizer import PATHS


@dataclass(frozen=True)
class PathEconomics:

    revenue_fraction: float
    processing_fraction: float
    freight_multiplier: float
    fixed_cost: float = 0.0

    def __post_init__(self):

        parameters = {
            "revenue_fraction": self.revenue_fraction,
            "processing_fraction": self.processing_fraction,
            "freight_multiplier": self.freight_multiplier,
            "fixed_cost": self.fixed_cost,
        }

        for name, value in parameters.items():

            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value < 0
            ):
                raise ValueError(
                    f"Invalid economic parameter: {name}"
                )

        if self.revenue_fraction > 1:
            raise ValueError(
                "Revenue fraction cannot exceed 1."
            )


DEFAULT_ECONOMICS = {
    "resell": PathEconomics(0.70, 0.00, 0.80),
    "repair": PathEconomics(0.65, 0.12, 0.80),
    "refurbishment": PathEconomics(0.70, 0.20, 0.80),
    "recycling": PathEconomics(0.10, 0.03, 0.80),
    "disposal": PathEconomics(0.00, 0.05, 0.00),
}


CONDITION_ELIGIBILITY = {
    "excellent": (
        "resell", "recycling", "disposal"
    ),
    "good": (
        "resell", "repair",
        "recycling", "disposal"
    ),
    "repairable": (
        "repair", "refurbishment",
        "recycling", "disposal"
    ),
    "low": (
        "recycling", "disposal"
    ),
}


REQUIRED_COLUMNS = (
    "order_id",
    "order_item_id",
    "price",
    "freight_value",
    "recovery_condition",
)


def prepare_recovery_data(
    data: pd.DataFrame,
    economics=None,
):
    """Generate validated solver-ready return data."""

    if economics is None:
        economics = DEFAULT_ECONOMICS

    if not isinstance(data, pd.DataFrame):
        raise ValueError("Input must be a DataFrame.")

    if data.empty:
        raise ValueError("Return dataset cannot be empty.")

    if not data.columns.is_unique:
        raise ValueError("Duplicate column names.")

    if set(economics) != set(PATHS):
        raise ValueError(
            "Economics must define all recovery pathways."
        )

    for path, config in economics.items():

        if not isinstance(config, PathEconomics):
            raise ValueError(
                f"Invalid economics for {path}."
            )

    missing = sorted(
        set(REQUIRED_COLUMNS) - set(data.columns)
    )

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    df = data[list(REQUIRED_COLUMNS)].copy()
    df = df.reset_index(drop=True)

    keys = ["order_id", "order_item_id"]

    if df[keys].isna().any().any():
        raise ValueError("Missing item identifiers.")

    for key in keys:

        df[key] = df[key].astype(str).str.strip()

        if df[key].eq("").any():
            raise ValueError("Empty item identifiers.")

    if df.duplicated(keys).any():
        raise ValueError("Duplicate item identifiers.")

    for column in ["price", "freight_value"]:

        df[column] = pd.to_numeric(
            df[column], errors="raise"
        ).astype(float)

        values = df[column].to_numpy()

        if not np.isfinite(values).all():
            raise ValueError(
                f"Non-finite values in {column}."
            )

        if (values < 0).any():
            raise ValueError(
                f"Negative values in {column}."
            )

    if df.recovery_condition.isna().any():
        raise ValueError("Missing recovery condition.")

    df["recovery_condition"] = (
        df["recovery_condition"]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    # Support historical condition labels.
    df["recovery_condition"] = (
        df["recovery_condition"].replace({
            "low_recovery": "low",
        })
    )

    invalid = sorted(
        set(df.recovery_condition)
        - set(CONDITION_ELIGIBILITY)
    )

    if invalid:
        raise ValueError(
            f"Unknown recovery conditions: {invalid}"
        )

    for path in PATHS:

        config = economics[path]

        revenue = (
            df.price * config.revenue_fraction
        )

        processing = (
            df.price * config.processing_fraction
            + config.fixed_cost
        )

        freight = (
            df.freight_value
            * config.freight_multiplier
        )

        df[f"{path}_revenue"] = revenue

        df[f"{path}_processing_cost"] = processing

        df[f"{path}_freight_cost"] = freight

        df[f"{path}_net_value"] = (
            revenue - processing - freight
        )

        df[f"{path}_feasible"] = (
            df.recovery_condition.map(
                lambda condition:
                int(
                    path in
                    CONDITION_ELIGIBILITY[condition]
                )
            )
        )

    value_columns = [
        f"{p}_net_value" for p in PATHS
    ]

    if not np.isfinite(
        df[value_columns].to_numpy()
    ).all():
        raise ValueError(
            "Calculated economics are non-finite."
        )

    return df
