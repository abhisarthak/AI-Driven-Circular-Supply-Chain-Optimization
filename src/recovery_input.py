"""External business CSV ingestion and validation."""

import csv
import io

import pandas as pd

from src.recovery_economics import (
    REQUIRED_COLUMNS,
    prepare_recovery_data,
)


MAX_FILE_BYTES = 10 * 1024 * 1024
MAX_ROWS = 20000


def load_returns_csv(content: bytes):
    """Read and validate a business returns CSV."""

    if not isinstance(content, bytes):
        raise ValueError("CSV content must be bytes.")

    if not content:
        raise ValueError("Uploaded file is empty.")

    if len(content) > MAX_FILE_BYTES:
        raise ValueError("File exceeds the 10 MB limit.")

    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError(
            "CSV must use UTF-8 encoding."
        ) from exc

    try:
        reader = csv.reader(
            io.StringIO(text),
            strict=True,
        )

        header = next(reader, None)

        if not header:
            raise ValueError("CSV header is missing.")

        header = [
            column.strip().lower()
            for column in header
        ]

        if len(header) != len(set(header)):
            raise ValueError("Duplicate CSV columns.")

        if any(not column for column in header):
            raise ValueError("Empty column name.")

        missing = sorted(
            set(REQUIRED_COLUMNS) - set(header)
        )

        if missing:
            raise ValueError(
                f"Missing required columns: {missing}"
            )

        records = []

        for row in reader:

            if not row or all(
                not value.strip() for value in row
            ):
                continue

            if len(row) != len(header):
                raise ValueError(
                    f"Invalid field count near "
                    f"CSV line {reader.line_num}."
                )

            records.append(row)

            if len(records) > MAX_ROWS:
                raise ValueError(
                    f"Maximum supported rows: {MAX_ROWS}"
                )

    except csv.Error as exc:
        raise ValueError(
            f"Malformed CSV: {exc}"
        ) from exc

    if not records:
        raise ValueError("CSV contains no return items.")

    df = pd.DataFrame(
        records,
        columns=header,
    )

    # Reuse the verified business validation layer.
    # Identifiers remain strings, preserving leading zeros.

    prepared = prepare_recovery_data(df)

    return prepared[
        list(REQUIRED_COLUMNS)
    ].copy()


def create_sample_returns():
    """Generate an illustrative business input template."""

    return pd.DataFrame({
        "order_id": [
            "ORD001", "ORD002", "ORD003",
            "ORD004", "ORD005", "ORD006",
            "ORD007", "ORD008",
        ],
        "order_item_id": ["1"] * 8,
        "price": [
            250, 400, 150, 80,
            600, 120, 350, 90,
        ],
        "freight_value": [
            25, 40, 15, 10,
            50, 20, 30, 12,
        ],
        "recovery_condition": [
            "excellent", "good",
            "repairable", "low",
            "good", "repairable",
            "excellent", "low",
        ],
    })


def sample_csv_bytes():

    return create_sample_returns().to_csv(
        index=False
    ).encode("utf-8")
