from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

from data_loader import REQUIRED_COLUMNS, load_data
from preprocessing import preprocess_data


DATA_FILES = {
    "Utility 1": Path("Utility_1_data.csv"),
    "Utility 2": Path("Utility_2_data.csv"),
    "Utility 3": Path("Utility_3_data.csv"),
}


def _print_error(message: str) -> None:
    print(f"  [ERROR] {message}")


def _summarize_file(name: str, path: Path) -> bool:
    print(f"\nChecking {name} ({path})")

    if not path.exists():
        _print_error("File not found.")
        return False

    raw_df = pd.read_csv(path)
    missing_cols = REQUIRED_COLUMNS.difference(set(raw_df.columns))
    if missing_cols:
        _print_error(f"Missing required columns: {', '.join(sorted(missing_cols))}")
        return False

    load_series = pd.to_numeric(raw_df["load"], errors="coerce")
    invalid_load = int(load_series.isna().sum())

    parsed_ts = pd.to_datetime(
        raw_df["timestamp"],
        format="%m/%d/%Y %H:%M",
        errors="coerce",
    )
    invalid_ts = int(parsed_ts.isna().sum())
    duplicate_ts = int(parsed_ts.duplicated().sum())

    try:
        cleaned_df = preprocess_data(load_data(path))
    except Exception as exc:
        _print_error(f"Failed to preprocess: {exc}")
        return False

    if cleaned_df.empty:
        _print_error("No usable rows after cleaning.")
        return False

    start_ts = cleaned_df["timestamp"].iloc[0]
    end_ts = cleaned_df["timestamp"].iloc[-1]

    print(f"  rows: {len(raw_df)}")
    print(f"  invalid load entries: {invalid_load}")
    print(f"  invalid timestamps: {invalid_ts}")
    print(f"  duplicate timestamps: {duplicate_ts}")
    print(f"  time span: {start_ts:%Y-%m-%d %H:%M} -> {end_ts:%Y-%m-%d %H:%M}")
    return True


def main() -> None:
    all_ok = True
    for name, path in DATA_FILES.items():
        all_ok = _summarize_file(name, path) and all_ok

    if not all_ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
