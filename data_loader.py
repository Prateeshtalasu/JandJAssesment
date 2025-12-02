"""
Data loading module for utility CSV files.

This module handles reading and basic validation of utility data files.
Each CSV must contain: utility_name, timestamp, and load columns.
"""

from pathlib import Path
from typing import Iterable

import pandas as pd


# Required columns that must be present in each utility CSV file
REQUIRED_COLUMNS: set[str] = {"utility_name", "timestamp", "load"}


def _validate_columns(columns: Iterable[str]) -> None:
    """
    Validate that the CSV file contains all required columns.
    
    This prevents runtime errors by catching missing columns early.
    
    Args:
        columns: Iterable of column names from the CSV file
        
    Raises:
        ValueError: If any required columns are missing
    """
    missing = REQUIRED_COLUMNS.difference(set(columns))
    if missing:
        missing_list = ", ".join(sorted(missing))
        raise ValueError(f"Missing required columns: {missing_list}")


def load_data(file_path: str | Path) -> pd.DataFrame:
    """
    Load a utility CSV file into a pandas DataFrame with validation.
    
    This function:
    1. Checks that the file exists
    2. Validates required columns are present
    3. Converts the 'load' column to numeric (handles invalid values gracefully)
    4. Drops rows with missing or invalid load values
    
    Expected CSV format:
        utility_name,timestamp,load
        Utility 1,05/01/2022 01:00,9624.3
        ...
    
    Args:
        file_path: Path to the CSV file (string or Path object)
        
    Returns:
        DataFrame with columns: utility_name, timestamp, load
        All rows have valid numeric load values
        
    Raises:
        FileNotFoundError: If the file doesn't exist
        ValueError: If required columns are missing
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {path}")

    # Read CSV into DataFrame
    df = pd.read_csv(path)
    
    # Validate required columns are present
    _validate_columns(df.columns)

    # Convert load column to numeric, coercing invalid values to NaN
    # This handles cases where load might be stored as strings or contain non-numeric data
    df["load"] = pd.to_numeric(df["load"], errors="coerce")
    
    # Drop rows where load is NaN (invalid or missing values)
    # Reset index to maintain clean sequential indexing
    df = df.dropna(subset=["load"]).reset_index(drop=True)
    return df

