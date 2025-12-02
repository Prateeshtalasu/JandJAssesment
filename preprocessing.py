"""
Data preprocessing module for time series data.

This module handles:
1. Converting timestamp strings to datetime objects
2. Sorting data chronologically
3. Removing duplicate timestamps
4. Performing strict chronological train/test splits to prevent data leakage
"""

from __future__ import annotations

from typing import Tuple

import pandas as pd


def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Preprocess time series data: convert timestamps, sort, and remove duplicates.
    
    This function ensures data is in the correct format for time series analysis:
    - Timestamps are converted from strings to datetime objects
    - Data is sorted chronologically (oldest to newest)
    - Duplicate timestamps are removed (keeps first occurrence)
    
    Expected timestamp format: "%m/%d/%Y %H:%M" (e.g., "05/01/2022 01:00")
    
    Args:
        df: DataFrame with 'timestamp' column as strings
        
    Returns:
        Preprocessed DataFrame with:
        - 'timestamp' column as datetime objects
        - Rows sorted by timestamp (ascending)
        - Duplicate timestamps removed
        - Index reset to sequential integers
        
    Raises:
        ValueError: If timestamp format cannot be parsed
    """
    # Create a copy to avoid modifying the original DataFrame
    processed = df.copy()
    
    # Convert timestamp strings to datetime objects
    # format="%m/%d/%Y %H:%M" matches the expected CSV format
    # errors="raise" ensures we catch any format mismatches early
    processed["timestamp"] = pd.to_datetime(
        processed["timestamp"],
        format="%m/%d/%Y %H:%M",
        errors="raise",
    )
    
    # Sort by timestamp to ensure chronological order
    # This is critical for time series analysis
    processed = processed.sort_values("timestamp")
    
    # Remove duplicate timestamps (keep first occurrence)
    # Duplicates could cause issues in train/test splits
    processed = processed.drop_duplicates(subset=["timestamp"])
    
    # Reset index to maintain clean sequential indexing after sorting/dropping
    processed = processed.reset_index(drop=True)
    return processed


def train_test_split(
    df: pd.DataFrame, train_ratio: float = 0.75, use_last_day: bool = False, min_validation_hours: int = 24
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Perform a strict chronological train/test split to prevent data leakage.
    
    This function splits time series data chronologically (not randomly):
    - If use_last_day=False: First train_ratio * 100% of rows (by time) → training set, remainder → test set
    - If use_last_day=True: All data up to (but not including) the last day → training set, last day → test set
      If the last day has fewer than min_validation_hours, uses the last min_validation_hours for validation instead.
    
    IMPORTANT: This is a time-based split, NOT a random split.
    Random splits would cause data leakage (future data in training, past data in test).
    
    The data must already be sorted chronologically before calling this function.
    
    Args:
        df: DataFrame sorted chronologically by timestamp
        train_ratio: Fraction of data to use for training when use_last_day=False (default: 0.75 = 75%)
        use_last_day: If True, split by last day instead of ratio (default: False)
        min_validation_hours: Minimum number of hours needed for validation (default: 24)
        
    Returns:
        Tuple of (train_df, test_df) where:
        - train_df: Training data (either first train_ratio portion or all data before last day/validation period)
        - test_df: Test/validation data (either remaining portion or last day/last N hours)
        
    Raises:
        ValueError: If train_ratio is invalid, data is insufficient, or last day cannot be determined
    """
    if use_last_day:
        # Split by last day: all data before the last day goes to training, last day goes to validation
        if "timestamp" not in df.columns:
            raise ValueError("DataFrame must have a 'timestamp' column to split by last day")
        
        # Get the date (without time) of the last timestamp
        last_timestamp = df["timestamp"].iloc[-1]
        last_date = last_timestamp.date()
        
        # Find the first index where the date equals the last date
        # This is the start of the last day
        df_dates = df["timestamp"].dt.date
        last_day_start_idx = df_dates[df_dates == last_date].index[0]
        last_day_hours = len(df) - last_day_start_idx
        
        # If the last day doesn't have enough hours, use the last min_validation_hours instead
        if last_day_hours < min_validation_hours:
            # Use the last min_validation_hours for validation
            if len(df) < min_validation_hours:
                raise ValueError(
                    f"Cannot split: dataset has only {len(df)} hours, need at least "
                    f"{min_validation_hours} hours for validation."
                )
            split_idx = len(df) - min_validation_hours
            train_df = df.iloc[:split_idx].copy()
            test_df = df.iloc[split_idx:].copy()
        else:
            # Validate we have enough data
            if last_day_start_idx == 0:
                raise ValueError("Cannot split: entire dataset is from a single day. Need at least 2 days of data.")
            
            if last_day_start_idx >= len(df):
                raise ValueError("Cannot split: unable to determine last day boundary.")
            
            # Split: everything before last day → training, last day → validation
            train_df = df.iloc[:last_day_start_idx].copy()
            test_df = df.iloc[last_day_start_idx:].copy()
        
        return train_df, test_df
    else:
        # Original ratio-based splitting logic
        # Validate train_ratio is between 0 and 1
        if not 0 < train_ratio < 1:
            raise ValueError("train_ratio must be between 0 and 1")

        # Calculate split index (75% of data for training)
        split_idx = int(len(df) * train_ratio)
        
        # Validate we have enough data to split
        if split_idx == 0 or split_idx >= len(df):
            raise ValueError("Not enough data to split with the provided ratio.")

        # Split chronologically: first portion for training, remainder for testing
        # Using .copy() to avoid SettingWithCopyWarning and ensure independent DataFrames
        train_df = df.iloc[:split_idx].copy()  # First portion (training)
        test_df = df.iloc[split_idx:].copy()   # Remaining portion (testing)
        return train_df, test_df
