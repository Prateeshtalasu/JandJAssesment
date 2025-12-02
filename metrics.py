"""
Evaluation metrics module for forecast accuracy.

This module computes standard time series forecasting metrics:
- MAE (Mean Absolute Error): Average absolute difference
- MAPE (Mean Absolute Percentage Error): Average percentage error
- RMSE (Root Mean Squared Error): Penalizes larger errors more
"""

from __future__ import annotations

from typing import Dict, Iterable, List

import numpy as np


def mae(actual: Iterable[float], predicted: Iterable[float]) -> float:
    """
    Calculate Mean Absolute Error (MAE).
    
    MAE measures the average absolute difference between predicted and actual values.
    Lower values indicate better accuracy.
    
    Formula: MAE = mean(|actual - predicted|)
    
    Args:
        actual: Iterable of actual/true load values
        predicted: Iterable of predicted load values
        
    Returns:
        MAE value (same units as the load values)
    """
    actual_arr = np.array(list(actual), dtype=float)
    pred_arr = np.array(list(predicted), dtype=float)
    return float(np.mean(np.abs(actual_arr - pred_arr)))


def mape(actual: Iterable[float], predicted: Iterable[float]) -> float:
    """
    Calculate Mean Absolute Percentage Error (MAPE).
    
    MAPE measures the average percentage error relative to actual values.
    This makes it easier to compare errors across different scales.
    Lower values indicate better accuracy.
    
    Formula: MAPE = mean(|(actual - predicted) / actual|) * 100
    
    Args:
        actual: Iterable of actual/true load values
        predicted: Iterable of predicted load values
        
    Returns:
        MAPE value as a percentage (0-100+)
    """
    actual_arr = np.array(list(actual), dtype=float)
    pred_arr = np.array(list(predicted), dtype=float)
    
    # Avoid division by zero by adding a tiny epsilon where actual is zero
    # This prevents errors when actual load is exactly 0 (rare but possible)
    epsilon = 1e-6
    denom = np.where(actual_arr == 0, epsilon, actual_arr)
    
    # Calculate percentage error and multiply by 100 to get percentage
    return float(np.mean(np.abs((actual_arr - pred_arr) / denom)) * 100)


def rmse(actual: Iterable[float], predicted: Iterable[float]) -> float:
    """
    Calculate Root Mean Squared Error (RMSE).
    
    RMSE measures the square root of the average squared differences.
    It penalizes larger errors more than MAE, making it sensitive to outliers.
    Lower values indicate better accuracy.
    
    Formula: RMSE = sqrt(mean((actual - predicted)^2))
    
    Args:
        actual: Iterable of actual/true load values
        predicted: Iterable of predicted load values
        
    Returns:
        RMSE value (same units as the load values)
    """
    actual_arr = np.array(list(actual), dtype=float)
    pred_arr = np.array(list(predicted), dtype=float)
    return float(np.sqrt(np.mean((actual_arr - pred_arr) ** 2)))


def evaluate_predictions(
    actual: Iterable[float], predicted: Iterable[float]
) -> Dict[str, float]:
    """
    Compute all evaluation metrics for forecast predictions.
    
    This function calculates MAE, MAPE, and RMSE in a single call,
    providing a comprehensive evaluation of forecast accuracy.
    
    Args:
        actual: Iterable of actual/true load values (from test set)
        predicted: Iterable of predicted load values (from LLM forecast)
        
    Returns:
        Dictionary containing:
        - "MAE": Mean Absolute Error
        - "MAPE": Mean Absolute Percentage Error (as percentage)
        - "RMSE": Root Mean Squared Error
    """
    return {
        "MAE": mae(actual, predicted),
        "MAPE": mape(actual, predicted),
        "RMSE": rmse(actual, predicted),
    }

