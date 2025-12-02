"""
Prompt building module for LLM-based forecasting.

This module constructs structured prompts that instruct the local LLM
to generate 24-hour load forecasts based on historical data.
"""

from __future__ import annotations

from datetime import timedelta
import pandas as pd


def _format_history(history: pd.DataFrame) -> str:
    """
    Format historical load data into a readable string for the prompt.
    
    Converts each row into a "timestamp, load" format that the LLM can
    easily parse and understand. This provides context about past patterns.
    
    Args:
        history: DataFrame with 'timestamp' and 'load' columns
        
    Returns:
        Multi-line string with each line formatted as "YYYY-MM-DD HH:MM, load_value"
    """
    lines = []
    for _, row in history.iterrows():
        # Format timestamp as YYYY-MM-DD HH:MM for clarity
        stamp = row["timestamp"].strftime("%Y-%m-%d %H:%M")
        # Format load to 2 decimal places for consistency
        lines.append(f"{stamp}, {row['load']:.2f}")
    return "\n".join(lines)


def build_prompt(
    utility_name: str, history: pd.DataFrame, horizon: int = 24
) -> str:
    """
    Build a structured prompt for the Mistral model to generate load forecasts.
    
    This function creates a clear, instructional prompt that:
    1. Identifies the task (energy load forecasting)
    2. Provides historical context (last 48 hours of data)
    3. Specifies exact requirements (24 numeric values, no text)
    4. Sets the forecast start time (last timestamp + 1 hour)
    
    The prompt is designed to minimize parsing errors by being explicit
    about the expected output format while keeping token usage minimal.
    
    Args:
        utility_name: Name of the utility (e.g., "Utility 1")
        history: DataFrame containing the last 48 hours of training data
                 Must have 'timestamp' and 'load' columns
        horizon: Number of hours to forecast (default: 24)
        
    Returns:
        Formatted prompt string ready to send to the Mistral model
        
    Raises:
        ValueError: If history DataFrame is empty
    """
    if history.empty:
        raise ValueError("History is empty; cannot build prompt.")

    # Extract metadata for the prompt
    context_hours = len(history)  # Number of hours in history (typically 48)
    last_timestamp = history["timestamp"].iloc[-1]  # Most recent timestamp
    forecast_start = last_timestamp + timedelta(hours=1)  # First forecast hour
    
    # Format historical data into readable text (compact format to save tokens)
    # Use shorter timestamp format to reduce token count
    lines = []
    for _, row in history.iterrows():
        # Use shorter date format: YYYY-MM-DD HH:MM -> MM-DD HH:MM (saves tokens)
        stamp = row["timestamp"].strftime("%m-%d %H:%M")
        lines.append(f"{stamp},{row['load']:.1f}")  # 1 decimal instead of 2
    history_block = "\n".join(lines)

    # Construct the prompt - make it very direct and explicit
    # Use imperative language and be very clear about output format
    # Add example format to guide the model
    prompt = f"""Task: Predict next {horizon} hourly load values in MW.

Historical data ({context_hours} hours):
{history_block}

Instructions:
1. Analyze the pattern in the historical data above
2. Predict the next {horizon} hourly values starting from {forecast_start.strftime('%m-%d %H:%M')}
3. Output format: {horizon} numbers separated by commas
4. DO NOT include any text, explanations, or questions
5. Output ONLY numbers like this: 1234.5,1235.6,1236.7,...

Your output (numbers only):""".strip()
    return prompt
