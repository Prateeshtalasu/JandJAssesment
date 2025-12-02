"""
Main pipeline orchestrator for LLM-based short-term load forecasting.

This module coordinates the end-to-end forecasting process:
1. Loads and preprocesses data for each utility
2. Performs strict chronological train/test split (last day reserved for validation)
3. Extracts the last 48 hours of training data for context
4. Builds prompts and generates forecasts using GPT4All with Mistral-7B-Instruct model
5. Evaluates predictions and saves results

All forecasting runs fully offline using local LLM models.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Dict, List

import pandas as pd

from data_loader import load_data
from llm_forecaster import LLMForecaster
from metrics import evaluate_predictions
from preprocessing import preprocess_data, train_test_split
from prompt_builder import build_prompt


DATA_FILES: Dict[str, Path] = {
    "Utility 1": Path("Utility_1_data.csv"),
    "Utility 2": Path("Utility_2_data.csv"),
    "Utility 3": Path("Utility_3_data.csv"),
}

# Model configuration - using Mistral-7B-Instruct for load forecasting
# Mistral-7B-Instruct is optimized for instruction following and forecasting tasks
MODEL_PATH = Path("models/mistral-7b-instruct-v0.1.Q4_K_M.gguf")
OUTPUT_DIR = Path("outputs")
FORECAST_HORIZON = 24  # Number of hours to forecast (24-hour ahead forecasting)
HISTORY_WINDOW = 48  # Last 48 hours (2 days) of training data for prompt context
# Note: History window is set to 48 hours to fit within the model's context window
# This provides sufficient context for daily patterns and recent trends


def _prepare_history(train_df: pd.DataFrame) -> pd.DataFrame:
    """
    Select the trailing window of training data for prompt context.
    
    Extracts the last 48 hours (2 days) of training data to provide
    the Mistral model with recent historical context for forecasting.
    
    Args:
        train_df: Full training dataset sorted chronologically
        
    Returns:
        DataFrame containing the last HISTORY_WINDOW hours of training data
    """
    window = min(HISTORY_WINDOW, len(train_df))
    return train_df.tail(window)


def _save_outputs(
    utility_name: str,
    test_slice: pd.DataFrame,
    predictions: List[float],
    metrics: Dict[str, float],
    raw_llm_response: str | None = None,
    prompt: str | None = None,
) -> None:
    """
    Save forecast results and metrics to disk.
    
    Creates a utility-specific directory under outputs/ and writes:
    - predictions.csv: Timestamps, actual loads, and predicted loads
    - metrics.json: MAE, MAPE, and RMSE values
    - llm_response.txt: Raw response from the LLM (if provided)
    - prompt.txt: The prompt sent to the LLM (if provided)
    
    Args:
        utility_name: Name of the utility (e.g., "Utility 1")
        test_slice: First 24 hours of test data used for evaluation
        predictions: LLM-generated forecast values (24 hourly predictions)
        metrics: Dictionary containing MAE, MAPE, and RMSE
        raw_llm_response: Raw text response from the LLM (optional)
        prompt: The prompt sent to the LLM (optional)
    """
    out_dir = OUTPUT_DIR / utility_name.replace(" ", "_")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Save predictions with timestamps for traceability
    export_df = pd.DataFrame(
        {
            "timestamp": test_slice["timestamp"].dt.strftime("%Y-%m-%d %H:%M"),
            "actual_load": test_slice["load"].to_list(),
            "predicted_load": predictions,
        }
    )
    export_df.to_csv(out_dir / "predictions.csv", index=False)

    # Save metrics as JSON for easy programmatic access
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    
    # Save raw LLM response if provided
    if raw_llm_response is not None:
        with open(out_dir / "llm_response.txt", "w", encoding="utf-8") as f:
            f.write(raw_llm_response)
    
    # Save prompt if provided
    if prompt is not None:
        with open(out_dir / "prompt.txt", "w", encoding="utf-8") as f:
            f.write(prompt)


def _print_metrics(utility_name: str, metrics: Dict[str, float]) -> None:
    """
    Print evaluation metrics to console in a readable format.
    
    Args:
        utility_name: Name of the utility being evaluated
        metrics: Dictionary containing metric names and values
    """
    print(f"\nResults for {utility_name}:")
    for name, value in metrics.items():
        print(f"  {name}: {value:.4f}")


def forecast_utility(
    utility_name: str, csv_path: Path, forecaster: LLMForecaster
) -> Dict[str, float]:
    """
    Execute the complete forecasting pipeline for a single utility.
    
    This function implements the forecasting logic:
    1. Load CSV file
    2. Convert timestamps and sort chronologically
    3. Split into training/validation (last day reserved for validation)
    4. Extract last 48 hours of training data for context
    5. Build structured prompt for Mistral model
    6. Generate 24-hour forecast using local Mistral-7B-Instruct model
    7. Compare predictions with first 24 rows of test set
    8. Compute and save metrics (MAE, MAPE, RMSE)
    
    Args:
        utility_name: Name of the utility (e.g., "Utility 1")
        csv_path: Path to the utility's CSV data file
        forecaster: Initialized LLMForecaster instance with Mistral model
        
    Returns:
        Dictionary containing MAE, MAPE, and RMSE metrics
        
    Raises:
        ValueError: If test set has fewer than 24 hours of data
    """
    print(f"\nProcessing {utility_name} from {csv_path} ...")
    
    # Step 1: Load and validate data
    df = load_data(csv_path)
    
    # Step 2: Preprocess (convert timestamps, sort, remove duplicates)
    df = preprocess_data(df)
    
    # Step 3: Strict chronological train/test split (last day for validation)
    # If last day has fewer than FORECAST_HORIZON hours, use last FORECAST_HORIZON hours instead
    train_df, test_df = train_test_split(df, use_last_day=True, min_validation_hours=FORECAST_HORIZON)

    # Validate we have enough test data for evaluation
    if len(test_df) < FORECAST_HORIZON:
        raise ValueError(
            f"Not enough test data for {utility_name}; need at least "
            f"{FORECAST_HORIZON} hours."
        )

    # Step 4: Extract last 48 hours of training data for context
    history_df = _prepare_history(train_df)
    
    # Step 5: Build structured prompt for LLM
    prompt = build_prompt(utility_name, history_df, horizon=FORECAST_HORIZON)
    
    # Step 6: Generate forecast using local LLM (fully offline)
    # Capture both predictions and raw LLM response
    result = forecaster.generate_forecast(
        prompt, expected_points=FORECAST_HORIZON, return_raw=True
    )
    predictions, raw_llm_response = result

    # Step 7: Compare predictions with first 24 hours of test set
    test_slice = test_df.iloc[:FORECAST_HORIZON].copy()
    actual = test_slice["load"].to_list()
    
    # Step 8: Compute evaluation metrics
    scores = evaluate_predictions(actual, predictions)

    # Save results and print metrics (including raw LLM response and prompt)
    _save_outputs(utility_name, test_slice, predictions, scores, raw_llm_response, prompt)
    _print_metrics(utility_name, scores)
    return scores


def _get_model_path(model_path_arg: str | None = None) -> Path:
    """
    Determine which model to use based on command-line argument or environment variable.
    
    Priority:
    1. Command-line argument (--model) - can be a path to a custom model file
    2. Environment variable (GPT4ALL_MODEL_PATH) - full path to model file
    3. Default model path (Mistral-7B-Instruct)
    
    Args:
        model_path_arg: Path to model file or None to use defaults
        
    Returns:
        Path to the model file
        
    Raises:
        FileNotFoundError: If the specified model file doesn't exist
    """
    # Priority 1: Command-line argument (allows custom model path)
    if model_path_arg:
        model_path = Path(model_path_arg)
        if not model_path.exists():
            raise FileNotFoundError(
                f"Model file not found: {model_path}\n"
                f"Expected default model at: {MODEL_PATH}\n"
                f"Run 'python download_mistral_model.py' to download the Mistral model."
            )
        return model_path
    
    # Priority 2: Environment variable with full path
    elif "GPT4ALL_MODEL_PATH" in os.environ:
        model_path = Path(os.environ["GPT4ALL_MODEL_PATH"])
        if not model_path.exists():
            raise FileNotFoundError(f"Model file not found at: {model_path}")
        return model_path
    
    # Priority 3: Default model (Mistral-7B-Instruct)
    else:
        model_path = MODEL_PATH
    
    # Verify model file exists
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model file not found: {model_path}\n"
            f"Expected Mistral model at: {MODEL_PATH}\n"
            f"Run 'python download_mistral_model.py' to download the model, "
            f"or use --model to specify a different model path."
        )
    
    return model_path


def main() -> None:
    """
    Main entry point for the forecasting pipeline.
    
    Orchestrates forecasting for all three utilities:
    - Utility 1 (Utility_1_data.csv)
    - Utility 2 (Utility_2_data.csv)
    - Utility 3 (Utility_3_data.csv)
    
    Each utility is processed independently with its own train/test split
    and evaluation metrics. Results are saved to outputs/<Utility_X>/
    
    Uses Mistral-7B-Instruct model by default for load forecasting.
    
    Command-line arguments:
        --model: Optional path to a custom model file. Default: Mistral-7B-Instruct
    """
    # Parse command-line arguments
    parser = argparse.ArgumentParser(
        description="LLM-based short-term load forecasting pipeline using Mistral-7B-Instruct",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python pipeline.py                              # Use default Mistral model
  python pipeline.py --model models/custom.gguf   # Use custom model path

Environment variables:
  GPT4ALL_MODEL_PATH=/path/to/model.gguf  # Override with full path to model file
        """
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Optional path to a custom model file. Default: Mistral-7B-Instruct model",
    )
    args = parser.parse_args()
    
    # Create output directory if it doesn't exist
    OUTPUT_DIR.mkdir(exist_ok=True)

    # Determine which model to use
    model_path = _get_model_path(args.model)
    
    # Display model information
    if model_path == MODEL_PATH:
        print(f"Using model: Mistral-7B-Instruct ({model_path.name})")
    else:
        print(f"Using custom model: {model_path}")
    
    print(f"Loading GPT4All model from: {model_path}")
    forecaster = LLMForecaster(model_path=model_path)

    # Process each utility sequentially
    for utility_name, csv_path in DATA_FILES.items():
        if not csv_path.exists():
            raise FileNotFoundError(f"Missing data file: {csv_path}")
        forecast_utility(utility_name, csv_path, forecaster)

    print("\nDone. Metrics and forecasts saved under outputs/.")


if __name__ == "__main__":
    main()
