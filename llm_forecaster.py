"""
LLM forecaster module using GPT4All for offline inference.

This module wraps the GPT4All library to provide a simple interface for
generating load forecasts using the Mistral-7B-Instruct model. All inference
runs fully offline without requiring internet connectivity or API keys.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import List, Tuple, Union

from gpt4all import GPT4All


# Regular expression to extract numeric values from LLM text output
# Matches integers and decimals (positive or negative)
NUMBER_REGEX = re.compile(r"[-+]?(?:\d*\.\d+|\d+)")


def _extract_numbers(text: str) -> List[float]:
    """
    Extract all numeric values from a text string using regex.
    
    This function parses the LLM's text output to find numeric values.
    It handles various formats: integers, decimals, negative numbers.
    
    Args:
        text: Raw text output from the LLM
        
    Returns:
        List of extracted numeric values as floats
    """
    return [float(match) for match in NUMBER_REGEX.findall(text)]


class LLMForecaster:
    """
    Wrapper around GPT4All for generating offline load forecasts.
    
    This class manages the Mistral-7B-Instruct model and provides a simple
    interface for generating forecasts. All operations run fully offline using
    a pre-downloaded .gguf model file.
    
    The model is configured with parameters optimized for numeric output:
    - Low temperature (0.1) for more deterministic results
    - Moderate top_p (0.95) for reasonable diversity
    - Slight repeat penalty (1.1) to avoid repetitive outputs
    """

    def __init__(
        self,
        model_path: str | Path,
        max_tokens: int = 400,
        temperature: float = 0.1,  # Lower temperature for more deterministic output
        top_p: float = 0.95,
        repeat_penalty: float = 1.1,
    ) -> None:
        """
        Initialize the LLM forecaster with a local model file.
        
        Args:
            model_path: Path to the .gguf model file
            max_tokens: Maximum tokens to generate (default: 400)
            temperature: Sampling temperature (lower = more deterministic)
            top_p: Nucleus sampling parameter (controls diversity)
            repeat_penalty: Penalty for repeating tokens (reduces repetition)
            
        Raises:
            FileNotFoundError: If the model file doesn't exist
        """
        self.model_file = Path(model_path)
        if not self.model_file.exists():
            raise FileNotFoundError(
                f"LLM model file not found at: {self.model_file}. "
                "Download or place the .gguf model before running."
            )

        # Initialize GPT4All with the local model
        # allow_download=False ensures fully offline operation
        # verbose=True provides progress information during model loading
        self.model = GPT4All(
            model_name=self.model_file.name,
            model_path=str(self.model_file.parent),
            allow_download=False,  # Critical: no internet access at runtime
            verbose=True,
        )
        
        # Store generation parameters for use in forecasting
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.repeat_penalty = repeat_penalty

    def generate_forecast(
        self, prompt: str, expected_points: int = 24, max_retries: int = 3, return_raw: bool = False
    ) -> Union[List[float], Tuple[List[float], str]]:
        """
        Generate a forecast by sending a prompt to the Mistral model.
        
        This method:
        1. Sends the prompt to the Mistral-7B-Instruct model via GPT4All
        2. Generates text output (should contain numeric values)
        3. Parses numeric values from the output
        4. Returns exactly expected_points values
        5. Retries up to max_retries times if output is invalid
        
        Args:
            prompt: The formatted prompt string (from prompt_builder)
            expected_points: Number of forecast values expected (default: 24)
            max_retries: Maximum number of retry attempts if output is invalid (default: 3)
            return_raw: If True, returns tuple of (values, raw_output); if False, returns only values
            
        Returns:
            If return_raw=False: List of exactly expected_points numeric forecast values
            If return_raw=True: Tuple of (List[float], str) containing values and raw LLM response
            
        Raises:
            ValueError: If the model doesn't return enough numeric values after all retries
        """
        last_raw_output = ""
        for attempt in range(max_retries):
            # Use chat_session() context manager for proper session handling
            with self.model.chat_session():
                # Generate text output from the LLM
                # The model will attempt to follow the prompt and return numeric values
                raw_output = self.model.generate(
                    prompt,
                    max_tokens=self.max_tokens,  # Limit output length
                    temp=self.temperature,       # Lower = more deterministic
                    top_p=self.top_p,           # Nucleus sampling
                    repeat_penalty=self.repeat_penalty,  # Reduce repetition
                )
                last_raw_output = raw_output

            # Extract all numeric values from the raw text output
            values = _extract_numbers(raw_output)
            
            # Check if we got enough values
            if len(values) >= expected_points:
                # Success! Return exactly the expected number of values
                if return_raw:
                    return values[:expected_points], last_raw_output
                return values[:expected_points]
            
            # If we didn't get enough values and this isn't the last attempt, retry
            if attempt < max_retries - 1:
                print(f"  Warning: Model returned {len(values)} values, expected {expected_points}. Retrying... (attempt {attempt + 2}/{max_retries})")
                # Slightly increase temperature for retry to get different output
                # Temperature is increased but capped at 0.3 for retries
                self.temperature = min(0.3, self.temperature + 0.1)
                continue
            else:
                # Last attempt failed
                raise ValueError(
                    f"Model returned {len(values)} numeric values after {max_retries} attempts, expected {expected_points}. "
                    f"Raw output from last attempt: {last_raw_output[:500]}"
                )
        
        # This should never be reached, but just in case
        raise ValueError(f"Failed to generate forecast after {max_retries} attempts")
