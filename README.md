# Local LLM-Based Short Term Load Forecasting

A production-grade, fully reproducible pipeline that forecasts the next 24 hourly loads for three utilities using a local GPT4All `.gguf` model. Everything runs offline inside Docker on ARM64-compatible environments.

## Overview

This project implements an end-to-end short-term load forecasting system that uses a local Large Language Model (LLM) to predict electricity demand. Unlike traditional forecasting methods, this approach leverages the pattern recognition capabilities of LLMs to understand temporal patterns, seasonality, and trends in historical load data.

## Key Features

- **Fully Offline Operation**: GPT4All offline inference (no cloud APIs, no keys, no external services)
- **Strict Data Leakage Prevention**: Chronological train/test split (75/25) ensures no future data leaks into training
- **LLM-Driven Forecasting**: Uses the last 48 hours (2 days) of training data as context for predictions (reduced from 168 hours to fit model's context window)
- **Comprehensive Evaluation**: Computes MAE, MAPE, and RMSE metrics for each utility
- **Production-Ready**: Modular, well-documented code with Docker support for easy deployment
- **ARM64 Compatible**: Docker image built for ARM64 architecture (e.g., Apple Silicon, ARM servers)

## Why GPT4All?

GPT4All provides local `.gguf` models with a lightweight Python runtime that:

- Works on ARM64 architectures (Apple Silicon, ARM servers)
- Does not require internet access after the model is downloaded
- Runs entirely offline without API keys or cloud services
- Offers a good balance between model size and forecasting capability

The Dockerfile downloads the model during build time, so runtime execution is fully offline.

## Project Structure

```
JandJassesment/
├── pipeline.py              # Main orchestrator - runs forecasting for all utilities
├── data_loader.py           # CSV loading and validation
├── preprocessing.py         # Timestamp conversion, sorting, train/test split
├── prompt_builder.py        # Constructs structured prompts for LLM
├── llm_forecaster.py        # GPT4All wrapper and numeric parsing
├── metrics.py               # MAE, MAPE, RMSE calculations
├── download_model.py        # Helper script to download LLM model
├── check_data.py            # Data validation script
├── Dockerfile               # ARM64-compatible container definition
├── requirements.txt         # Python dependencies
├── README.md                # This file
├── LEARNING_GUIDE.md        # Educational guide for beginners
├── RUN_GUIDE.md             # Step-by-step execution instructions
├── scripts/
│   ├── run_all.sh          # Convenience runner script
│   └── check_data.py       # Data validation helper
├── models/                  # Directory for .gguf model files
├── outputs/                 # Generated forecasts and metrics (created at runtime)
│   ├── Utility_1/
│   │   ├── predictions.csv
│   │   └── metrics.json
│   ├── Utility_2/
│   └── Utility_3/
├── Utility_1_data.csv       # 3 months of hourly load data
├── Utility_2_data.csv       # 3 months of hourly load data
└── Utility_3_data.csv       # 3 months of hourly load data
```

## Forecasting Logic (Exact Implementation)

For each utility, the pipeline follows this exact sequence:

1. **Load CSV file** (`utility_name,timestamp,load` format)
2. **Convert timestamps** to datetime using `%m/%d/%Y %H:%M` format
3. **Sort chronologically** (ascending by timestamp)
4. **Remove duplicate timestamps** (keeps first occurrence)
5. **Split chronologically**: First 75% → training, Last 25% → testing (no shuffling)
6. **Extract last 72 hours** of training data for prompt context (reduced from 168 to fit model's context window)
7. **Build structured prompt** instructing the LLM to return exactly 24 numeric values
8. **Run GPT4All locally** (no downloads allowed at runtime, fully offline)
9. **Parse numeric values** from LLM text output using regex
10. **Compare predictions** with the first 24 rows of the test set
11. **Compute metrics**: MAE, MAPE, RMSE
12. **Save results**: `predictions.csv` and `metrics.json` under `outputs/<Utility_X>/`

## Installation and Setup

### Prerequisites

- Python 3.10 or newer
- pip (Python package manager)
- Docker Desktop (for Docker execution, optional)

### Local Installation (without Docker)

1. **Clone or navigate to the project directory**:

   ```bash
   cd D:\JandJassesment
   ```

2. **Create a virtual environment** (recommended):

   ```bash
   python -m venv .venv
   ```

3. **Activate the virtual environment**:

   - **Windows (PowerShell)**: `.venv\Scripts\Activate.ps1`
   - **Windows (Command Prompt)**: `.venv\Scripts\activate.bat`
   - **Linux/Mac**: `source .venv/bin/activate`

4. **Install dependencies**:

   ```bash
   pip install -r requirements.txt
   ```

5. **Download the LLM model** (if not already present):

   ```bash
   python download_model.py
   ```

   This downloads `orca-mini-3b-gguf2-q4_0.gguf` (~1.8 GB) to the `models/` directory.

6. **Verify data files** (optional):
   ```bash
   python check_data.py
   ```

### Running the Pipeline Locally

```bash
python pipeline.py
```

The script will:

- Load data for all three utilities
- Generate 24-hour forecasts for each
- Print metrics to the console
- Save results to `outputs/` directory

**Custom Model Path**: If your model is in a different location:

```bash
# Windows (PowerShell)
$env:GPT4ALL_MODEL_PATH="C:\path\to\model.gguf"
python pipeline.py

# Linux/Mac
export GPT4ALL_MODEL_PATH=/path/to/model.gguf
python pipeline.py
```

## Docker Execution (ARM64, Fully Offline)

### Building the Docker Image

The Dockerfile is configured for ARM64 architecture. Build with:

```bash
docker buildx build --platform linux/arm64 -t local-llm-forecast .
```

**What happens during build**:

- Downloads Python 3.10 slim base image (ARM64)
- Installs Python dependencies from `requirements.txt`
- Downloads GPT4All model (`orca-mini-3b-gguf2-q4_0.gguf`) to `/app/models`
- Copies all project files into `/app`

**Note**: The model download happens during build, so you need internet connectivity during the build step. Runtime execution is fully offline.

### Running the Container

**Basic execution** (outputs stay in container):

```bash
docker run --rm local-llm-forecast
```

**With volume mount** (outputs saved to your local machine):

```bash
# Windows (PowerShell)
docker run --rm -v ${PWD}/outputs:/app/outputs local-llm-forecast

# Linux/Mac
docker run --rm -v $(pwd)/outputs:/app/outputs local-llm-forecast
```

The container will:

- Process all three utility CSV files
- Generate forecasts using the local LLM
- Print metrics to console
- Save results to `/app/outputs` (or your mounted volume)

## Prompting Strategy

The prompt construction follows these principles:

1. **Context Window**: Last 48 hours (2 days) of training data provides sufficient context for daily patterns (reduced from 168 hours to fit within model's 2048 token context limit)
2. **Clear Instructions**: Explicitly tells the LLM to output exactly 24 numeric values
3. **Time Anchoring**: Specifies the forecast start time (last timestamp + 1 hour) to prevent temporal drift
4. **Format Constraints**: Instructs the model to provide values only (no text, timestamps, or explanations)
5. **Pattern Guidance**: Asks the model to consider seasonality, trends, and recent momentum

Example prompt structure:

```
You are an energy load forecaster. The last known load for Utility 1 was at 2022-07-29 23:00.
Predict the next 24 hourly electric loads (in MW).

Rules:
- Use ONLY the provided chronological history; no external data.
- Consider seasonality, trends, and recent momentum.
- Output exactly 24 numeric values in order starting at 2022-07-30 00:00, one per hour.
- Provide values only, separated by commas or newlines. Do not include words, timestamps, explanations, or numbering.

Recent history (48 hours, ending at 2022-07-29 23:00):
2022-07-23 00:00, 12345.67
2022-07-23 01:00, 11987.23
...

Forecast (return 24 numeric load values):
```

## Data Leakage Prevention

This project implements strict measures to prevent data leakage:

1. **Chronological Sorting**: Data is sorted by timestamp before any splitting
2. **Time-Based Split**: Train/test split is purely chronological (75/25), not random
3. **No Future Data in Training**: Only training data (first 75%) is used to build prompts
4. **Unseen Test Data**: Metrics are computed only on test data that was never seen during training
5. **No Shuffling**: Random shuffling is never applied, preserving temporal order

This ensures that the model cannot "cheat" by seeing future data during training.

## Evaluation Metrics

Three standard time series forecasting metrics are computed:

- **MAE (Mean Absolute Error)**: Average absolute difference between predicted and actual values

  - Formula: `MAE = mean(|actual - predicted|)`
  - Units: Same as load values (MW)
  - Lower is better

- **MAPE (Mean Absolute Percentage Error)**: Average percentage error relative to actual values

  - Formula: `MAPE = mean(|(actual - predicted) / actual|) * 100`
  - Units: Percentage (0-100+)
  - Lower is better
  - Useful for comparing errors across different scales

- **RMSE (Root Mean Squared Error)**: Square root of average squared differences
  - Formula: `RMSE = sqrt(mean((actual - predicted)^2))`
  - Units: Same as load values (MW)
  - Lower is better
  - Penalizes larger errors more than MAE

## Output Files

After running the pipeline, the `outputs/` directory contains:

### `outputs/Utility_1/predictions.csv`

```csv
timestamp,actual_load,predicted_load
2022-07-30 00:00,16607.33,16823.45
2022-07-30 01:00,16234.12,16456.78
...
```

### `outputs/Utility_1/metrics.json`

```json
{
  "MAE": 234.5678,
  "MAPE": 1.4567,
  "RMSE": 345.6789
}
```

Similar files are created for `Utility_2` and `Utility_3`.

## Assumptions and Limitations

### Data Format Assumptions

- CSV timestamps follow `%m/%d/%Y %H:%M` format (e.g., "05/01/2022 01:00")
- Load values are numeric (non-negative, typically)
- Each CSV contains exactly 3 months of hourly data
- No missing timestamps in the expected hourly sequence

### Model Assumptions

- The LLM model (`orca-mini-3b-gguf2-q4_0.gguf`) is available locally
- Model has sufficient capacity to understand temporal patterns
- Model output can be reliably parsed for numeric values

### System Assumptions

- Build-time internet is available to download the model (one-time)
- Runtime execution is fully offline (no internet required)
- Sufficient RAM to load the model (~2-4 GB recommended)
- ARM64 architecture for Docker builds (or use appropriate platform)

## Troubleshooting

### Model Not Found

**Error**: `FileNotFoundError: LLM model file not found`
**Solution**: Run `python download_model.py` to download the model, or set `GPT4ALL_MODEL_PATH` environment variable.

### Insufficient Test Data

**Error**: `Not enough test data for Utility X; need at least 24 hours`
**Solution**: Ensure each CSV file has at least 96 hours of data (24 hours for test + some for training).

### Docker Build Fails

**Error**: Build fails during model download
**Solution**: Check internet connectivity. The model download happens during build and requires internet access.

**Error**: `ERROR: Could not find a version that satisfies the requirement gpt4all==2.8.2`
**Solution**: The requirements.txt uses `gpt4all>=2.5.0` to allow pip to find a compatible version for ARM64. If this still fails, try removing the version constraint entirely: `gpt4all` in requirements.txt.

### Parsing Errors

**Error**: `Model returned X numeric values, expected 24`
**Solution**: The LLM may not have followed the prompt exactly. Try adjusting temperature or prompt wording.

## Extending the Project

### Using Different Models

1. Download a different `.gguf` model to `models/`
2. Update `DEFAULT_MODEL_PATH` in `pipeline.py` or set `GPT4ALL_MODEL_PATH`

### Adjusting History Window

Change `HISTORY_WINDOW` in `pipeline.py` (currently 48 hours, reduced from 168 to fit model's context window).

### Adding More Metrics

Extend `metrics.py` with additional evaluation functions (e.g., R², directional accuracy).

### Visualization

Add plotting functionality to visualize forecasts vs. actuals using matplotlib or plotly.

### API Wrapper

Wrap the pipeline in a FastAPI or Flask API for real-time forecasting requests.

## License and Attribution

This project is created for assessment purposes. GPT4All models are subject to their respective licenses. Please refer to GPT4All documentation for model licensing information.

## References

- [GPT4All Documentation](https://docs.gpt4all.io/)
- [Time Series Forecasting Best Practices](https://otexts.com/fpp3/)
- [Docker Multi-Platform Builds](https://docs.docker.com/build/building/multi-platform/)

## Support

For issues or questions:

1. Check `LEARNING_GUIDE.md` for detailed explanations
2. Review `RUN_GUIDE.md` for step-by-step execution instructions
3. Verify data files using `python check_data.py`
4. Check Docker logs: `docker logs <container_id>`
