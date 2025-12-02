"""
Helper script to check and validate utility data files.

This script provides a quick sanity check on the CSV data files,
displaying basic statistics and validating file structure.
Can be run from the project root or scripts directory.
"""

from pathlib import Path

import pandas as pd


# Data files relative to project root
DATA_FILES = {
    "Utility 1": Path("Utility_1_data.csv"),
    "Utility 2": Path("Utility_2_data.csv"),
    "Utility 3": Path("Utility_3_data.csv"),
}


def main() -> None:
    """
    Check all utility data files and print summary statistics.
    
    For each CSV file, displays:
    - File path
    - Number of rows
    - Time range (start and end timestamps)
    - Load statistics (min, mean, max)
    """
    # Determine project root: if running from scripts/, go up one level
    script_dir = Path(__file__).parent
    if script_dir.name == "scripts":
        project_root = script_dir.parent
    else:
        project_root = Path.cwd()
    
    for name, path in DATA_FILES.items():
        # Resolve path relative to project root
        resolved = (project_root / path).resolve()
        
        if not resolved.exists():
            print(f"\n{name}")
            print(f"  [ERROR] File not found: {resolved}")
            continue
        
        try:
            df = pd.read_csv(resolved)
            df["timestamp"] = pd.to_datetime(df["timestamp"], format="%m/%d/%Y %H:%M")
            
            print(f"\n{name}")
            print(f"  path: {resolved}")
            print(f"  rows: {len(df)}")
            print(f"  start: {df['timestamp'].min()}")
            print(f"  end:   {df['timestamp'].max()}")
            print(f"  load stats (min/mean/max): {df['load'].min():.2f} / {df['load'].mean():.2f} / {df['load'].max():.2f}")
        except Exception as e:
            print(f"\n{name}")
            print(f"  [ERROR] Failed to read file: {e}")


if __name__ == "__main__":
    main()

