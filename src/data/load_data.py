import pandas as pd
from pathlib import Path


def load_raw_data(filepath: str) -> pd.DataFrame:
    """Load raw Telco churn dataset."""
    df = pd.read_csv(filepath)
    return df


def save_processed_data(df: pd.DataFrame, filepath: str) -> None:
    """Save processed data to CSV."""
    Path(filepath).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(filepath, index=False)
