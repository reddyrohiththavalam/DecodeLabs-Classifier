"""Dataset loading and summary utilities."""

from pathlib import Path

import pandas as pd
from sklearn.datasets import load_iris


PROJECT_DIR = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = PROJECT_DIR.parent
CSV_DATASET = PROJECT_DIR / "dataset.csv"
EXCEL_DATASET = REPOSITORY_ROOT / "Dataset for Data Analytics.xlsx"


def load_dataset():
    """Load a local classification dataset, or fall back to Iris."""
    if CSV_DATASET.exists():
        dataframe = pd.read_csv(CSV_DATASET)
        target_column = dataframe.columns[-1]
        features = dataframe.drop(columns=[target_column])
        target = dataframe[target_column]
        source = CSV_DATASET.name
    elif EXCEL_DATASET.exists():
        dataframe = pd.read_excel(EXCEL_DATASET)
        target_column = "OrderStatus"
        irrelevant_columns = [
            "OrderID",
            "CustomerID",
            "Date",
            "ShippingAddress",
            "TrackingNumber",
        ]
        features = dataframe.drop(
            columns=[target_column] + irrelevant_columns, errors="ignore"
        )
        target = dataframe[target_column]
        source = EXCEL_DATASET.name
    else:
        iris = load_iris(as_frame=True)
        features = iris.data
        target = iris.target
        source = "scikit-learn Iris"

    if target.nunique() < 2:
        raise ValueError("The target column must contain at least two classes.")

    return features, target, source


def show_dataset_summary(features, target, source):
    """Display the dataset overview before training."""
    print(f"\nDataset source: {source}")
    print("Dataset shape:", features.shape)
    print("Feature columns:", ", ".join(features.columns))
    print("Target classes:", target.nunique())
    print("Class distribution:")
    print(target.value_counts().sort_index())
