"""Classification project package."""

from .data import load_dataset
from .pipeline import train_and_evaluate

__all__ = ["load_dataset", "train_and_evaluate"]
