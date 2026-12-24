"""Command-line interface for the classification project."""

from .data import load_dataset, show_dataset_summary
from .pipeline import train_and_evaluate


def main():
    """Run the complete classification workflow."""
    features, target, source = load_dataset()
    show_dataset_summary(features, target, source)
    train_and_evaluate(features, target)
