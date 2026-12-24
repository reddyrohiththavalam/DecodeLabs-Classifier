"""Model evaluation and reporting."""

import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


def print_feature_importance(best_estimator):
    """Print feature importances for tree-based best models."""
    classifier = best_estimator.named_steps["classifier"]
    if not hasattr(classifier, "feature_importances_"):
        return

    feature_names = best_estimator.named_steps[
        "preprocessor"
    ].get_feature_names_out()
    importances = pd.Series(
        classifier.feature_importances_, index=feature_names
    ).sort_values(ascending=False)
    print("\nTop feature importances:")
    print(importances.head(10).to_string())


def print_evaluation(best_name, best_estimator, target_test, predictions):
    """Print held-out test metrics and feature importance."""
    print(f"\nBest model: {best_name}")
    print("Held-out test accuracy:", round(accuracy_score(target_test, predictions), 4))
    print("Confusion Matrix:\n", confusion_matrix(target_test, predictions))
    print(classification_report(target_test, predictions))
    print_feature_importance(best_estimator)
