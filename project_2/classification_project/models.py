"""Classifier definitions and hyperparameter grids."""

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC


def model_candidates(preprocessor):
    """Return classifiers and hyperparameters for grid search."""
    return [
        (
            "Logistic Regression",
            Pipeline(
                [
                    ("preprocessor", preprocessor),
                    (
                        "classifier",
                        LogisticRegression(max_iter=2000, random_state=42),
                    ),
                ]
            ),
            {"classifier__C": [0.1, 1.0, 10.0]},
        ),
        (
            "Support Vector Machine",
            Pipeline(
                [
                    ("preprocessor", preprocessor),
                    ("classifier", SVC(random_state=42)),
                ]
            ),
            {
                "classifier__C": [0.1, 1.0, 10.0],
                "classifier__kernel": ["linear", "rbf"],
            },
        ),
        (
            "K-Nearest Neighbors",
            Pipeline(
                [
                    ("preprocessor", preprocessor),
                    ("classifier", KNeighborsClassifier()),
                ]
            ),
            {"classifier__n_neighbors": [3, 5, 7]},
        ),
        (
            "Random Forest",
            Pipeline(
                [
                    ("preprocessor", preprocessor),
                    (
                        "classifier",
                        RandomForestClassifier(random_state=42, n_jobs=-1),
                    ),
                ]
            ),
            {
                "classifier__n_estimators": [100, 200],
                "classifier__max_depth": [None, 10],
            },
        ),
    ]
