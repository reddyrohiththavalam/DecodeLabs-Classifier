"""Training and evaluation orchestration."""

from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split

from .evaluation import print_evaluation
from .models import model_candidates
from .preprocessing import make_preprocessor


def train_and_evaluate(features, target):
    """Tune multiple models and evaluate the best one on held-out data."""
    minimum_class_count = target.value_counts().min()
    if minimum_class_count < 2:
        raise ValueError("Each target class needs at least two rows.")

    features_train, features_test, target_train, target_test = train_test_split(
        features,
        target,
        test_size=0.2,
        random_state=42,
        stratify=target,
    )

    cv_folds = min(5, minimum_class_count)
    cross_validation = StratifiedKFold(
        n_splits=cv_folds, shuffle=True, random_state=42
    )
    preprocessor = make_preprocessor(features)
    search_results = []

    print(f"\nRunning {cv_folds}-fold cross-validation...")
    for name, model, parameter_grid in model_candidates(preprocessor):
        search = GridSearchCV(
            model,
            parameter_grid,
            cv=cross_validation,
            scoring="accuracy",
            n_jobs=-1,
            refit=True,
        )
        search.fit(features_train, target_train)
        search_results.append(
            {
                "name": name,
                "score": search.best_score_,
                "parameters": search.best_params_,
                "search": search,
            }
        )

    search_results.sort(key=lambda result: result["score"], reverse=True)
    print("\nCross-validation rankings:")
    for rank, result in enumerate(search_results, start=1):
        print(
            f"{rank}. {result['name']}: "
            f"{result['score']:.4f} - {result['parameters']}"
        )

    best_result = search_results[0]
    best_estimator = best_result["search"].best_estimator_
    predictions = best_estimator.predict(features_test)
    print_evaluation(
        best_result["name"], best_estimator, target_test, predictions
    )
