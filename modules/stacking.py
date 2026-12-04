from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import StackingClassifier

def create_stacking_model(model_names, search_results, random_state=42):
    estimators = [
        (
            model_name,
            clone(search_results[model_name].best_estimator_)
        )
        for model_name in model_names
    ]

    return StackingClassifier(
        estimators=estimators,
        final_estimator=LogisticRegression(
            max_iter=2000,
            random_state=random_state
        ),
        cv=5,
        stack_method="predict_proba",
        passthrough=False,
        n_jobs=1
    )
