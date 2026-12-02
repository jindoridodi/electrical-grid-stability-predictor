import numpy as np
import pandas as pd
from IPython.display import display
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import StackingClassifier
from .evaluation import evaluate_model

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
        n_jobs=-1
    )


def select_model(search_results, validation_results, X_train, y_train, X_validation, y_validation, random_state=42):
    top_model_names = validation_results.head(3)["model"].tolist()

    print("Models used in the ensemble:")
    print(top_model_names)


    stacked_validation_model = create_stacking_model(
        top_model_names, search_results, random_state
    )

    stacked_validation_model.fit(
        X_train,
        y_train
    )

    stack_metrics, _, _ = evaluate_model(
        stacked_validation_model,
        X_validation,
        y_validation
    )

    validation_results_all = pd.concat(
        [
            validation_results,
            pd.DataFrame([{
                "model": "stacked_ensemble",
                "cv_macro_f1": np.nan,
                **stack_metrics
            }])
        ],
        ignore_index=True
    )

    validation_results_all = validation_results_all.sort_values(
        "macro_f1",
        ascending=False
    ).reset_index(drop=True)

    display(validation_results_all)

    best_model_name = validation_results_all.iloc[0]["model"]

    print(f"Selected model: {best_model_name}")

    return top_model_names, validation_results_all, best_model_name
