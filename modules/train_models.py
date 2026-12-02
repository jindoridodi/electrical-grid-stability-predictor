import pandas as pd
from IPython.display import display
from sklearn.model_selection import GridSearchCV
from .evaluation import evaluate_model

def train_models(models, parameter_grids, X_train, y_train, X_validation, y_validation):
    search_results = {}
    validation_rows = []

    for model_name in models:

        print(f"Training {model_name}...")

        search = GridSearchCV(
            estimator=models[model_name],
            param_grid=parameter_grids[model_name],
            scoring="f1_macro",
            cv=5,
            n_jobs=-1,
            refit=True
        )

        search.fit(X_train, y_train)

        search_results[model_name] = search

        validation_metrics, _, _ = evaluate_model(
            search.best_estimator_,
            X_validation,
            y_validation
        )

        validation_rows.append({
            "model": model_name,
            "cv_macro_f1": search.best_score_,
            **validation_metrics
        })

    validation_results = pd.DataFrame(validation_rows)

    validation_results = validation_results.sort_values(
        "macro_f1",
        ascending=False
    ).reset_index(drop=True)

    display(validation_results)

    print("Best parameters:")

    for model_name, search in search_results.items():
        print(f"\n{model_name}:")
        print(search.best_params_)

    return search_results, validation_results
