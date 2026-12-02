import pandas as pd
from IPython.display import display
from sklearn.base import clone
from .evaluation import evaluate_model
from .stacking import create_stacking_model

def evaluate_final_models(search_results, top_model_names, X_dev, y_dev, X_test, y_test, validation_results_all, best_model_name, random_state=42):
    final_models = {}

    for model_name, search in search_results.items():

        final_model = clone(search.best_estimator_)

        final_model.fit(
            X_dev,
            y_dev
        )

        final_models[model_name] = final_model


    final_stacked_model = create_stacking_model(
        top_model_names, search_results, random_state
    )

    final_stacked_model.fit(
        X_dev,
        y_dev
    )

    final_models["stacked_ensemble"] = final_stacked_model


    test_rows = []
    test_outputs = {}

    for model_name, model in final_models.items():

        metrics, predictions, probabilities = evaluate_model(
            model,
            X_test,
            y_test
        )

        test_rows.append({
            "model": model_name,
            **metrics
        })

        test_outputs[model_name] = {
            "predictions": predictions,
            "probabilities": probabilities
        }


    test_results = pd.DataFrame(test_rows)

    validation_lookup = validation_results_all.set_index(
        "model"
    )["macro_f1"].to_dict()

    test_results["validation_macro_f1"] = test_results[
        "model"
    ].map(validation_lookup)

    test_results = test_results.sort_values(
        "macro_f1",
        ascending=False
    ).reset_index(drop=True)

    display(test_results)

    selected_metrics = test_results.set_index(
        "model"
    ).loc[best_model_name]

    success_check = pd.DataFrame({
        "criterion": [
            "Accuracy",
            "Macro-F1",
            "Stable recall",
            "Unstable recall"
        ],
        "observed": [
            selected_metrics["accuracy"],
            selected_metrics["macro_f1"],
            selected_metrics["stable_recall"],
            selected_metrics["unstable_recall"]
        ],
        "target": [
            0.92,
            0.92,
            0.90,
            0.90
        ],
        "met": [
            selected_metrics["accuracy"] >= 0.92,
            selected_metrics["macro_f1"] >= 0.92,
            selected_metrics["stable_recall"] >= 0.90,
            selected_metrics["unstable_recall"] >= 0.90
        ]
    })

    display(success_check)

    best_model = final_models[best_model_name]

    return final_models, test_results, test_outputs, best_model
