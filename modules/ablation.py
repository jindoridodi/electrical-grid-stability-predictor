import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from IPython.display import display
from sklearn.base import clone
from .evaluation import evaluate_model

def analyze_ablation(search_results, final_models, X_test, y_test, X_dev, y_dev, feature_columns):
    feature_groups = {
        "reaction_time": [
            "tau1", "tau2", "tau3", "tau4"
        ],
        "power_consumption": [
            "p2", "p3", "p4"
        ],
        "price_elasticity": [
            "g1", "g2", "g3", "g4"
        ]
    }

    ablation_rows = []

    metrics_to_keep = [
        "accuracy",
        "macro_f1",
        "stable_recall",
        "unstable_recall"
    ]

    for model_name in search_results:

        baseline_metrics, _, _ = evaluate_model(
            final_models[model_name],
            X_test,
            y_test
        )

        ablation_rows.append({
            "model": model_name,
            "removed_group": "none",
            **{
                metric: baseline_metrics[metric]
                for metric in metrics_to_keep
            }
        })

        for group_name, removed_features in feature_groups.items():

            remaining_features = [
                feature for feature in feature_columns
                if feature not in removed_features
            ]

            ablated_model = clone(
                search_results[model_name].best_estimator_
            )

            ablated_model.fit(
                X_dev[remaining_features],
                y_dev
            )

            metrics, _, _ = evaluate_model(
                ablated_model,
                X_test[remaining_features],
                y_test
            )

            ablation_rows.append({
                "model": model_name,
                "removed_group": group_name,
                **{
                    metric: metrics[metric]
                    for metric in metrics_to_keep
                }
            })


    ablation_results = pd.DataFrame(ablation_rows)

    baseline_f1 = (
        ablation_results[
            ablation_results["removed_group"] == "none"
        ]
        .set_index("model")["macro_f1"]
    )

    ablation_results["macro_f1_drop"] = (
        ablation_results["model"].map(baseline_f1) -
        ablation_results["macro_f1"]
    )

    display(ablation_results)

    plot_data = ablation_results[
        ablation_results["removed_group"] != "none"
    ]

    plt.figure(figsize=(11, 6))

    sns.barplot(
        data=plot_data,
        x="removed_group",
        y="macro_f1_drop",
        hue="model"
    )

    plt.axhline(0, color="black", linewidth=1)
    plt.title("Macro-F1 Drop After Removing Feature Groups")
    plt.ylabel("Macro-F1 decrease")
    plt.xlabel("Removed group")
    plt.tight_layout()
    plt.show()

    return ablation_results
