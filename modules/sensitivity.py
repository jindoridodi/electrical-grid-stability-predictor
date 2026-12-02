import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from IPython.display import display
from sklearn.metrics import accuracy_score, f1_score
from .evaluation import get_class_probability

def analyze_sensitivity(best_model, X_test, y_test, X_dev, feature_columns):
    base_unstable_probability = get_class_probability(
        best_model,
        X_test,
        class_value=1
    )

    base_stable_probability = 1 - base_unstable_probability
    base_predictions = best_model.predict(X_test)

    feature_minimums = X_dev[feature_columns].min()
    feature_maximums = X_dev[feature_columns].max()

    sensitivity_rows = []

    for feature in feature_columns:

        feature_range = (
            feature_maximums[feature] -
            feature_minimums[feature]
        )

        change_amount = 0.01 * feature_range

        for direction, direction_name in [
            (1, "increase"),
            (-1, "decrease")
        ]:

            changed_X = X_test.copy()

            changed_X[feature] = np.clip(
                changed_X[feature] + direction * change_amount,
                feature_minimums[feature],
                feature_maximums[feature]
            )

            changed_predictions = best_model.predict(
                changed_X
            )

            changed_unstable_probability = get_class_probability(
                best_model,
                changed_X,
                class_value=1
            )

            changed_stable_probability = (
                1 - changed_unstable_probability
            )

            sensitivity_rows.append({
                "feature": feature,
                "direction": direction_name,
                "mean_probability_change": np.mean(
                    np.abs(
                        changed_stable_probability -
                        base_stable_probability
                    )
                ),
                "prediction_flip_rate": np.mean(
                    changed_predictions != base_predictions
                ),
                "accuracy_after_change": accuracy_score(
                    y_test,
                    changed_predictions
                ),
                "macro_f1_after_change": f1_score(
                    y_test,
                    changed_predictions,
                    average="macro",
                    zero_division=0
                )
            })


    sensitivity_results = pd.DataFrame(sensitivity_rows)

    sensitivity_summary = (
        sensitivity_results
        .groupby("feature", as_index=False)
        .agg({
            "mean_probability_change": "mean",
            "prediction_flip_rate": "mean"
        })
        .sort_values(
            "mean_probability_change",
            ascending=False
        )
    )

    display(sensitivity_results)
    display(sensitivity_summary)

    plt.figure(figsize=(9, 6))

    sns.barplot(
        data=sensitivity_summary,
        x="mean_probability_change",
        y="feature",
        color="darkorange"
    )

    plt.title("Sensitivity to Small Input Changes")
    plt.xlabel("Mean change in predicted stable probability")
    plt.ylabel("Feature")
    plt.tight_layout()
    plt.show()

    return sensitivity_results, sensitivity_summary
