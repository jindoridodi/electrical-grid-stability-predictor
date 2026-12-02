import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from IPython.display import display
from .evaluation import get_class_probability

def analyze_demand_redistribution(best_model, X_test, X_dev):
    power_columns = ["p2", "p3", "p4"]

    balanced_X = X_test.copy()

    row_average_power = balanced_X[power_columns].mean(axis=1)

    for column in power_columns:

        balanced_X[column] = np.clip(
            row_average_power,
            X_dev[column].min(),
            X_dev[column].max()
        )


    original_stable_probability = 1 - get_class_probability(
        best_model,
        X_test,
        class_value=1
    )

    balanced_stable_probability = 1 - get_class_probability(
        best_model,
        balanced_X,
        class_value=1
    )

    redistribution_comparison = pd.DataFrame({
        "original_stable_probability": original_stable_probability,
        "balanced_stable_probability": balanced_stable_probability
    })

    redistribution_comparison["probability_change"] = (
        redistribution_comparison[
            "balanced_stable_probability"
        ] -
        redistribution_comparison[
            "original_stable_probability"
        ]
    )

    redistribution_summary = pd.DataFrame({
        "configuration": [
            "Original demand",
            "Balanced consumer demand"
        ],
        "mean_stable_probability": [
            original_stable_probability.mean(),
            balanced_stable_probability.mean()
        ],
        "median_stable_probability": [
            np.median(original_stable_probability),
            np.median(balanced_stable_probability)
        ]
    })

    display(redistribution_summary)

    percent_higher = 100 * np.mean(
        balanced_stable_probability >
        original_stable_probability
    )

    print(
        f"Balanced demand produced a higher predicted "
        f"stability probability in {percent_higher:.2f}% of cases."
    )

    plt.figure(figsize=(9, 5))

    sns.histplot(
        redistribution_comparison["probability_change"],
        bins=30,
        kde=True,
        color="seagreen"
    )

    plt.axvline(0, color="black", linestyle="--")
    plt.title("Change in Predicted Stability Probability")
    plt.xlabel("Balanced probability minus original probability")
    plt.ylabel("Number of cases")
    plt.tight_layout()
    plt.show()

    return redistribution_comparison, redistribution_summary
