import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import ConfusionMatrixDisplay

def plot_results(y_test, test_outputs, best_model_name, test_results):
    ConfusionMatrixDisplay.from_predictions(
        y_test,
        test_outputs[best_model_name]["predictions"],
        display_labels=["stable", "unstable"],
        cmap="Blues"
    )

    plt.title(
        f"Confusion Matrix: "
        f"{best_model_name.replace('_', ' ').title()}"
    )

    plt.show()


    comparison_data = test_results.melt(
        id_vars="model",
        value_vars=[
            "accuracy",
            "precision",
            "recall",
            "macro_f1",
            "roc_auc"
        ],
        var_name="metric",
        value_name="score"
    )

    plt.figure(figsize=(12, 6))

    sns.barplot(
        data=comparison_data,
        x="model",
        y="score",
        hue="metric"
    )

    plt.ylim(0, 1)
    plt.xticks(rotation=25)
    plt.title("Model Performance on the Test Set")
    plt.tight_layout()
    plt.show()
