import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from IPython.display import display
from sklearn.inspection import permutation_importance

def analyze_feature_importance(best_model, X_test, y_test, feature_columns, random_state=42):
    permutation_results = permutation_importance(
        best_model,
        X_test,
        y_test,
        scoring="f1_macro",
        n_repeats=10,
        random_state=random_state,
        n_jobs=-1
    )

    importance_df = pd.DataFrame({
        "feature": feature_columns,
        "importance": permutation_results.importances_mean
    })

    importance_df = importance_df.sort_values(
        "importance",
        ascending=False
    ).reset_index(drop=True)

    display(importance_df)

    plt.figure(figsize=(9, 6))

    sns.barplot(
        data=importance_df,
        x="importance",
        y="feature",
        color="steelblue"
    )

    plt.title("Permutation Feature Importance")
    plt.xlabel("Mean decrease in macro-F1")
    plt.ylabel("Feature")
    plt.tight_layout()
    plt.show()

    return importance_df
