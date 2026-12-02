import pandas as pd
from IPython.display import display
from sklearn.model_selection import train_test_split

def split_data(X, y, random_state=42):
    # 60% training, 20% validation, 20% testing
    X_dev, X_test, y_dev, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        stratify=y,
        random_state=random_state
    )

    X_train, X_validation, y_train, y_validation = train_test_split(
        X_dev,
        y_dev,
        test_size=0.25,
        stratify=y_dev,
        random_state=random_state
    )

    split_summary = pd.DataFrame({
        "dataset": ["Training", "Validation", "Testing"],
        "rows": [
            len(X_train),
            len(X_validation),
            len(X_test)
        ],
        "percentage": [
            len(X_train) / len(X) * 100,
            len(X_validation) / len(X) * 100,
            len(X_test) / len(X) * 100
        ]
    })

    display(split_summary)

    return X_dev, X_test, y_dev, y_test, X_train, X_validation, y_train, y_validation
