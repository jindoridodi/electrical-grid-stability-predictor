import pandas as pd
from IPython.display import display

def prepare_data(df):
    feature_columns = [
        "tau1", "tau2", "tau3", "tau4",
        "p2", "p3", "p4",
        "g1", "g2", "g3", "g4"
    ]

    target_column = "stabf"

    required_columns = feature_columns + [target_column]

    missing_columns = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(f"Missing columns: {missing_columns}")

    if df[required_columns].isna().any().any():
        raise ValueError("Missing values were found.")

    # p1 and stab are excluded
    X = df[feature_columns].apply(pd.to_numeric, errors="raise")

    label_mapping = {
        "stable": 0,
        "unstable": 1
    }

    target_text = (
        df[target_column]
        .astype(str)
        .str.lower()
        .str.strip()
    )

    unknown_labels = set(target_text.unique()) - set(label_mapping)

    if unknown_labels:
        raise ValueError(f"Unexpected labels: {unknown_labels}")

    y = target_text.map(label_mapping)

    print("Features used:")
    print(feature_columns)

    print("\nFeatures excluded:")
    print(["p1", "stab"])

    print("\nClass distribution:")
    display(
        pd.DataFrame({
            "class": ["stable", "unstable"],
            "count": [(y == 0).sum(), (y == 1).sum()]
        })
    )

    return X, y, feature_columns
