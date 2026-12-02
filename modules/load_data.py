import pandas as pd
from IPython.display import display
from ucimlrepo import fetch_ucirepo

def load_data():
    dataset = fetch_ucirepo(id=471)

    df = pd.concat(
        [
            dataset.data.features.reset_index(drop=True),
            dataset.data.targets.reset_index(drop=True)
        ],
        axis=1
    )

    df.columns = df.columns.str.strip()

    print(f"Rows: {df.shape[0]:,}")
    print(f"Columns: {df.shape[1]}")

    display(df.head())

    return df
