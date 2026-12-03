from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.base import clone
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

def build_models(random_state=42):
    models = {
        "logistic_regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(
                max_iter=2000,
                random_state=random_state
            ))
        ]),

        "decision_tree": Pipeline([
            ("model", DecisionTreeClassifier(
                random_state=random_state
            ))
        ]),

        "random_forest": Pipeline([
            ("model", RandomForestClassifier(
                random_state=random_state,
                n_jobs=1
            ))
        ]),

        "gradient_boosting": Pipeline([
            ("model", GradientBoostingClassifier(
                random_state=random_state
            ))
        ]),

        "mlp_neural_network": Pipeline([
            ("scaler", StandardScaler()),
            ("model", MLPClassifier(
                hidden_layer_sizes=(64,),
                activation="relu",
                solver="adam",
                alpha=0.0001,
                batch_size=64,
                learning_rate_init=0.001,
                max_iter=300,
                early_stopping=True,
                validation_fraction=0.10,
                n_iter_no_change=15,
                random_state=random_state
            ))
        ])
    }

    parameter_grids = {
        "logistic_regression": {
            "model__C": [0.1, 1, 10],
            "model__class_weight": [None, "balanced"]
        },

        "decision_tree": {
            "model__max_depth": [None, 5, 10],
            "model__min_samples_leaf": [1, 2]
        },

        "random_forest": {
            "model__n_estimators": [100],
            "model__max_depth": [None, 10],
            "model__min_samples_leaf": [1, 2]
        },

        "gradient_boosting": {
            "model__n_estimators": [100],
            "model__learning_rate": [0.05, 0.1],
            "model__max_depth": [2, 3]
        },

        "mlp_neural_network": {
            "model__hidden_layer_sizes": [
                (32,),
                (64,),
                (64, 32)
            ],
            "model__alpha": [
                0.0001,
                0.001
            ]
        }
    }

    models.update({
        "svm_rbf": Pipeline([("scaler", StandardScaler()), ("model", SVC(probability=True, random_state=random_state))]),
        "knn": Pipeline([("scaler", StandardScaler()), ("model", KNeighborsClassifier(n_jobs=1))]),
        "gaussian_naive_bayes": Pipeline([("model", GaussianNB())]),
        "small_mlp": clone(models["mlp_neural_network"]),
    })
    parameter_grids.update({
        "svm_rbf": {"model__C": [1, 10], "model__gamma": ["scale", 0.1]},
        "knn": {"model__n_neighbors": [5, 15], "model__weights": ["uniform", "distance"]},
        "gaussian_naive_bayes": {"model__var_smoothing": [1e-9, 1e-6]},
        "small_mlp": {"model__hidden_layer_sizes": [(8,), (16,)], "model__alpha": [0.0001, 0.001]},
    })
    return models, parameter_grids
