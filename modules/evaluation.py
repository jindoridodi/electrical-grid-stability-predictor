from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

def get_class_probability(model, X_data, class_value=1):
    probabilities = model.predict_proba(X_data)

    if hasattr(model, "classes_"):
        classes = list(model.classes_)
    else:
        classes = list(model[-1].classes_)

    class_index = classes.index(class_value)

    return probabilities[:, class_index]


def evaluate_model(model, X_data, y_data):
    predictions = model.predict(X_data)

    unstable_probability = get_class_probability(
        model,
        X_data,
        class_value=1
    )

    class_recalls = recall_score(
        y_data,
        predictions,
        labels=[0, 1],
        average=None,
        zero_division=0
    )

    metrics = {
        "accuracy": accuracy_score(y_data, predictions),
        "precision": precision_score(
            y_data,
            predictions,
            average="macro",
            zero_division=0
        ),
        "recall": recall_score(
            y_data,
            predictions,
            average="macro",
            zero_division=0
        ),
        "macro_f1": f1_score(
            y_data,
            predictions,
            average="macro",
            zero_division=0
        ),
        "stable_recall": class_recalls[0],
        "unstable_recall": class_recalls[1],
        "roc_auc": roc_auc_score(
            y_data,
            unstable_probability
        )
    }

    return metrics, predictions, unstable_probability