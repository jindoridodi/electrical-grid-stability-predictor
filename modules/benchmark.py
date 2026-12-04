import pickle
import threading
import time

import numpy as np
import pandas as pd
import psutil
from sklearn.base import clone
from sklearn.metrics import f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from threadpoolctl import threadpool_limits

from .evaluation import evaluate_model
from .stacking import create_stacking_model


def measure(operation, interval=0.02):
    """Measure wall time, process CPU time, average CPU cores, and peak RSS."""
    process = psutil.Process()
    peak = [process.memory_info().rss]
    stop = threading.Event()

    def monitor():
        while not stop.wait(interval):
            peak[0] = max(peak[0], process.memory_info().rss)

    wall_start, cpu_start = time.perf_counter(), time.process_time()
    worker = threading.Thread(target=monitor, daemon=True)
    worker.start()
    try:
        result = operation()
    finally:
        stop.set()
        worker.join()
    peak[0] = max(peak[0], process.memory_info().rss)
    wall_seconds = time.perf_counter() - wall_start
    cpu_seconds = time.process_time() - cpu_start
    return result, {
        "wall_seconds": wall_seconds,
        "cpu_seconds": cpu_seconds,
        "average_cpu_cores": cpu_seconds / wall_seconds if wall_seconds else 0.0,
        "peak_rss_mib": peak[0] / 2**20,
    }


def search_candidates(models, grids, X_train, y_train, X_validation, y_validation, seed=42):
    searches, search_rows, validation_rows = {}, [], []
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    with threadpool_limits(limits=1):
        for name, model in models.items():
            print(f"Searching {name}...", flush=True)
            search = GridSearchCV(model, grids[name], scoring="f1_macro", cv=cv,
                                  n_jobs=1, refit=True, error_score="raise")
            _, resources = measure(lambda: search.fit(X_train, y_train))
            metrics, _, _ = evaluate_model(search.best_estimator_, X_validation, y_validation)
            searches[name] = search
            validation_rows.append({"model": name, "cv_macro_f1": search.best_score_, **metrics})
            search_rows.append({"model": name, "configurations": len(search.cv_results_["params"]),
                                "cv_fits": len(search.cv_results_["params"]) * cv.n_splits,
                                "best_params": str(search.best_params_), **resources})
    return searches, pd.DataFrame(validation_rows).sort_values("macro_f1", ascending=False).reset_index(drop=True), pd.DataFrame(search_rows)


def select_candidates(searches, validation, X_train, y_train, X_validation, y_validation, seed=42):
    names = validation.head(3)["model"].tolist()
    with threadpool_limits(limits=1):
        stack, stack_resources = measure(lambda: create_stacking_model(names, searches, seed).fit(X_train, y_train))
        metrics, _, _ = evaluate_model(stack, X_validation, y_validation)
    combined = pd.concat([validation, pd.DataFrame([{"model": "stacked_ensemble", **metrics}])], ignore_index=True)
    combined = combined.sort_values("macro_f1", ascending=False).reset_index(drop=True)
    return names, combined, combined.iloc[0]["model"], stack_resources


def benchmark_final(searches, top_names, X_dev, y_dev, X_test, y_test, seed=42,
                    fit_repeats=3, latency_repeats=30):
    estimators = {name: search.best_estimator_ for name, search in searches.items()}
    estimators["stacked_ensemble"] = create_stacking_model(top_names, searches, seed)
    models, outputs, rows, fits = {}, {}, [], []
    with threadpool_limits(limits=1):
        for name, estimator in estimators.items():
            print(f"Benchmarking {name}...", flush=True)
            measurements = []
            for repeat in range(fit_repeats):
                model = clone(estimator)
                _, fit = measure(lambda: model.fit(X_dev, y_dev))
                measurements.append(fit)
                fits.append({"model": name, "repeat": repeat, **fit})
            metrics, predictions, probabilities = evaluate_model(model, X_test, y_test)
            models[name] = model
            outputs[name] = {"predictions": predictions, "probabilities": probabilities}

            def latency(batch):
                model.predict_proba(batch)
                samples = []
                for _ in range(latency_repeats):
                    start = time.perf_counter()
                    model.predict_proba(batch)
                    samples.append((time.perf_counter() - start) * 1000)
                return np.percentile(samples, [10, 50, 90])

            single = latency(X_test.iloc[:1])
            batch = latency(X_test.iloc[:1000])
            rows.append({"model": name, **metrics,
                         "fit_wall_median_s": np.median([r["wall_seconds"] for r in measurements]),
                         "fit_cpu_median_s": np.median([r["cpu_seconds"] for r in measurements]),
                         "fit_avg_cpu_cores_median": np.median([r["average_cpu_cores"] for r in measurements]),
                         "fit_peak_rss_max_mib": max(r["peak_rss_mib"] for r in measurements),
                         "single_ms_p10": single[0], "single_ms_median": single[1], "single_ms_p90": single[2],
                         "batch_1000_ms_p10": batch[0], "batch_1000_ms_median": batch[1], "batch_1000_ms_p90": batch[2],
                         "pickle_size_kib": len(pickle.dumps(model, protocol=pickle.HIGHEST_PROTOCOL)) / 1024})
    return models, outputs, pd.DataFrame(rows).sort_values("macro_f1", ascending=False).reset_index(drop=True), pd.DataFrame(fits)


def paired_bootstrap(outputs, y_test, baseline="stacked_ensemble", seed=42, repeats=2000):
    truth = np.asarray(y_test)
    reference = outputs[baseline]["predictions"]
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(truth), size=(repeats, len(truth)))
    score = lambda y, p: f1_score(y, p, labels=[0, 1], average="macro", zero_division=0)
    rows = []
    for name, output in outputs.items():
        pred = output["predictions"]
        diffs = [score(truth[i], pred[i]) - score(truth[i], reference[i]) for i in indices]
        rows.append({"model": name, "macro_f1_difference": score(truth, pred) - score(truth, reference),
                     "ci_2_5": np.percentile(diffs, 2.5), "ci_97_5": np.percentile(diffs, 97.5)})
    return pd.DataFrame(rows).sort_values("macro_f1_difference", ascending=False).reset_index(drop=True)
