import pickle
import threading
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
import psutil
from sklearn.base import clone
from sklearn.metrics import f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from threadpoolctl import threadpool_limits

from .evaluation import evaluate_model
from .stacking import create_stacking_model


@dataclass(frozen=True)
class PerformanceTarget:
    """Minimum validation scores required for a candidate to qualify."""

    accuracy: float = 0.97
    unstable_recall: float = 0.95
    macro_f1: float = 0.95

    def __post_init__(self):
        if any(not 0 <= value <= 1 for value in (self.accuracy, self.unstable_recall, self.macro_f1)):
            raise ValueError("Performance target values must be between 0 and 1.")


def select_cheapest_candidate(results, target=PerformanceTarget()):
    """Choose the qualifying candidate with the lowest measured CPU cost."""
    prefix = "validation_" if "validation_accuracy" in results else ""
    qualified = results[
        (results[f"{prefix}accuracy"] >= target.accuracy)
        & (results[f"{prefix}unstable_recall"] >= target.unstable_recall)
        & (results[f"{prefix}macro_f1"] >= target.macro_f1)
    ]
    if qualified.empty:
        return None
    return qualified.sort_values("total_compute_cpu_seconds").iloc[0]["model"]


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
            _, search_resources = measure(lambda: search.fit(X_train, y_train))
            (metrics, _, _), validation_resources = measure(
                lambda: evaluate_model(search.best_estimator_, X_validation, y_validation)
            )
            resources = {
                "wall_seconds": search_resources["wall_seconds"] + validation_resources["wall_seconds"],
                "cpu_seconds": search_resources["cpu_seconds"] + validation_resources["cpu_seconds"],
                "average_cpu_cores": (
                    search_resources["cpu_seconds"] + validation_resources["cpu_seconds"]
                ) / (search_resources["wall_seconds"] + validation_resources["wall_seconds"]),
                "peak_rss_mib": max(search_resources["peak_rss_mib"], validation_resources["peak_rss_mib"]),
            }
            searches[name] = search
            validation_rows.append({"model": name, "cv_macro_f1": search.best_score_, **metrics})
            search_rows.append({"model": name, "configurations": len(search.cv_results_["params"]),
                                "cv_fits": len(search.cv_results_["params"]) * cv.n_splits,
                                "best_params": str(search.best_params_), **resources})
    return searches, pd.DataFrame(validation_rows).sort_values("macro_f1", ascending=False).reset_index(drop=True), pd.DataFrame(search_rows)


def select_candidates(searches, validation, X_train, y_train, X_validation, y_validation, seed=42):
    names = validation.head(3)["model"].tolist()
    with threadpool_limits(limits=1):
        stack, stack_fit_resources = measure(
            lambda: create_stacking_model(names, searches, seed).fit(X_train, y_train)
        )
        (metrics, _, _), validation_resources = measure(
            lambda: evaluate_model(stack, X_validation, y_validation)
        )
        stack_resources = {
            "wall_seconds": stack_fit_resources["wall_seconds"] + validation_resources["wall_seconds"],
            "cpu_seconds": stack_fit_resources["cpu_seconds"] + validation_resources["cpu_seconds"],
            "peak_rss_mib": max(stack_fit_resources["peak_rss_mib"], validation_resources["peak_rss_mib"]),
        }
    combined = pd.concat([validation, pd.DataFrame([{"model": "stacked_ensemble", **metrics}])], ignore_index=True)
    combined = combined.sort_values("macro_f1", ascending=False).reset_index(drop=True)
    return names, combined, combined.iloc[0]["model"], stack_resources


def benchmark_final(searches, top_names, X_dev, y_dev, X_test, y_test, seed=42,
                    fit_repeats=3, latency_repeats=30, *, search_resources,
                    validation_results, target=PerformanceTarget(),
                    stack_validation_resources=None):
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

            _, inference = measure(lambda: model.predict_proba(X_test))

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
            search_cpu = 0.0
            if search_resources is not None:
                if name == "stacked_ensemble":
                    search_cpu = search_resources.loc[
                        search_resources["model"].isin(top_names), "cpu_seconds"
                    ].sum()
                    if stack_validation_resources is not None:
                        search_cpu += stack_validation_resources["cpu_seconds"]
                else:
                    search_cpu = search_resources.loc[
                        search_resources["model"] == name, "cpu_seconds"
                    ].sum()
            validation_metrics = {}
            if validation_results is not None:
                selected = validation_results.loc[validation_results["model"] == name]
                if not selected.empty:
                    validation_metrics = selected.iloc[0].to_dict()
            fit_cpu = np.median([r["cpu_seconds"] for r in measurements])
            total_cpu = search_cpu + fit_cpu + inference["cpu_seconds"]
            rows.append({"model": name, **metrics, **{
                             f"validation_{key}": validation_metrics[key]
                             for key in ("accuracy", "unstable_recall", "macro_f1")
                             if key in validation_metrics
                         },
                         "target_met": bool(
                             validation_metrics
                             and validation_metrics.get("accuracy", 0) >= target.accuracy
                             and validation_metrics.get("unstable_recall", 0) >= target.unstable_recall
                             and validation_metrics.get("macro_f1", 0) >= target.macro_f1
                         ),
                         "tuning_and_validation_cpu_seconds": search_cpu,
                         "final_fit_cpu_seconds": fit_cpu,
                         "inference_cpu_seconds_test_set": inference["cpu_seconds"],
                         "total_compute_cpu_seconds": total_cpu,
                         "total_compute_wall_seconds": (
                             (search_resources.loc[
                                 search_resources["model"].isin(top_names if name == "stacked_ensemble" else [name]),
                                 "wall_seconds"
                              ].sum() if search_resources is not None else 0.0)
                             + (stack_validation_resources["wall_seconds"]
                                if name == "stacked_ensemble" and stack_validation_resources is not None else 0.0)
                             + np.median([r["wall_seconds"] for r in measurements])
                             + inference["wall_seconds"]
                         ),
                         "fit_wall_median_s": np.median([r["wall_seconds"] for r in measurements]),
                         "fit_cpu_median_s": np.median([r["cpu_seconds"] for r in measurements]),
                         "fit_avg_cpu_cores_median": np.median([r["average_cpu_cores"] for r in measurements]),
                         "fit_peak_rss_max_mib": max(r["peak_rss_mib"] for r in measurements),
                         "single_ms_p10": single[0], "single_ms_median": single[1], "single_ms_p90": single[2],
                         "batch_1000_ms_p10": batch[0], "batch_1000_ms_median": batch[1], "batch_1000_ms_p90": batch[2],
                         "inference_peak_rss_mib": inference["peak_rss_mib"],
                         "pickle_size_kib": len(pickle.dumps(model, protocol=pickle.HIGHEST_PROTOCOL)) / 1024})
    return models, outputs, pd.DataFrame(rows).sort_values("total_compute_cpu_seconds").reset_index(drop=True), pd.DataFrame(fits)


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
