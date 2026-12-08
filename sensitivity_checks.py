"""Check decoding across presentation controls, refits and time windows."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import SplineTransformer

from ai_faces_study.analysis import auc_rank, load_data, make_folds
from ai_faces_study.inference import conditional_bootstrap, holm, permutation_distribution
from ai_faces_study.io import digest_file, load_config, save_json
from ai_faces_study.models import linear_scores, nuisance_residuals
from ai_faces_study.raw import STIM_CODES

LINEAR = "linear_adjusted"
EXPANDED = "nonlinear_adjusted"
ORDER = "nonlinear_order_history"
ORDER_LOGISTIC = "nonlinear_order_history_logistic"
EEG_LOGISTIC = "nonlinear_order_history_plus_adjusted_eeg_logistic"
WINDOWS = [f"{start}-{start + 40} ms" for start in range(0, 600, 40)]


def analysis_parser(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("features_run", type=Path, help="Output directory from the prepare and analyze stages")
    parser.add_argument("output", type=Path, help="Path for the results JSON")
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("study.json"))
    parser.add_argument("--montage", type=int, choices=(16, 32), default=32)
    return parser


def read_features(run):
    manifest = json.loads((run / "feature_manifest.json").read_text())
    files = sorted((run / "features").glob("S*.npz"))
    current = {path.relative_to(run).as_posix(): digest_file(path) for path in files}
    if current != manifest:
        raise ValueError("Prepared features differ from the analysis manifest")
    data, meta, names = load_data(run)
    canonical = json.loads((run / "canonical_sequences.json").read_text())
    return data, meta, names, canonical


def previous_events(meta, canonical):
    lags = []
    for trial in meta.itertuples(index=False):
        events = canonical[str(trial.sequence)]
        position = trial.position
        if events[position] != trial.event_code:
            raise ValueError("Trial code differs from its logged sequence")
        lags.append([events[position - lag] if position >= lag else 0 for lag in (1, 2)])
    return np.asarray(lags)


def scalp_features(data, names, config, montage):
    key = "primary_montage" if montage == 16 else "comparison_montage"
    channels = [names.index(name) for name in config[key]]
    return data["eeg"][:, channels, :]


def held_out_scores(meta, config, eeg, eog, order, lags, check=None):
    """Fit each model on the training trials of its crossed fold."""
    labels = meta.y.to_numpy()
    eyes = eog.reshape(len(meta), -1)
    linear_design = np.column_stack((order, eyes))
    history = (lags[..., None] == STIM_CODES).reshape(len(meta), -1).astype(float)
    scores = {}
    for fold in make_folds(meta, config):
        train, test = np.asarray(fold.train), np.asarray(fold.test)
        eeg_train, eeg_test = eeg[train], eeg[test]
        features = {LINEAR: nuisance_residuals(eeg_train, eeg_test, linear_design[train], linear_design[test])}
        if check:
            spline = SplineTransformer(n_knots=5, degree=3, knots="uniform", include_bias=False).fit(order[train])
            order_train, order_test = (np.column_stack((order[idx], spline.transform(order[idx]), history[idx]))
                                       for idx in (train, test))
            features[ORDER] = order_train, order_test
            features[EXPANDED] = nuisance_residuals(eeg_train, eeg_test,
                                                   np.column_stack((order_train, eyes[train])),
                                                   np.column_stack((order_test, eyes[test])))
        if check == "matching":
            features["unadjusted"] = eeg_train, eeg_test
            features["linear_order"] = order[train], order[test]
        if check == "sensitivity":
            adj_train, adj_test = features[EXPANDED]
            features[ORDER_LOGISTIC] = order_train, order_test
            features[EEG_LOGISTIC] = (np.column_stack((order_train, adj_train.reshape(len(train), -1))),
                                      np.column_stack((order_test, adj_test.reshape(len(test), -1))))
            for i, window in enumerate(WINDOWS):
                design = np.column_stack((order, eog[:, :, i]))
                features[window] = nuisance_residuals(eeg_train[:, :, i], eeg_test[:, :, i],
                                                       design[train], design[test])
        for name, (fit, held) in features.items():
            learner = "logistic" if name in (ORDER_LOGISTIC, EEG_LOGISTIC) else "dlda"
            if name not in scores:
                scores[name] = np.full(len(meta), np.nan)
            scores[name][test] = linear_scores(fit, labels[train], held, learner, config)
    return scores


def cell_scores(scores, labels, cells, shape):
    metrics = []
    for idx in cells:
        y, values = labels[idx], scores[idx]
        auc = auc_rank(y, values)
        accuracy = .5 * ((values[y] >= 0).mean() + (values[~y] < 0).mean())
        metrics.append((auc, accuracy))
    return np.asarray(metrics).reshape(*shape, 2)


def bootstrap_indices(random, shape):
    n_people, n_sequences = shape
    return (random.integers(n_people, size=(10000, n_people)),
            random.integers(n_sequences, size=(10000, n_sequences)))


def interval(values, sample, weights=None):
    people, sequences = sample
    indices = people[:, :, None], sequences[:, None, :]
    if weights is None and np.isfinite(values).all():
        estimate = values.mean()
        draws = values[indices].mean(axis=(1, 2))
    else:
        weights = np.where(np.isfinite(values), 1 if weights is None else weights, 0)
        weighted = np.nan_to_num(values) * weights
        estimate = weighted.sum() / weights.sum()
        draws = weighted[indices].sum(axis=(1, 2)) / weights[indices].sum(axis=(1, 2))
    return {"mean": float(estimate), "crossed_fixed_predictions_95": np.quantile(draws, [.025, .975]).tolist()}


def weighted_residuals(train, test, z_train, z_test, weights):
    center = np.average(z_train, axis=0, weights=weights)
    scale = np.sqrt(np.average((z_train - center) ** 2, axis=0, weights=weights))
    scale = np.where(scale < 1e-8, 1.0, scale)
    train_design = np.column_stack((np.ones(len(train)), (z_train - center) / scale))
    test_design = np.column_stack((np.ones(len(test)), (z_test - center) / scale))
    penalty = np.eye(train_design.shape[1]) * 1e-8
    penalty[0, 0] = 0
    weighted_design = train_design.T * weights
    coef = np.linalg.solve(weighted_design @ train_design + penalty, weighted_design @ train)
    return train - train_design @ coef, test - test_design @ coef


def weighted_lda(train, labels, test, weights, shrinkage):
    means = []
    sums_of_squares = np.zeros(train.shape[1])
    degrees_of_freedom = 0.0
    for label in (False, True):
        group = labels == label
        samples, weight = train[group], weights[group]
        total = weight.sum()
        mean = weight @ samples / total
        means.append(mean)
        sums_of_squares += weight @ (samples - mean) ** 2
        degrees_of_freedom += total - weight @ weight / total
    variance = sums_of_squares / degrees_of_freedom
    target = np.median(variance[variance > 1e-12])
    variance = np.maximum((1 - shrinkage) * variance + shrinkage * target, target * 1e-6)
    return (test - .5 * (means[0] + means[1])) @ ((means[1] - means[0]) / variance)


def refit_intervals(meta, config, eeg, design, cells, shape, reference, n_draws):
    labels = meta.y.to_numpy(dtype=bool)
    person = pd.factorize(meta.subject, sort=True)[0]
    sequence = meta.sequence.to_numpy() - 1
    folds = []
    for fold in make_folds(meta, config):
        train, test = np.asarray(fold.train), np.asarray(fold.test)
        folds.append((train, test, eeg[train], eeg[test], design[train], design[test]))

    def evaluate(row_weights, col_weights):
        trial_weights = row_weights[person] * col_weights[sequence]
        scores = np.full(len(meta), np.nan)
        for train, test, fit, held, z_train, z_test in folds:
            weight = trial_weights[train]
            fit, held = weighted_residuals(fit, held, z_train, z_test, weight)
            scores[test] = weighted_lda(fit, labels[train], held, weight, config["variance_shrinkage"])
        values = cell_scores(scores, labels, cells, shape)
        return np.average(values.reshape(-1, 2), axis=0, weights=np.outer(row_weights, col_weights).ravel())

    n_people, n_sequences = shape
    np.testing.assert_allclose(evaluate(np.ones(n_people), np.ones(n_sequences)), reference, atol=1e-12, rtol=0)
    random = np.random.default_rng(20261203)
    draws = [evaluate(random.exponential(size=n_people), random.exponential(size=n_sequences))
             for _ in range(n_draws)]
    return {"n_draws": n_draws, "sensitivity_percentiles_auc_and_ba":
            np.quantile(draws, [.025, .5, .975], axis=0).tolist()}


def reference_tests(data, meta, names, config, canonical, archive, primary):
    family = [primary if name == config["primary_model"] else name for name in config["inference_family"]]
    distributions = permutation_distribution(data, meta, names, config, canonical, family, "shuffle")
    cells = {model: frame.pivot(index="subject", columns="sequence", values="auc").to_numpy()
             for model, frame in archive.groupby("model")}
    probabilities = {}
    for model, values in distributions.items():
        observed = cells[model].mean()
        np.testing.assert_allclose(values[0], observed, atol=1e-10, rtol=0)
        probabilities[model] = (1 + int((values[1:] >= observed - 1e-12).sum())) / len(values)
    corrected = holm(probabilities)
    rotations = permutation_distribution(data, meta, names, config, canonical, [primary], "rotation")[primary]
    rotation_p = (1 + int((rotations[1:] >= rotations[0] - 1e-12).sum())) / len(rotations)
    tests = {model: {"p_one_sided": p, "holm_p": corrected[model]} for model, p in probabilities.items()}
    contrast_models = dict.fromkeys(("eeg16_dlda_adjusted", "eeg32_dlda_adjusted",
                                     primary.replace("_dlda_", "_logistic_"), "prestim_dlda", "eog_dlda", "metadata_dlda"))
    uncertainty = {model: conditional_bootstrap(grid, config["bootstrap_resamples"], config["seed"])
                   for model, grid in cells.items()}
    contrasts = {model: conditional_bootstrap(cells[primary] - cells[model], config["bootstrap_resamples"], config["seed"])
                 for model in contrast_models if model != primary}
    return {"reference": primary, "tests": tests, "rotation_p": rotation_p,
            "auc_uncertainty": uncertainty, "reference_minus_comparison_auc": contrasts}


def plot_time_course(time_course, path):
    import matplotlib.pyplot as plt

    means = np.array([window["auc"]["mean"] for window in time_course.values()])
    low, high = np.array([window["auc"]["crossed_fixed_predictions_95"] for window in time_course.values()]).T
    fig, ax = plt.subplots(figsize=(6.3, 3.2), layout="constrained")
    ax.axhline(.5, linestyle="--", color="#666666", linewidth=1)
    ax.errorbar(np.arange(20, 600, 40), means, yerr=[means - low, high - means],
                color="#34305C", marker="o", markersize=4, linewidth=1.2, capsize=2.5)
    ax.set(xlim=(0, 600), xticks=np.arange(0, 601, 100),
           xlabel="Time after stimulus onset (ms)", ylabel="Mean held-out AUC")
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(path)
    plt.close(fig)


def main():
    parser = analysis_parser(__doc__)
    parser.add_argument("--refit-draws", type=int, default=200, help="Number of weighted refits (default: 200)")
    parser.add_argument("--time-course", type=Path, help="Save the time course as a plot")
    parser.add_argument("--permutation-tests", action="store_true", help="Run the four permutation tests and rotation check")
    args = parser.parse_args()
    if args.refit_draws < 0:
        parser.error("--refit-draws must be nonnegative")
    config = load_config(args.config)
    data, meta, names, canonical = read_features(args.features_run)
    lags = previous_events(meta, canonical)
    eeg = scalp_features(data, names, config, args.montage)
    eog, order = data["eog"], data["metadata"]
    labels = meta.y.to_numpy(dtype=bool)
    cells = list(meta.groupby(["subject", "sequence"], sort=True).indices.values())
    shape = meta.subject.nunique(), meta.sequence.nunique()
    archive = pd.read_csv(args.features_run / "cell_metrics.csv")
    primary = f"eeg{args.montage}_dlda_adjusted"

    scores = held_out_scores(meta, config, eeg, eog, order, lags, "sensitivity")
    metrics = {name: cell_scores(values, labels, cells, shape) for name, values in scores.items()}
    stored = archive.loc[archive.model.eq(primary)].sort_values(["subject", "sequence"])
    np.testing.assert_allclose(metrics[LINEAR].reshape(-1, 2), stored[["auc", "balanced_accuracy"]],
                               atol=1e-12, rtol=0)
    random = np.random.default_rng(20261202)
    sample = bootstrap_indices(random, shape)
    summary = {name: {"auc": interval(values[:, :, 0], sample),
                      "balanced_accuracy": interval(values[:, :, 1], sample)}
               for name, values in metrics.items()}
    result = {"montage": args.montage, "n_trials": len(meta), "n_cells": len(cells),
              "fixed_partition": {name: value for name, value in summary.items() if name not in WINDOWS},
              "time_course": {window: summary[window] for window in WINDOWS},
              "paired_added_eeg_auc": interval(metrics[EEG_LOGISTIC][:, :, 0] - metrics[ORDER_LOGISTIC][:, :, 0], sample),
              "paired_nonlinear_adjusted_minus_order_history_auc":
                  interval(metrics[EXPANDED][:, :, 0] - metrics[ORDER][:, :, 0], sample)}

    boundaries = np.cumsum([len(group) for group in config["participant_groups"][:-1]])
    repeated = []
    for _ in range(20):
        groups = [part.tolist() for part in np.split(random.permutation(sorted(meta.subject.unique())), boundaries)]
        fitted = held_out_scores(meta, {**config, "participant_groups": groups}, eeg, eog, order, lags)
        repeated.append(cell_scores(fitted[LINEAR], labels, cells, shape).mean(axis=(0, 1)))
    repeated = np.asarray(repeated)
    result["repeated_crossed_cv"] = {
        "n_partitions": len(repeated), "auc_and_ba_per_partition": repeated.tolist(),
        "mean_auc_and_ba": repeated.mean(axis=0).tolist(), "min_auc_and_ba": repeated.min(axis=0).tolist(),
        "max_auc_and_ba": repeated.max(axis=0).tolist(),
        "split_quantiles_not_population_ci": np.quantile(repeated, [.025, .975], axis=0).tolist(),
    }
    if args.refit_draws:
        print(f"Running {args.refit_draws} weighted refits.", flush=True)
        design = np.column_stack((order, eog.reshape(len(meta), -1)))
        result["crossed_weighted_refit"] = refit_intervals(meta, config, eeg.reshape(len(meta), -1), design,
                                                          cells, shape, metrics[LINEAR].mean(axis=(0, 1)),
                                                          args.refit_draws)
    if args.permutation_tests:
        result["permutation_tests"] = reference_tests(data, meta, names, config, canonical, archive, primary)
    if args.time_course:
        plot_time_course(result["time_course"], args.time_course)
    save_json(args.output, result)


if __name__ == "__main__":
    main()
