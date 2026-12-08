"""Compare held-out scores for trials with similar preceding events and positions."""

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from ai_faces_study.io import load_config, save_json
from ai_faces_study.raw import GENERATED_CODES
from sensitivity_checks import (EXPANDED, LINEAR, ORDER, analysis_parser, bootstrap_indices,
                                held_out_scores, interval, previous_events, read_features, scalp_features)

MATCHED = "exact_code_lag1_within_2_positions"


def matching_rules(lags, position):
    first, second = lags.T
    origins = np.where(np.isin(lags, GENERATED_CODES), 50, np.where(lags >= 70, 70, lags))
    origin_first, origin_second = origins.T
    thirds = np.digitize(position, [19, 38])
    rules = {
        "unmatched": ((), None),
        "origin_history_lag1": ((origin_first,), None),
        "origin_history_lag1_lag2": ((origin_first, origin_second), None),
        "origin_history_lag1_lag2_plus_position_third": ((origin_first, origin_second, thirds), None),
        "exact_codes_lag1_lag2_plus_position_third": ((first, second, thirds), None),
    }
    for label, columns, distances in (
        ("origin_history_lag1_lag2", (origin_first, origin_second), (8, 4, 2)),
        ("no_history", (), (4, 2)),
        ("exact_codes_lag1_lag2", (first, second), (8, 4)),
        ("exact_code_lag1", (first,), (4, 2)),
    ):
        for distance in distances:
            rules[f"{label}_within_{distance}_positions"] = columns, distance
    return rules


def match_scores(meta, scores, lags):
    labels = meta.y.to_numpy(dtype=bool)
    position = meta.position.to_numpy()
    values = np.column_stack(tuple(scores.values()))
    models = list(scores)
    rules = matching_rules(lags, position)
    shape = meta.subject.nunique(), meta.sequence.nunique()
    matched = {rule: np.full((*shape, len(models)), np.nan) for rule in rules}
    pairs = {rule: np.zeros(shape, dtype=int) for rule in rules}
    correlations = {model: np.full(shape, np.nan) for model in ("linear_order", ORDER)}
    for index, idx in enumerate(meta.groupby(["subject", "sequence"], sort=True).indices.values()):
        row, col = divmod(index, shape[1])
        positive, negative = idx[labels[idx]], idx[~labels[idx]]
        differences = values[positive, None] - values[None, negative]
        concordance = (differences > 0) + .5 * (differences == 0)
        distances = np.abs(position[positive, None] - position[None, negative])
        for rule, (columns, distance) in rules.items():
            keep = np.ones(distances.shape, dtype=bool)
            for column in columns:
                keep &= column[positive, None] == column[None, negative]
            if distance is not None:
                keep &= distances <= distance
            count = keep.sum()
            if count:
                matched[rule][row, col] = concordance[keep].mean(axis=0)
                pairs[rule][row, col] = count
        for model in correlations:
            correlations[model][row, col] = spearmanr(scores[LINEAR][idx], scores[model][idx]).statistic

    return {rule: {name: values[:, :, i] for i, name in enumerate(models)}
            for rule, values in matched.items()}, pairs, correlations


def summarize(models, pairs, sample):
    difference = models[EXPANDED] - models[ORDER]
    return {"total_pairs": int(pairs.sum()), "cells_with_pairs": int(np.count_nonzero(pairs)),
            "equal_cell_weight": {name: interval(grid, sample) for name, grid in models.items()},
            "pair_weighted": {name: interval(grid, sample, pairs) for name, grid in models.items()},
            "equal_cell_paired_eeg_minus_expanded_order": interval(difference, sample),
            "paired_eeg_minus_expanded_order": interval(difference, sample, pairs)}


def sequence_summary(matched, pairs):
    unmatched = matched["unmatched"]
    eeg, order, linear = (unmatched[name].mean(axis=0) for name in (LINEAR, ORDER, "linear_order"))
    reference = {"published_eeg": eeg.tolist(), "expanded_order_history": order.tolist(),
                 "linear_order": linear.tolist(),
                 "spearman_eeg_vs_expanded_order_n8": float(spearmanr(eeg, order).statistic),
                 "spearman_eeg_vs_linear_order_n8": float(spearmanr(eeg, linear).statistic)}
    nearby = {}
    for rule in ("origin_history_lag1_lag2_within_4_positions", "exact_code_lag1_within_4_positions"):
        weights = pairs[rule]
        means = {name: (np.nansum(matched[rule][name] * weights, axis=0) / weights.sum(axis=0)).tolist()
                 for name in (LINEAR, EXPANDED, ORDER)}
        means["spearman_published_eeg_vs_expanded_order_n8"] = float(
            spearmanr(means[LINEAR], means[ORDER]).statistic)
        nearby[rule] = means
    return reference, nearby


def main():
    args = analysis_parser(__doc__).parse_args()
    config = load_config(args.config)
    data, meta, names, canonical = read_features(args.features_run)
    lags = previous_events(meta, canonical)
    eeg = scalp_features(data, names, config, args.montage)
    scores = held_out_scores(meta, config, eeg, data["eog"], data["metadata"], lags, "matching")
    matched, pairs, correlations = match_scores(meta, scores, lags)

    archive = pd.read_csv(args.features_run / "cell_metrics.csv")
    stored = archive.loc[archive.model.eq(f"eeg{args.montage}_dlda_adjusted")].sort_values(["subject", "sequence"])
    baseline = matched["unmatched"][LINEAR]
    np.testing.assert_allclose(baseline.ravel(), stored.auc, atol=1e-12, rtol=0)

    sample = bootstrap_indices(np.random.default_rng(20261204), baseline.shape)
    per_sequence, nearby_sequences = sequence_summary(matched, pairs)
    results = {
        "montage": args.montage, "n_trials": len(meta), "n_cells": baseline.size,
        "matched_auc": {rule: summarize(models, pairs[rule], sample) for rule, models in matched.items()},
        "within_cell_spearman": {
            "published_eeg_vs_linear_order": interval(correlations["linear_order"], sample),
            "published_eeg_vs_expanded_order_history": interval(correlations[ORDER], sample),
        },
        "per_sequence_auc": per_sequence,
        "per_sequence_auc_history_and_position_matched": nearby_sequences,
    }
    save_json(args.output, results)
    primary = results["matched_auc"][MATCHED]
    eeg_auc, order_auc = (primary["equal_cell_weight"][model]["mean"] for model in (EXPANDED, ORDER))
    print(f'{primary["total_pairs"]} matched pairs. Mean cell AUC: EEG {eeg_auc:.4f}, order {order_auc:.4f}.')


if __name__ == "__main__":
    main()
