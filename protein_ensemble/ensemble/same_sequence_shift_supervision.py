from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from protein_ensemble.corpus.data_expansion import read_csv, row_float, stable_hash, write_csv
from protein_ensemble.ensemble.basin_occupancy import BASINS, js_divergence


DEFAULT_EXPLORER_DIR = Path("data/peg_same_sequence_context_explorer")
DEFAULT_OUT_DIR = Path("data/peg_same_sequence_context_shift_supervision")
DEFAULT_LABELS = DEFAULT_OUT_DIR / "same_sequence_context_shift_labels.csv"
DEFAULT_MODEL = DEFAULT_OUT_DIR / "same_sequence_transition_significance_model.json"

SIGNIFICANCE_CLASSES = (
    "likely_meaningful_context_shift",
    "ambiguous_shift",
    "weak_redundant_shift",
    "likely_artifact",
)
CONTEXT_DRIVER_FIELDS = (
    "inter_chain_context_difference",
    "intra_chain_context_difference",
    "ligand_difference",
    "metal_difference",
    "water_difference",
    "interface_difference",
    "assembly_difference",
    "pH_like_difference",
    "redox_like_difference",
)
MODEL_FEATURE_NAMES = list(CONTEXT_DRIVER_FIELDS) + [
    "context_delta_score",
    "occupancy_shift",
    "generator_family_shift_numeric",
    "generator_subfamily_shift_numeric",
    "basin_shift_numeric",
    "shard_delta",
    "secondary_structure_delta",
    "contact_map_delta",
    "ramapath_delta",
    "sequence_identity",
    "geometry_shift_score",
    "context_geometry_product",
]


@dataclass
class TransitionSignificanceModel:
    feature_names: list[str]
    class_names: list[str]
    weights: list[list[float]]
    means: list[float]
    scales: list[float]
    training_rows: int
    heldout_rows: int
    learning_rate: float
    epochs: int
    l2: float
    label_counts: dict[str, int]
    metrics: dict[str, float]

    def predict_proba(self, features: list[float]) -> dict[str, float]:
        x = np.asarray(features, dtype=np.float64)
        means = np.asarray(self.means, dtype=np.float64)
        scales = np.asarray(self.scales, dtype=np.float64)
        z = (x - means) / np.maximum(scales, 1e-8)
        augmented = np.concatenate([np.asarray([1.0]), z])
        weights = np.asarray(self.weights, dtype=np.float64)
        logits = augmented @ weights
        logits = logits - np.max(logits)
        values = np.exp(logits)
        values = values / max(float(values.sum()), 1e-12)
        return {name: float(value) for name, value in zip(self.class_names, values)}

    def to_json(self) -> dict[str, object]:
        return {
            "model_type": "numpy_softmax_same_sequence_context_shift_v1",
            "feature_names": self.feature_names,
            "class_names": self.class_names,
            "weights": self.weights,
            "means": self.means,
            "scales": self.scales,
            "training_rows": self.training_rows,
            "heldout_rows": self.heldout_rows,
            "learning_rate": self.learning_rate,
            "epochs": self.epochs,
            "l2": self.l2,
            "label_counts": self.label_counts,
            "metrics": self.metrics,
            "driver_features": list(CONTEXT_DRIVER_FIELDS),
            "integration_contract": {
                "frontdoor_default_update": "not_applied",
                "context_shift_prior": "P(likely_meaningful_context_shift)+0.5*P(ambiguous_shift)",
                "recommended_consumers": [
                    "generator_family_fusion",
                    "basin_occupancy_engine",
                    "context_attribution",
                    "basin_shift_learning",
                ],
                "safe_policy": "Use as an optional prior/ranking signal. Do not override calibrated occupancy when confidence is low.",
            },
        }


def boolish(value: object) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def one_hot_distribution(label: object) -> dict[str, float]:
    label_text = str(label or "")
    if label_text not in BASINS:
        return {basin: 1.0 / len(BASINS) for basin in BASINS}
    return {basin: float(basin == label_text) for basin in BASINS}


def node_distribution(node: dict[str, object]) -> dict[str, float]:
    values = {basin: max(0.0, row_float(node.get(f"occupancy_{basin}"))) for basin in BASINS}
    total = sum(values.values())
    if total <= 0:
        return {basin: 1.0 / len(BASINS) for basin in BASINS}
    return {basin: value / total for basin, value in values.items()}


def top_basin(probs: dict[str, float]) -> str:
    return max(probs.items(), key=lambda item: item[1])[0]


def brier_score(target: dict[str, float], predicted: dict[str, float]) -> float:
    return sum((target.get(basin, 0.0) - predicted.get(basin, 0.0)) ** 2 for basin in BASINS) / len(BASINS)


def pair_distribution_metrics(a: dict[str, object], b: dict[str, object]) -> dict[str, float]:
    rows = []
    for node in (a, b):
        target = one_hot_distribution(node.get("target_basin_label"))
        predicted = node_distribution(node)
        rows.append(
            {
                "top_basin_hit": float(top_basin(target) == top_basin(predicted)),
                "js_divergence": js_divergence(target, predicted),
                "brier_score": brier_score(target, predicted),
            }
        )
    return {
        "pair_top_basin_agreement": float(np.mean([row["top_basin_hit"] for row in rows])),
        "pair_js_divergence": float(np.mean([row["js_divergence"] for row in rows])),
        "pair_brier_score": float(np.mean([row["brier_score"] for row in rows])),
    }


def geometry_shift_score(pair: dict[str, object]) -> float:
    occupancy = row_float(pair.get("occupancy_shift"))
    return min(
        1.0,
        0.18 * row_float(pair.get("shard_delta"))
        + 0.22 * float(boolish(pair.get("generator_family_shift")))
        + 0.10 * float(boolish(pair.get("generator_subfamily_shift")))
        + 0.20 * float(boolish(pair.get("basin_shift")))
        + 0.10 * row_float(pair.get("secondary_structure_delta"))
        + 0.10 * row_float(pair.get("contact_map_delta"))
        + 0.08 * row_float(pair.get("ramapath_delta"))
        + min(0.12, occupancy * 1.5),
    )


def classify_transition(pair: dict[str, object], geom_score: float) -> tuple[str, float]:
    context_score = row_float(pair.get("context_delta_score"))
    occupancy = row_float(pair.get("occupancy_shift"))
    sequence_identity = row_float(pair.get("sequence_identity"), default=1.0)
    family_or_basin = boolish(pair.get("generator_family_shift")) or boolish(pair.get("basin_shift"))
    significance = min(1.0, 0.55 * context_score + 0.45 * geom_score)
    if sequence_identity < 0.995:
        return "likely_artifact", significance
    if context_score < 0.05 and geom_score >= 0.45:
        return "likely_artifact", significance
    if context_score >= 0.12 and geom_score >= 0.35 and (occupancy >= 0.035 or family_or_basin):
        return "likely_meaningful_context_shift", significance
    if context_score < 0.08 and geom_score < 0.22 and occupancy < 0.04:
        return "weak_redundant_shift", significance
    return "ambiguous_shift", significance


def strongest_context_driver(pair: dict[str, object]) -> tuple[str, float]:
    if not pair:
        return "none", 0.0
    field = max(CONTEXT_DRIVER_FIELDS, key=lambda name: row_float(pair.get(name)))
    return field, row_float(pair.get(field))


def occupancy_shift_direction(a: dict[str, object], b: dict[str, object]) -> tuple[str, str, float, float]:
    deltas = {basin: row_float(b.get(f"occupancy_{basin}")) - row_float(a.get(f"occupancy_{basin}")) for basin in BASINS}
    gain = max(deltas.items(), key=lambda item: item[1])
    loss = min(deltas.items(), key=lambda item: item[1])
    return gain[0], loss[0], gain[1], loss[1]


def benchmark_class(pair: dict[str, object], label: str) -> str:
    text = " ".join(
        str(pair.get(key, ""))
        for key in (
            "protein",
            "uniprot_id",
            "processed_segment",
            "context_a",
            "context_b",
            "context_category_a",
            "context_category_b",
        )
    ).lower()
    if any(token in text for token in ("xcl1", "rfah", "2n0a", "5k5g", "2oug", "fold_switch", "switch")):
        return "fold_switchers"
    if "antibody" in text or "antigen" in text or "1igt" in text or "1hzh" in text:
        return "antibodies"
    if "apo_holo" in text or "ligand" in text:
        return "apo_holo_pairs"
    if any(token in text for token in ("hard", "thermophile", "halophile", "acidophile", "deep_sea", "lysosomal", "endosomal")):
        return "hard_benchmark_proteins"
    if label == "weak_redundant_shift":
        return "known_stable_controls"
    return "general_same_sequence"


def recommended_fusion_action(label: str, meaningful_probability: float, pair: dict[str, object]) -> str:
    if label == "likely_artifact":
        return "downweight_transition_evidence"
    if meaningful_probability >= 0.55 and boolish(pair.get("generator_family_shift")):
        return "boost_context_matched_generator_family_prior"
    if meaningful_probability >= 0.45 and boolish(pair.get("basin_shift")):
        return "widen_candidate_basins_and_track_swap"
    if label == "ambiguous_shift":
        return "retain_as_uncertain_context_signal"
    return "do_not_change_default_ranking"


def build_label_rows(
    pairs: list[dict[str, str]],
    nodes_by_id: dict[str, dict[str, str]],
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for pair in pairs:
        a = nodes_by_id.get(pair.get("node_a", ""), {})
        b = nodes_by_id.get(pair.get("node_b", ""), {})
        geom_score = geometry_shift_score(pair)
        label, significance = classify_transition(pair, geom_score)
        driver, driver_value = strongest_context_driver(pair)
        gain_basin, loss_basin, gain_delta, loss_delta = occupancy_shift_direction(a, b)
        metrics = pair_distribution_metrics(a, b) if a and b else {"pair_top_basin_agreement": 0.0, "pair_js_divergence": 0.0, "pair_brier_score": 0.0}
        context_shift_prior = 1.0 if label == "likely_meaningful_context_shift" else 0.5 if label == "ambiguous_shift" else 0.0
        row = {
            **pair,
            "transition_significance": label,
            "transition_significance_score": significance,
            "geometry_shift_score": geom_score,
            "strongest_context_driver": driver,
            "strongest_context_driver_value": driver_value,
            "occupancy_gain_basin": gain_basin,
            "occupancy_loss_basin": loss_basin,
            "occupancy_gain_delta": gain_delta,
            "occupancy_loss_delta": loss_delta,
            "occupancy_shift_direction": f"{gain_basin}+{gain_delta:.4f};{loss_basin}{loss_delta:.4f}",
            "generator_family_shift_direction": f"{pair.get('family_a', '')}->{pair.get('family_b', '')}" if boolish(pair.get("generator_family_shift")) else "stable",
            "generator_subfamily_shift_direction": f"{pair.get('subfamily_a', '')}->{pair.get('subfamily_b', '')}" if boolish(pair.get("generator_subfamily_shift")) else "stable",
            "basin_shift_direction": f"{pair.get('basin_a', '')}->{pair.get('basin_b', '')}" if boolish(pair.get("basin_shift")) else "stable",
            "shard_shift_direction": f"{pair.get('shard_a', '')}->{pair.get('shard_b', '')}" if row_float(pair.get("shard_delta")) > 0 else "stable",
            "benchmark_class": benchmark_class(pair, label),
            "context_shift_prior": context_shift_prior,
            "recommended_fusion_action": recommended_fusion_action(label, context_shift_prior, pair),
            **metrics,
        }
        for name in MODEL_FEATURE_NAMES:
            if name == "generator_family_shift_numeric":
                row[name] = float(boolish(pair.get("generator_family_shift")))
            elif name == "generator_subfamily_shift_numeric":
                row[name] = float(boolish(pair.get("generator_subfamily_shift")))
            elif name == "basin_shift_numeric":
                row[name] = float(boolish(pair.get("basin_shift")))
            elif name == "geometry_shift_score":
                row[name] = geom_score
            elif name == "context_geometry_product":
                row[name] = geom_score * row_float(pair.get("context_delta_score"))
            else:
                row[name] = row_float(pair.get(name), default=1.0 if name == "sequence_identity" else 0.0)
        rows.append(row)
    return rows


def split_train_heldout(rows: list[dict[str, object]]) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    if len(rows) < 5:
        return list(rows), list(rows)
    train: list[dict[str, object]] = []
    heldout: list[dict[str, object]] = []
    for row in rows:
        group_id = str(row.get("same_sequence_group_id", ""))
        if stable_hash(group_id) % 5 == 0:
            heldout.append(row)
        else:
            train.append(row)
    if not heldout and rows:
        heldout = rows[::5]
        heldout_ids = {id(row) for row in heldout}
        train = [row for row in rows if id(row) not in heldout_ids]
    return train, heldout


def feature_matrix(rows: list[dict[str, object]], feature_names: list[str]) -> np.ndarray:
    if not rows:
        return np.zeros((0, len(feature_names)), dtype=np.float64)
    return np.asarray([[row_float(row.get(name), default=0.0) for name in feature_names] for row in rows], dtype=np.float64)


def train_significance_model(
    rows: list[dict[str, object]],
    *,
    learning_rate: float = 0.12,
    epochs: int = 900,
    l2: float = 1e-3,
) -> TransitionSignificanceModel:
    train_rows, heldout_rows = split_train_heldout(rows)
    x = feature_matrix(train_rows, MODEL_FEATURE_NAMES)
    y_indices = np.asarray([SIGNIFICANCE_CLASSES.index(str(row.get("transition_significance"))) for row in train_rows], dtype=np.int64)
    means = x.mean(axis=0) if len(x) else np.zeros(len(MODEL_FEATURE_NAMES), dtype=np.float64)
    scales = x.std(axis=0) if len(x) else np.ones(len(MODEL_FEATURE_NAMES), dtype=np.float64)
    scales = np.maximum(scales, 1e-8)
    z = (x - means) / scales if len(x) else x
    x_aug = np.concatenate([np.ones((len(z), 1), dtype=np.float64), z], axis=1) if len(z) else np.zeros((0, len(MODEL_FEATURE_NAMES) + 1))
    weights = np.zeros((len(MODEL_FEATURE_NAMES) + 1, len(SIGNIFICANCE_CLASSES)), dtype=np.float64)
    if len(x_aug):
        y = np.eye(len(SIGNIFICANCE_CLASSES), dtype=np.float64)[y_indices]
        counts = Counter(y_indices.tolist())
        sample_weights = np.asarray([1.0 / max(1, counts[int(index)]) for index in y_indices], dtype=np.float64)
        sample_weights = sample_weights / max(float(sample_weights.mean()), 1e-12)
        for _ in range(epochs):
            logits = x_aug @ weights
            logits = logits - np.max(logits, axis=1, keepdims=True)
            probs = np.exp(logits)
            probs = probs / np.maximum(probs.sum(axis=1, keepdims=True), 1e-12)
            diff = (probs - y) * sample_weights[:, None]
            grad = (x_aug.T @ diff) / max(1, len(x_aug))
            grad[1:] += l2 * weights[1:]
            weights -= learning_rate * grad
    temp_model = TransitionSignificanceModel(
        feature_names=list(MODEL_FEATURE_NAMES),
        class_names=list(SIGNIFICANCE_CLASSES),
        weights=weights.tolist(),
        means=means.tolist(),
        scales=scales.tolist(),
        training_rows=len(train_rows),
        heldout_rows=len(heldout_rows),
        learning_rate=learning_rate,
        epochs=epochs,
        l2=l2,
        label_counts=dict(Counter(str(row.get("transition_significance")) for row in rows)),
        metrics={},
    )
    metrics = evaluate_model(temp_model, heldout_rows or train_rows)
    temp_model.metrics.update(metrics)
    return temp_model


def predict_label(model: TransitionSignificanceModel, row: dict[str, object]) -> tuple[str, dict[str, float]]:
    probs = model.predict_proba([row_float(row.get(name), default=0.0) for name in model.feature_names])
    return max(probs.items(), key=lambda item: item[1])[0], probs


def evaluate_model(model: TransitionSignificanceModel, rows: list[dict[str, object]]) -> dict[str, float]:
    if not rows:
        return {
            "significance_classification_accuracy": 0.0,
            "meaningful_precision": 0.0,
            "meaningful_recall": 0.0,
            "basin_swap_prediction_accuracy": 0.0,
        }
    correct = 0
    tp = fp = fn = 0
    swap_correct = 0
    for row in rows:
        predicted, probs = predict_label(model, row)
        actual = str(row.get("transition_significance"))
        correct += int(predicted == actual)
        actual_meaningful = actual == "likely_meaningful_context_shift"
        predicted_meaningful = predicted == "likely_meaningful_context_shift"
        tp += int(actual_meaningful and predicted_meaningful)
        fp += int((not actual_meaningful) and predicted_meaningful)
        fn += int(actual_meaningful and (not predicted_meaningful))
        predicted_swap = probs.get("likely_meaningful_context_shift", 0.0) >= 0.45
        actual_swap = boolish(row.get("basin_shift"))
        swap_correct += int(predicted_swap == actual_swap)
    return {
        "significance_classification_accuracy": correct / max(1, len(rows)),
        "meaningful_precision": tp / max(1, tp + fp),
        "meaningful_recall": tp / max(1, tp + fn),
        "basin_swap_prediction_accuracy": swap_correct / max(1, len(rows)),
    }


def attach_predictions(rows: list[dict[str, object]], model: TransitionSignificanceModel) -> None:
    for row in rows:
        predicted, probs = predict_label(model, row)
        row["predicted_transition_significance"] = predicted
        row["significance_prediction_hit"] = predicted == row.get("transition_significance")
        for name in SIGNIFICANCE_CLASSES:
            row[f"prob_{name}"] = probs.get(name, 0.0)
        row["model_confidence"] = max(probs.values()) if probs else 0.0
        row["context_shift_prior"] = probs.get("likely_meaningful_context_shift", 0.0) + 0.5 * probs.get("ambiguous_shift", 0.0)
        row["recommended_fusion_action"] = recommended_fusion_action(str(row.get("transition_significance")), row_float(row.get("context_shift_prior")), row)


def model_feature_weights(model: TransitionSignificanceModel, class_name: str) -> dict[str, float]:
    class_index = model.class_names.index(class_name)
    weights = np.asarray(model.weights, dtype=np.float64)
    return {
        feature: float(weights[index + 1, class_index])
        for index, feature in enumerate(model.feature_names)
    }


def build_attribution_rows(rows: list[dict[str, object]], model: TransitionSignificanceModel) -> list[dict[str, object]]:
    likely_weights = model_feature_weights(model, "likely_meaningful_context_shift")
    grouped: dict[tuple[str, str, str, str], list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        key = (
            str(row.get("strongest_context_driver", "")),
            str(row.get("family_a", "")),
            str(row.get("family_b", "")),
            str(row.get("basin_b", "")),
        )
        grouped[key].append(row)
    output: list[dict[str, object]] = []
    for (driver, family_a, family_b, target_basin), group in grouped.items():
        labels = Counter(str(row.get("transition_significance")) for row in group)
        meaningful = labels.get("likely_meaningful_context_shift", 0)
        output.append(
            {
                "context_driver": driver,
                "source_family": family_a,
                "target_family": family_b,
                "target_basin": target_basin,
                "transition_count": len(group),
                "meaningful_count": meaningful,
                "ambiguous_count": labels.get("ambiguous_shift", 0),
                "weak_redundant_count": labels.get("weak_redundant_shift", 0),
                "artifact_count": labels.get("likely_artifact", 0),
                "meaningful_fraction": meaningful / max(1, len(group)),
                "mean_context_delta": float(np.mean([row_float(row.get("context_delta_score")) for row in group])),
                "mean_occupancy_shift": float(np.mean([row_float(row.get("occupancy_shift")) for row in group])),
                "mean_significance_score": float(np.mean([row_float(row.get("transition_significance_score")) for row in group])),
                "model_weight_likely_meaningful": likely_weights.get(driver, 0.0),
                "recommended_integration_signal": "family_prior_context_boost" if meaningful / max(1, len(group)) >= 0.5 else "context_attribution_only",
            }
        )
    output.sort(key=lambda row: (-row_float(row.get("meaningful_count")), -row_float(row.get("mean_significance_score")), str(row.get("context_driver"))))
    return output


def build_benchmark_rows(rows: list[dict[str, object]], model: TransitionSignificanceModel) -> list[dict[str, object]]:
    grouped: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        grouped[str(row.get("benchmark_class", "general_same_sequence"))].append(row)
    output: list[dict[str, object]] = []
    for category, group in sorted(grouped.items()):
        metrics = evaluate_model(model, group)
        labels = Counter(str(row.get("transition_significance")) for row in group)
        output.append(
            {
                "benchmark_class": category,
                "transition_count": len(group),
                "likely_meaningful_count": labels.get("likely_meaningful_context_shift", 0),
                "ambiguous_count": labels.get("ambiguous_shift", 0),
                "weak_redundant_count": labels.get("weak_redundant_shift", 0),
                "artifact_count": labels.get("likely_artifact", 0),
                "top_basin_agreement": float(np.mean([row_float(row.get("pair_top_basin_agreement")) for row in group])),
                "js_divergence": float(np.mean([row_float(row.get("pair_js_divergence")) for row in group])),
                "brier_score": float(np.mean([row_float(row.get("pair_brier_score")) for row in group])),
                "context_sensitivity_index": float(np.mean([row_float(row.get("occupancy_shift")) for row in group])),
                "basin_swap_rate": float(np.mean([float(boolish(row.get("basin_shift"))) for row in group])),
                **metrics,
            }
        )
    all_metrics = evaluate_model(model, rows)
    if rows:
        output.append(
            {
                "benchmark_class": "all",
                "transition_count": len(rows),
                "likely_meaningful_count": sum(str(row.get("transition_significance")) == "likely_meaningful_context_shift" for row in rows),
                "ambiguous_count": sum(str(row.get("transition_significance")) == "ambiguous_shift" for row in rows),
                "weak_redundant_count": sum(str(row.get("transition_significance")) == "weak_redundant_shift" for row in rows),
                "artifact_count": sum(str(row.get("transition_significance")) == "likely_artifact" for row in rows),
                "top_basin_agreement": float(np.mean([row_float(row.get("pair_top_basin_agreement")) for row in rows])),
                "js_divergence": float(np.mean([row_float(row.get("pair_js_divergence")) for row in rows])),
                "brier_score": float(np.mean([row_float(row.get("pair_brier_score")) for row in rows])),
                "context_sensitivity_index": float(np.mean([row_float(row.get("occupancy_shift")) for row in rows])),
                "basin_swap_rate": float(np.mean([float(boolish(row.get("basin_shift"))) for row in rows])),
                **all_metrics,
            }
        )
    return output


def write_report(
    path: Path,
    *,
    labels: list[dict[str, object]],
    attribution: list[dict[str, object]],
    benchmark: list[dict[str, object]],
    model: TransitionSignificanceModel,
) -> None:
    label_counts = Counter(str(row.get("transition_significance")) for row in labels)
    overall = next((row for row in benchmark if row.get("benchmark_class") == "all"), {})
    top_drivers = attribution[:8]
    lines = [
        "# Same-Sequence Context-Shift Supervision Report",
        "",
        "This layer converts same-sequence/different-shard transitions into PEG supervision. It is an optional signal for generator-family fusion, occupancy learning, and context attribution; the front door is unchanged.",
        "",
        "## Dataset",
        "",
        f"- Transition rows: `{len(labels)}`",
        f"- Likely meaningful: `{label_counts.get('likely_meaningful_context_shift', 0)}`",
        f"- Ambiguous: `{label_counts.get('ambiguous_shift', 0)}`",
        f"- Weak/redundant: `{label_counts.get('weak_redundant_shift', 0)}`",
        f"- Likely artifact: `{label_counts.get('likely_artifact', 0)}`",
        "",
        "## Model",
        "",
        f"- Type: `numpy_softmax_same_sequence_context_shift_v1`",
        f"- Training rows: `{model.training_rows}`",
        f"- Held-out rows: `{model.heldout_rows}`",
        f"- Held-out significance accuracy: `{model.metrics.get('significance_classification_accuracy', 0.0):.3f}`",
        f"- Held-out meaningful precision: `{model.metrics.get('meaningful_precision', 0.0):.3f}`",
        f"- Held-out meaningful recall: `{model.metrics.get('meaningful_recall', 0.0):.3f}`",
        "",
        "## Benchmark Summary",
        "",
        f"- Overall top-basin agreement: `{row_float(overall.get('top_basin_agreement')):.3f}`",
        f"- Overall JS divergence: `{row_float(overall.get('js_divergence')):.4f}`",
        f"- Overall Brier score: `{row_float(overall.get('brier_score')):.4f}`",
        f"- Overall CSI proxy: `{row_float(overall.get('context_sensitivity_index')):.4f}`",
        f"- Basin-swap prediction accuracy: `{row_float(overall.get('basin_swap_prediction_accuracy')):.3f}`",
        "",
        "## Top Context Drivers",
        "",
    ]
    for row in top_drivers:
        lines.append(
            "- `{driver}`: `{count}` transitions, meaningful fraction `{frac:.3f}`, target family `{family}`, target basin `{basin}`.".format(
                driver=row.get("context_driver", ""),
                count=row.get("transition_count", ""),
                frac=row_float(row.get("meaningful_fraction")),
                family=row.get("target_family", ""),
                basin=row.get("target_basin", ""),
            )
        )
    lines.extend(
        [
            "",
            "## Integration Notes",
            "",
            "- Use `context_shift_prior` as a conservative prior for generator-family fusion.",
            "- Use `strongest_context_driver` and `same_sequence_shift_attribution.csv` in the context-attribution layer.",
            "- Use `recommended_fusion_action` to decide whether to boost a family prior, widen basins, keep an uncertain signal, or downweight an artifact.",
            "- Do not replace calibrated occupancy probabilities with this model directly.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_context_shift_supervision(
    *,
    explorer_dir: Path = DEFAULT_EXPLORER_DIR,
    out_dir: Path = DEFAULT_OUT_DIR,
    learning_rate: float = 0.12,
    epochs: int = 900,
    l2: float = 1e-3,
) -> dict[str, object]:
    out_dir.mkdir(parents=True, exist_ok=True)
    nodes = read_csv(explorer_dir / "same_sequence_shard_manifest.csv")
    pairs = read_csv(explorer_dir / "same_sequence_shard_pairs.csv")
    nodes_by_id = {row.get("node_id", ""): row for row in nodes}
    labels = build_label_rows(pairs, nodes_by_id)
    model = train_significance_model(labels, learning_rate=learning_rate, epochs=epochs, l2=l2)
    attach_predictions(labels, model)
    attribution = build_attribution_rows(labels, model)
    benchmark = build_benchmark_rows(labels, model)
    write_csv(out_dir / "same_sequence_context_shift_labels.csv", labels)
    (out_dir / "same_sequence_transition_significance_model.json").write_text(json.dumps(model.to_json(), indent=2, sort_keys=True), encoding="utf-8")
    write_csv(out_dir / "same_sequence_shift_attribution.csv", attribution)
    write_csv(out_dir / "same_sequence_shift_benchmark.csv", benchmark)
    write_report(out_dir / "same_sequence_shift_report.md", labels=labels, attribution=attribution, benchmark=benchmark, model=model)
    metadata = {
        "transition_count": len(labels),
        "node_count": len(nodes),
        "label_counts": dict(Counter(str(row.get("transition_significance")) for row in labels)),
        "attribution_rows": len(attribution),
        "benchmark_rows": len(benchmark),
        "model_metrics": model.metrics,
        "frontdoor_default_update": "not_applied",
        "note": "Same-sequence context-shift supervision for optional PEG fusion/attribution consumers.",
    }
    (out_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")
    return metadata


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build PEG context-shift supervision from same-sequence transitions.")
    parser.add_argument("--explorer-dir", type=Path, default=DEFAULT_EXPLORER_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--learning-rate", type=float, default=0.12)
    parser.add_argument("--epochs", type=int, default=900)
    parser.add_argument("--l2", type=float, default=1e-3)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    metadata = build_context_shift_supervision(
        explorer_dir=args.explorer_dir,
        out_dir=args.out_dir,
        learning_rate=args.learning_rate,
        epochs=args.epochs,
        l2=args.l2,
    )
    print(json.dumps(metadata, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
