from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from protein_ensemble.ensemble.basin_selector import (
    DEFAULT_MODEL_PATH as DEFAULT_SELECTOR_MODEL_PATH,
    FEATURE_NAMES,
    build_training_dataset as build_selector_training_dataset,
    candidate_feature_dict,
    context_numeric_features,
    feature_vector_from_dict,
    row_float,
    row_int,
)
from protein_ensemble.ensemble.context_presets import ContextPreset, build_context_imprint
from protein_ensemble.ensemble.torsion_path_sampler import safe_id


DEFAULT_OCCUPANCY_OUT = Path("data/peg_basin_occupancy")
DEFAULT_OCCUPANCY_MODEL = DEFAULT_OCCUPANCY_OUT / "basin_occupancy_model.json"
DEFAULT_CONTEXTS = (
    "default_cellular",
    "extracellular",
    "acidic_endosomal",
    "tumor_microenvironment_like",
    "antibody_antigen_facing",
)
BASINS = ("A", "B", "C", "D", "E")
INTERACTION_CONTEXT_FEATURES = (
    "pH_scaled",
    "ionic_strength_scaled",
    "oxidizing_flag",
    "mixed_redox_flag",
    "metal_count_scaled",
    "ligand_count_scaled",
    "interface_context_flag",
    "membrane_context_flag",
    "antibody_context_flag",
    "crowding_scaled",
    "acidic_pressure",
    "high_ph_pressure",
    "disulfide_support",
    "metal_support",
    "interface_support",
    "membrane_support",
)
OCCUPANCY_FEATURE_NAMES = list(FEATURE_NAMES) + [
    f"basin_{basin}_x_{feature}" for basin in BASINS for feature in INTERACTION_CONTEXT_FEATURES
] + [
    "alternate_x_context_pressure",
    "tail_x_crowding",
    "chemistry_x_metal_or_disulfide",
]


@dataclass
class OccupancyModel:
    feature_names: list[str]
    weights: list[float]
    means: list[float]
    scales: list[float]
    residual_std: float
    training_rows: int
    training_groups: int
    ridge_lambda: float
    temperature: float

    def predict_raw(self, features: list[float]) -> float:
        x = np.asarray(features, dtype=np.float64)
        means = np.asarray(self.means, dtype=np.float64)
        scales = np.asarray(self.scales, dtype=np.float64)
        weights = np.asarray(self.weights, dtype=np.float64)
        z = (x - means) / np.maximum(scales, 1e-8)
        augmented = np.concatenate([np.asarray([1.0]), z])
        return float(augmented @ weights)

    def predict_score(self, features: list[float]) -> float:
        return min(1.0, max(0.0, self.predict_raw(features)))

    def to_json(self) -> dict[str, object]:
        return {
            "feature_names": self.feature_names,
            "weights": self.weights,
            "means": self.means,
            "scales": self.scales,
            "residual_std": self.residual_std,
            "training_rows": self.training_rows,
            "training_groups": self.training_groups,
            "ridge_lambda": self.ridge_lambda,
            "temperature": self.temperature,
            "model_type": "numpy_ridge_basin_occupancy_v1",
        }


def read_csv(path: str | Path) -> list[dict[str, str]]:
    path = Path(path)
    if not path.exists() or path.stat().st_size == 0:
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: str | Path, rows: list[dict[str, object]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def clean_sequence(sequence: str) -> str:
    allowed = set("ACDEFGHIKLMNPQRSTVWYXUOBZ")
    cleaned = "".join(ch for ch in str(sequence or "").upper() if ch.isalpha())
    cleaned = "".join(ch if ch in allowed else "X" for ch in cleaned).replace("U", "C")
    return cleaned


def read_sequence(*, sequence: str | None = None, fasta: Path | None = None) -> str:
    if fasta is not None:
        return clean_sequence(fasta.read_text(encoding="utf-8"))
    return clean_sequence(sequence or "")


def fallback_basin_rows(sequence: str, preset: ContextPreset) -> list[dict[str, object]]:
    specs = [
        ("A", "dominant_or_start_state", "default residue-dependent alpha/turn prior", 0.72, 0.0, 0.86),
        ("B", "alternate_beta_enriched_state", "beta-enriched alternate torsion basin", 0.52, 0.75, 0.72),
        ("C", "partial_shift_intermediate", "mixed alpha/beta context-sensitive intermediate", 0.40, 0.55, 0.66),
        ("D", "weak_or_unstable_tail_state", "loop-boundary and turn-rich tail basin", 0.24, 0.90, 0.48),
        ("E", "chemistry_context_shifted_state", "metal/disulfide/membrane-biased chemistry basin", 0.20, 0.80, 0.45),
    ]
    rows: list[dict[str, object]] = []
    for rank, (basin, role, summary, occupancy, diversity, physical) in enumerate(specs, start=1):
        rows.append(
            {
                "protein": "query",
                "chunk_id": "query",
                "accession": "",
                "input_sequence": sequence,
                "context_imprint": preset.preset_id,
                "ensemble_rank": rank,
                "basin_id": basin,
                "basin_role": role,
                "representative_basin_summary": summary,
                "occupancy_estimate": occupancy,
                "diversity_score": diversity,
                "context_plausibility": 0.65,
                "physical_plausibility": physical,
                "rank_score": 0.45 * occupancy + 0.25 * physical,
            }
        )
    return rows


def add_interaction_features(row: dict[str, object]) -> dict[str, object]:
    enriched = dict(row)
    for basin in BASINS:
        basin_flag = row_float(row.get(f"basin_{basin}"), default=0.0)
        for feature in INTERACTION_CONTEXT_FEATURES:
            enriched[f"basin_{basin}_x_{feature}"] = basin_flag * row_float(row.get(feature), default=0.0)
    enriched["alternate_x_context_pressure"] = (
        row_float(row.get("basin_B"), default=0.0) + row_float(row.get("basin_C"), default=0.0)
    ) * (
        row_float(row.get("acidic_pressure"), default=0.0)
        + row_float(row.get("interface_support"), default=0.0)
        + row_float(row.get("metal_support"), default=0.0)
    ) / 3.0
    enriched["tail_x_crowding"] = row_float(row.get("basin_D"), default=0.0) * row_float(row.get("crowding_scaled"), default=0.0)
    enriched["chemistry_x_metal_or_disulfide"] = (
        row_float(row.get("basin_E"), default=0.0)
        * (row_float(row.get("metal_support"), default=0.0) + row_float(row.get("disulfide_support"), default=0.0))
        / 2.0
    )
    return enriched


def normalize_group_targets(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    grouped: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        grouped[str(row.get("group_key", ""))].append(row)
    output: list[dict[str, object]] = []
    for group_rows in grouped.values():
        raw = np.asarray([max(0.0, row_float(row.get("target_score"))) for row in group_rows], dtype=np.float64)
        if raw.sum() <= 0:
            raw = np.ones_like(raw)
        probabilities = raw / raw.sum()
        for row, probability in zip(group_rows, probabilities):
            enriched = add_interaction_features(row)
            enriched["target_occupancy"] = float(probability)
            output.append(enriched)
    return output


def build_occupancy_training_dataset() -> list[dict[str, object]]:
    selector_rows = build_selector_training_dataset()
    return normalize_group_targets(selector_rows)


def train_occupancy_model(rows: list[dict[str, object]], *, ridge_lambda: float = 1e-3, holdout_fold: int = 0) -> OccupancyModel:
    train_rows = [row for row in rows if row_int(row.get("fold_id")) != holdout_fold]
    if not train_rows:
        raise ValueError("Cannot train occupancy model: no training rows")
    x = np.asarray([[row_float(row.get(name)) for name in OCCUPANCY_FEATURE_NAMES] for row in train_rows], dtype=np.float64)
    y = np.asarray([row_float(row.get("target_occupancy")) for row in train_rows], dtype=np.float64)
    means = x.mean(axis=0)
    scales = x.std(axis=0)
    scales[scales < 1e-8] = 1.0
    z = (x - means) / scales
    design = np.concatenate([np.ones((z.shape[0], 1), dtype=np.float64), z], axis=1)
    penalty = np.eye(design.shape[1], dtype=np.float64) * ridge_lambda
    penalty[0, 0] = 0.0
    weights = np.linalg.solve(design.T @ design + penalty, design.T @ y)
    predictions = np.clip(design @ weights, 0.0, 1.0)
    residual_std = float(np.sqrt(np.mean((predictions - y) ** 2)))
    group_count = len({str(row.get("group_key", "")) for row in train_rows})
    return OccupancyModel(
        feature_names=list(OCCUPANCY_FEATURE_NAMES),
        weights=[float(value) for value in weights],
        means=[float(value) for value in means],
        scales=[float(value) for value in scales],
        residual_std=max(0.02, residual_std),
        training_rows=len(train_rows),
        training_groups=group_count,
        ridge_lambda=ridge_lambda,
        temperature=max(0.05, residual_std * 2.5),
    )


def save_model(model: OccupancyModel, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(model.to_json(), indent=2, sort_keys=True), encoding="utf-8")


def load_model(path: str | Path = DEFAULT_OCCUPANCY_MODEL) -> OccupancyModel:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return OccupancyModel(
        feature_names=list(payload["feature_names"]),
        weights=[float(value) for value in payload["weights"]],
        means=[float(value) for value in payload["means"]],
        scales=[float(value) for value in payload["scales"]],
        residual_std=float(payload.get("residual_std", 0.1)),
        training_rows=int(payload.get("training_rows", 0)),
        training_groups=int(payload.get("training_groups", 0)),
        ridge_lambda=float(payload.get("ridge_lambda", 0.0)),
        temperature=float(payload.get("temperature", 0.25)),
    )


def ensure_model(path: str | Path = DEFAULT_OCCUPANCY_MODEL) -> OccupancyModel:
    path = Path(path)
    if path.exists():
        return load_model(path)
    metadata = train_and_evaluate(out_dir=path.parent, model_path=path)
    _ = metadata
    return load_model(path)


def normalized_probabilities(scores: dict[str, float], temperature: float) -> dict[str, float]:
    values = np.asarray([scores.get(basin, 0.0) for basin in BASINS], dtype=np.float64)
    values = values / max(temperature, 1e-4)
    values = values - values.max()
    exp_values = np.exp(values)
    total = exp_values.sum()
    if total <= 0:
        return {basin: 1.0 / len(BASINS) for basin in BASINS}
    probs = exp_values / total
    return {basin: float(prob) for basin, prob in zip(BASINS, probs)}


def estimate_occupancy(
    *,
    sequence: str,
    preset: ContextPreset,
    model: OccupancyModel,
    candidate_rows: list[dict[str, object]] | None = None,
) -> tuple[dict[str, float], dict[str, object]]:
    sequence = clean_sequence(sequence)
    candidate_rows = candidate_rows or fallback_basin_rows(sequence, preset)
    raw_scores: dict[str, float] = {}
    candidate_scores: list[dict[str, object]] = []
    for row in candidate_rows:
        features = candidate_feature_dict(row, sequence=sequence, preset=preset)
        features = add_interaction_features(features)
        score = model.predict_score([row_float(features.get(name), default=0.0) for name in model.feature_names])
        basin = str(row.get("basin_id", ""))
        raw_scores[basin] = score
        candidate_scores.append(
            {
                "basin_id": basin,
                "raw_occupancy_score": score,
                "basin_role": row.get("basin_role", ""),
                "representative_basin_summary": row.get("representative_basin_summary", ""),
            }
        )
    probabilities = normalized_probabilities(raw_scores, model.temperature)
    top = max(probabilities.items(), key=lambda item: item[1])
    sorted_probs = sorted(probabilities.items(), key=lambda item: item[1], reverse=True)
    margin = sorted_probs[0][1] - sorted_probs[1][1] if len(sorted_probs) > 1 else sorted_probs[0][1]
    entropy = -sum(prob * math.log(prob + 1e-12) for prob in probabilities.values()) / math.log(len(BASINS))
    metadata = {
        "dominant_basin": top[0],
        "dominant_probability": top[1],
        "occupancy_margin": margin,
        "uncertainty_score": entropy,
        "support_calibration_score": max(0.0, min(1.0, 1.0 - entropy + margin)),
        "raw_candidate_scores": candidate_scores,
    }
    return probabilities, metadata


def kl_divergence(p: dict[str, float], q: dict[str, float]) -> float:
    return float(sum(p[basin] * math.log((p[basin] + 1e-12) / (q[basin] + 1e-12)) for basin in BASINS))


def js_divergence(p: dict[str, float], q: dict[str, float]) -> float:
    midpoint = {basin: 0.5 * (p[basin] + q[basin]) for basin in BASINS}
    return 0.5 * kl_divergence(p, midpoint) + 0.5 * kl_divergence(q, midpoint)


def rank_map(probabilities: dict[str, float]) -> dict[str, int]:
    return {basin: rank for rank, (basin, _) in enumerate(sorted(probabilities.items(), key=lambda item: item[1], reverse=True), start=1)}


def context_shift_explanation(
    *,
    sequence: str,
    reference: ContextPreset,
    preset: ContextPreset,
    reference_probs: dict[str, float],
    probs: dict[str, float],
) -> str:
    ref_effects = context_numeric_features(sequence, reference)
    effects = context_numeric_features(sequence, preset)
    deltas = {key: effects[key] - ref_effects.get(key, 0.0) for key in effects}
    drivers = sorted(deltas.items(), key=lambda item: abs(item[1]), reverse=True)
    basin_deltas = sorted(((basin, probs[basin] - reference_probs[basin]) for basin in BASINS), key=lambda item: abs(item[1]), reverse=True)
    parts: list[str] = []
    for key, delta in drivers[:4]:
        if abs(delta) < 0.05:
            continue
        direction = "increased" if delta > 0 else "decreased"
        label = key.replace("_", " ")
        parts.append(f"{label} {direction}")
    for basin, delta in basin_deltas[:2]:
        if abs(delta) < 0.02:
            continue
        direction = "up" if delta > 0 else "down"
        parts.append(f"basin {basin} {direction} {abs(delta):.2f}")
    return "; ".join(parts) if parts else "occupancy remains context-stable"


def compute_context_occupancy(
    *,
    sequence: str,
    context_ids: tuple[str, ...] = DEFAULT_CONTEXTS,
    model: OccupancyModel,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    presets = [build_context_imprint(context_id) for context_id in context_ids]
    reference = presets[0]
    reference_probs, reference_meta = estimate_occupancy(sequence=sequence, preset=reference, model=model)
    reference_rank = rank_map(reference_probs)
    rows: list[dict[str, object]] = []
    shift_rows: list[dict[str, object]] = []

    for preset in presets:
        probs, metadata = estimate_occupancy(sequence=sequence, preset=preset, model=model)
        ranks = rank_map(probs)
        total_shift = 0.5 * sum(abs(probs[basin] - reference_probs[basin]) for basin in BASINS)
        jsd = js_divergence(reference_probs, probs)
        rank_displacement = sum(abs(ranks[basin] - reference_rank[basin]) for basin in BASINS) / max(1, len(BASINS))
        top_swap = metadata["dominant_basin"] != reference_meta["dominant_basin"]
        csi = min(1.0, 0.45 * total_shift + 0.35 * (jsd / math.log(2.0)) + 0.15 * min(1.0, rank_displacement / 3.0) + 0.05 * int(top_swap))
        explanation = context_shift_explanation(
            sequence=sequence,
            reference=reference,
            preset=preset,
            reference_probs=reference_probs,
            probs=probs,
        )
        row = {
            "context_preset": preset.preset_id,
            "dominant_basin": metadata["dominant_basin"],
            "dominant_probability": metadata["dominant_probability"],
            "alternate_basin": sorted(probs.items(), key=lambda item: item[1], reverse=True)[1][0],
            "alternate_probability": sorted(probs.items(), key=lambda item: item[1], reverse=True)[1][1],
            "context_sensitivity_index": csi,
            "total_occupancy_shift": total_shift,
            "js_divergence": jsd,
            "kl_from_reference": kl_divergence(reference_probs, probs),
            "rank_displacement": rank_displacement,
            "top_basin_swap": top_swap,
            "uncertainty_score": metadata["uncertainty_score"],
            "support_calibration_score": metadata["support_calibration_score"],
            "shift_explanation": explanation,
        }
        for basin in BASINS:
            row[f"basin_{basin}_probability"] = probs[basin]
            row[f"basin_{basin}_delta_vs_reference"] = probs[basin] - reference_probs[basin]
        rows.append(row)
        for basin in BASINS:
            shift_rows.append(
                {
                    "context_preset": preset.preset_id,
                    "basin_id": basin,
                    "reference_probability": reference_probs[basin],
                    "context_probability": probs[basin],
                    "delta_vs_reference": probs[basin] - reference_probs[basin],
                    "reference_rank": reference_rank[basin],
                    "context_rank": ranks[basin],
                }
            )
    return rows, shift_rows


def plot_occupancy_bars(rows: list[dict[str, object]], out_path: Path) -> None:
    contexts = [str(row["context_preset"]) for row in rows]
    x = np.arange(len(contexts))
    bottom = np.zeros((len(contexts),), dtype=np.float64)
    colors = {"A": "#4d6f8f", "B": "#9a6f44", "C": "#5c8f5a", "D": "#8a5878", "E": "#777777"}
    fig, ax = plt.subplots(figsize=(max(7, len(contexts) * 1.4), 4.5))
    for basin in BASINS:
        values = np.asarray([row_float(row.get(f"basin_{basin}_probability")) for row in rows])
        ax.bar(x, values, bottom=bottom, label=f"Basin {basin}", color=colors[basin])
        bottom += values
    ax.set_xticks(x, labels=contexts, rotation=30, ha="right")
    ax.set_ylabel("Occupancy Probability")
    ax.set_ylim(0, 1)
    ax.set_title("Basin Occupancy By Context")
    ax.legend(ncol=len(BASINS), fontsize=8)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_delta_heatmap(rows: list[dict[str, object]], out_path: Path) -> None:
    matrix = np.asarray([[row_float(row.get(f"basin_{basin}_delta_vs_reference")) for basin in BASINS] for row in rows])
    fig, ax = plt.subplots(figsize=(6.5, max(3.5, len(rows) * 0.55)))
    image = ax.imshow(matrix, cmap="coolwarm", vmin=-max(0.05, abs(matrix).max()), vmax=max(0.05, abs(matrix).max()))
    ax.set_xticks(range(len(BASINS)), labels=[f"Basin {basin}" for basin in BASINS])
    ax.set_yticks(range(len(rows)), labels=[str(row["context_preset"]) for row in rows])
    ax.set_title("Occupancy Delta Vs Reference Context")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_csi(rows: list[dict[str, object]], out_path: Path) -> None:
    contexts = [str(row["context_preset"]) for row in rows]
    values = [row_float(row.get("context_sensitivity_index")) for row in rows]
    fig, ax = plt.subplots(figsize=(max(6, len(rows) * 1.25), 3.8))
    ax.bar(contexts, values, color="#6c7c59")
    ax.set_ylim(0, max(0.1, max(values) * 1.2))
    ax.set_ylabel("CSI")
    ax.set_title("Context Sensitivity Index")
    ax.tick_params(axis="x", labelrotation=30)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def write_occupancy_report(
    *,
    sequence: str,
    out_dir: Path,
    context_ids: tuple[str, ...] = DEFAULT_CONTEXTS,
    model_path: Path = DEFAULT_OCCUPANCY_MODEL,
    occupancy_mode: str = "auto",
) -> dict[str, object]:
    out_dir.mkdir(parents=True, exist_ok=True)
    if occupancy_mode not in {"auto", "model"}:
        raise ValueError("occupancy_mode must be 'auto' or 'model'")
    model = ensure_model(model_path) if occupancy_mode == "auto" else load_model(model_path)
    summary_rows, shift_rows = compute_context_occupancy(sequence=sequence, context_ids=context_ids, model=model)
    write_csv(out_dir / "basin_occupancy_summary.csv", summary_rows)
    write_csv(out_dir / "basin_occupancy_shifts.csv", shift_rows)
    plot_occupancy_bars(summary_rows, out_dir / "figures" / "basin_occupancy_by_context.png")
    plot_delta_heatmap(summary_rows, out_dir / "figures" / "occupancy_delta_heatmap.png")
    plot_csi(summary_rows, out_dir / "figures" / "context_sensitivity_index.png")
    metadata = {
        "sequence_length": len(clean_sequence(sequence)),
        "context_count": len(context_ids),
        "context_ids": list(context_ids),
        "model_path": str(model_path),
        "max_context_sensitivity_index": max(row_float(row.get("context_sensitivity_index")) for row in summary_rows) if summary_rows else 0.0,
        "mean_uncertainty_score": float(np.mean([row_float(row.get("uncertainty_score")) for row in summary_rows])) if summary_rows else 0.0,
        "summary_path": str(out_dir / "basin_occupancy_summary.csv"),
    }
    (out_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")
    return metadata


def evaluate_occupancy_model(rows: list[dict[str, object]], model: OccupancyModel, *, holdout_fold: int = 0) -> dict[str, object]:
    eval_rows = [row for row in rows if row_int(row.get("fold_id")) == holdout_fold]
    grouped: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in eval_rows:
        grouped[str(row.get("group_key", ""))].append(row)
    jsd_values: list[float] = []
    top_hits = 0
    top2_hits = 0
    top3_hits = 0
    brier_values: list[float] = []
    rank_displacements: list[float] = []
    for group in grouped.values():
        if len(group) < 2:
            continue
        target = {str(row.get("basin_id", "")): row_float(row.get("target_occupancy")) for row in group}
        scores = {
            str(row.get("basin_id", "")): model.predict_score([row_float(row.get(name)) for name in model.feature_names])
            for row in group
        }
        predicted = normalized_probabilities(scores, model.temperature)
        for basin in BASINS:
            target.setdefault(basin, 0.0)
            predicted.setdefault(basin, 0.0)
        jsd_values.append(js_divergence(target, predicted))
        target_ranked = [basin for basin, _ in sorted(target.items(), key=lambda item: item[1], reverse=True)]
        predicted_ranked = [basin for basin, _ in sorted(predicted.items(), key=lambda item: item[1], reverse=True)]
        target_top = target_ranked[0]
        predicted_top = predicted_ranked[0]
        top_hits += int(target_top == predicted_top)
        top2_hits += int(target_top in predicted_ranked[:2])
        top3_hits += int(target_top in predicted_ranked[:3])
        target_ranks = rank_map(target)
        predicted_ranks = rank_map(predicted)
        rank_displacements.append(
            sum(abs(target_ranks[basin] - predicted_ranks[basin]) for basin in BASINS) / len(BASINS)
        )
        brier_values.append(sum((predicted[basin] - target[basin]) ** 2 for basin in BASINS) / len(BASINS))
    group_count = max(1, len(grouped))
    return {
        "holdout_fold": holdout_fold,
        "eval_row_count": len(eval_rows),
        "eval_group_count": len(grouped),
        "top_basin_agreement": top_hits / group_count,
        "top2_basin_agreement": top2_hits / group_count,
        "top3_basin_agreement": top3_hits / group_count,
        "basin_swap_rate": 1.0 - (top_hits / group_count),
        "mean_rank_displacement": float(np.mean(rank_displacements)) if rank_displacements else 0.0,
        "mean_js_divergence": float(np.mean(jsd_values)) if jsd_values else 0.0,
        "mean_brier_score": float(np.mean(brier_values)) if brier_values else 0.0,
    }


def train_and_evaluate(
    *,
    out_dir: Path = DEFAULT_OCCUPANCY_OUT,
    model_path: Path = DEFAULT_OCCUPANCY_MODEL,
    ridge_lambda: float = 1e-3,
    holdout_fold: int = 0,
) -> dict[str, object]:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = build_occupancy_training_dataset()
    write_csv(out_dir / "occupancy_training_dataset.csv", rows)
    model = train_occupancy_model(rows, ridge_lambda=ridge_lambda, holdout_fold=holdout_fold)
    save_model(model, model_path)
    evaluation = evaluate_occupancy_model(rows, model, holdout_fold=holdout_fold)
    (out_dir / "occupancy_evaluation.json").write_text(json.dumps(evaluation, indent=2, sort_keys=True), encoding="utf-8")
    metadata = {
        "training_dataset_rows": len(rows),
        "training_groups": len({str(row.get("group_key", "")) for row in rows}),
        "model_path": str(model_path),
        "evaluation": evaluation,
    }
    (out_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")
    return metadata


def parse_contexts(value: str) -> tuple[str, ...]:
    if not value:
        return DEFAULT_CONTEXTS
    return tuple(part.strip() for part in value.split(",") if part.strip())


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train and run the PEG basin occupancy engine.")
    parser.add_argument("--train", action="store_true")
    input_group = parser.add_mutually_exclusive_group()
    input_group.add_argument("--sequence", type=str)
    input_group.add_argument("--fasta", type=Path)
    parser.add_argument("--contexts", type=str, default=",".join(DEFAULT_CONTEXTS))
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OCCUPANCY_OUT)
    parser.add_argument("--model-path", type=Path, default=DEFAULT_OCCUPANCY_MODEL)
    parser.add_argument("--ridge-lambda", type=float, default=1e-3)
    parser.add_argument("--holdout-fold", type=int, default=0)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    sequence = read_sequence(sequence=args.sequence, fasta=args.fasta)
    if args.train or not sequence:
        metadata = train_and_evaluate(
            out_dir=args.out_dir,
            model_path=args.model_path,
            ridge_lambda=args.ridge_lambda,
            holdout_fold=args.holdout_fold,
        )
        evaluation = metadata["evaluation"]
        print(
            "Done: "
            f"{metadata['training_dataset_rows']} occupancy examples, "
            f"top-basin={evaluation['top_basin_agreement']:.3f}, "
            f"mean JSD={evaluation['mean_js_divergence']:.4f}. "
            f"Model: {args.model_path}"
        )
        return 0

    metadata = write_occupancy_report(
        sequence=sequence,
        out_dir=args.out_dir,
        context_ids=parse_contexts(args.contexts),
        model_path=args.model_path,
    )
    print(
        f"Done: {metadata['context_count']} context occupancies, "
        f"max CSI={metadata['max_context_sensitivity_index']:.3f}. Output: {args.out_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
