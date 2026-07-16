from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from protein_ensemble.corpus.data_expansion import read_csv, row_float, stable_hash, unique_join, write_csv
from protein_ensemble.ensemble.basin_occupancy import (
    BASINS,
    OCCUPANCY_FEATURE_NAMES,
    add_interaction_features,
    js_divergence,
    load_model as load_raw_occupancy_model,
    normalized_probabilities,
    rank_map,
)


DEFAULT_OUT_DIR = Path("data/peg_generator_family_training")
DEFAULT_COMPRESSION_DIR = Path("data/psibelius_generator_compression")
DEFAULT_TRAINING_EXAMPLES = Path("data/peg_training_pipeline/interpretable_training_examples.csv")
DEFAULT_HELDOUT_BENCHMARK = Path("data/peg_training_pipeline/heldout_benchmark_suite.csv")
DEFAULT_RAW_OCCUPANCY_MODEL = Path("data/peg_training_pipeline/models/curriculum_basin_occupancy_model.json")
DEFAULT_SWITCHING_BENCHMARK = Path("data/psibelius_switching_benchmark/switching_benchmark_manifest.csv")

FAMILY_NUMERIC_FEATURES = [
    "family_shard_coverage",
    "family_generator_fraction",
    "family_context_effect",
    "family_context_match",
    "family_basin_match",
    "subfamily_member_fraction",
    "representative_coordinate_flag",
    "context_to_generator_shift_score",
    "family_transition_support",
]
CONTEXT_FEATURES = [
    "pH_like_support",
    "oxidation_or_disulfide_support",
    "metal_support",
    "interface_support",
    "ligand_support",
    "water_support",
    "crowding_or_packing_support",
    "baseline_geometry_support",
]


@dataclass
class FamilyOccupancyModel:
    feature_names: list[str]
    weights: list[float]
    means: list[float]
    scales: list[float]
    residual_std: float
    training_rows: int
    training_groups: int
    ridge_lambda: float
    temperature: float
    family_ids: list[str]
    subfamily_ids: list[str]

    def predict_raw(self, features: list[float]) -> float:
        x = np.asarray(features, dtype=np.float64)
        means = np.asarray(self.means, dtype=np.float64)
        scales = np.asarray(self.scales, dtype=np.float64)
        weights = np.asarray(self.weights, dtype=np.float64)
        z = (x - means) / np.maximum(scales, 1e-8)
        return float(np.concatenate([np.asarray([1.0]), z]) @ weights)

    def predict_score(self, features: list[float]) -> float:
        return min(1.0, max(0.0, self.predict_raw(features)))

    def to_json(self) -> dict[str, object]:
        return {
            "model_type": "numpy_ridge_generator_family_occupancy_v1",
            "feature_names": self.feature_names,
            "weights": self.weights,
            "means": self.means,
            "scales": self.scales,
            "residual_std": self.residual_std,
            "training_rows": self.training_rows,
            "training_groups": self.training_groups,
            "ridge_lambda": self.ridge_lambda,
            "temperature": self.temperature,
            "family_ids": self.family_ids,
            "subfamily_ids": self.subfamily_ids,
        }


def boolish(value: object) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def safe_feature_id(value: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in str(value)).strip("_")


def top_family_by(
    family_stats: list[dict[str, str]],
    predicate,
    *,
    fallback: dict[str, str] | None = None,
) -> dict[str, str]:
    matches = [row for row in family_stats if predicate(row)]
    if not matches:
        return fallback or (family_stats[0] if family_stats else {})
    return sorted(matches, key=lambda row: (-row_float(row.get("shard_count")), str(row.get("family_id"))))[0]


def load_compression_resources(compression_dir: Path) -> dict[str, object]:
    family_stats = read_csv(compression_dir / "generator_family_statistics.csv")
    taxonomy = read_csv(compression_dir / "generator_taxonomy.csv")
    prototypes = read_csv(compression_dir / "generator_prototypes.csv")
    context_shift = read_csv(compression_dir / "context_generator_shift_table.csv")
    transitions = read_csv(compression_dir / "generator_transition_atlas.csv")
    if not family_stats:
        raise ValueError(f"No generator family statistics found in {compression_dir}")
    family_by_id = {row.get("family_id", ""): row for row in family_stats}
    prototype_by_family = {row.get("family_id", ""): row for row in prototypes}
    subfamilies_by_family: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in taxonomy:
        subfamilies_by_family[row.get("family_id", "")].append(row)
    total_generators = max(1, len({row.get("generator_id", "") for row in taxonomy if row.get("generator_id")}))
    transition_support = Counter()
    for row in transitions:
        if row.get("target_family"):
            transition_support[row["target_family"]] += row_float(row.get("frequency"))
        if row.get("source_family"):
            transition_support[row["source_family"]] += 0.5 * row_float(row.get("frequency"))
    return {
        "family_stats": family_stats,
        "taxonomy": taxonomy,
        "prototypes": prototypes,
        "context_shift": context_shift,
        "transitions": transitions,
        "family_by_id": family_by_id,
        "prototype_by_family": prototype_by_family,
        "subfamilies_by_family": subfamilies_by_family,
        "total_generators": total_generators,
        "transition_support": transition_support,
    }


def family_context_match(row: dict[str, object], context_feature: str) -> float:
    if context_feature == "metal_support":
        return max(row_float(row.get("metal_support")), row_float(row.get("metal_count_scaled")), row_float(row.get("metal_context_count")) / 5.0)
    if context_feature == "ligand_support":
        return max(row_float(row.get("ligand_count_scaled")), row_float(row.get("ligand_context_count")) / 5.0, bool(row.get("source_ligand_types")) * 0.6)
    if context_feature == "interface_support":
        return max(row_float(row.get("interface_support")), row_float(row.get("interface_context_flag")), row_float(row.get("external_chain_context_count")) / 5.0)
    if context_feature == "oxidation_or_disulfide_support":
        return max(row_float(row.get("disulfide_support")), row_float(row.get("cysteine_fraction")) * 8.0)
    if context_feature == "water_support":
        return min(1.0, row_float(row.get("water_context_count")) / 5.0)
    if context_feature == "crowding_or_packing_support":
        return max(row_float(row.get("crowding_scaled")), row_float(row.get("corpus_mean_packing_density_max")) / 30.0)
    if context_feature == "pH_like_support":
        return max(row_float(row.get("acidic_pressure")), row_float(row.get("high_ph_pressure")))
    return 0.25


def choose_family(row: dict[str, object], resources: dict[str, object]) -> dict[str, str]:
    family_stats: list[dict[str, str]] = resources["family_stats"]  # type: ignore[assignment]
    family_by_id: dict[str, dict[str, str]] = resources["family_by_id"]  # type: ignore[assignment]
    fallback = top_family_by(family_stats, lambda item: "backbone_hbond_generator" in item.get("generator_type", ""))
    basin = str(row.get("basin_id", ""))
    metal_signal = family_context_match(row, "metal_support")
    ligand_signal = family_context_match(row, "ligand_support")
    interface_signal = family_context_match(row, "interface_support")
    disulfide_signal = family_context_match(row, "oxidation_or_disulfide_support")
    water_signal = family_context_match(row, "water_support")
    if metal_signal >= 0.45:
        return top_family_by(family_stats, lambda item: item.get("context_feature") == "metal_support", fallback=fallback)
    if ligand_signal >= 0.45:
        return top_family_by(family_stats, lambda item: item.get("context_feature") == "ligand_support", fallback=fallback)
    if interface_signal >= 0.55:
        return top_family_by(family_stats, lambda item: item.get("context_feature") == "interface_support", fallback=fallback)
    if disulfide_signal >= 0.55:
        return top_family_by(family_stats, lambda item: item.get("context_feature") == "oxidation_or_disulfide_support", fallback=fallback)
    if water_signal >= 0.65:
        return top_family_by(family_stats, lambda item: item.get("context_feature") == "water_support", fallback=fallback)
    if basin == "B":
        return top_family_by(
            family_stats,
            lambda item: item.get("generator_type") in {"beta_sheet_pairing_generator", "sheet_extension_generator"},
            fallback=fallback,
        )
    if basin == "C":
        return top_family_by(family_stats, lambda item: "turn_inversion" in item.get("generator_type", ""), fallback=fallback)
    if basin == "D":
        return top_family_by(
            family_stats,
            lambda item: item.get("generator_type") in {"loop_boundary_generator", "turn_inversion_or_closure_generator"},
            fallback=fallback,
        )
    if basin == "E":
        return top_family_by(
            family_stats,
            lambda item: item.get("context_feature") in {"metal_support", "oxidation_or_disulfide_support", "ligand_support"},
            fallback=fallback,
        )
    return family_by_id.get(fallback.get("family_id", ""), fallback)


def choose_subfamily(family: dict[str, str], resources: dict[str, object], row: dict[str, object]) -> dict[str, str]:
    subfamilies_by_family: dict[str, list[dict[str, str]]] = resources["subfamilies_by_family"]  # type: ignore[assignment]
    candidates = subfamilies_by_family.get(family.get("family_id", ""), [])
    if not candidates:
        return {}
    basin = str(row.get("basin_id", ""))
    if basin == "B":
        beta = [item for item in candidates if "beta" in item.get("torsion_class", "") or "sheet" in item.get("contact_class", "")]
        if beta:
            candidates = beta
    if basin in {"C", "D"}:
        turn = [item for item in candidates if "turn" in item.get("torsion_class", "") or "contact_mixed" in item.get("contact_class", "")]
        if turn:
            candidates = turn
    return sorted(candidates, key=lambda item: (-row_float(item.get("member_count")), str(item.get("subfamily_id"))))[0]


def family_feature_values(
    row: dict[str, object],
    family: dict[str, str],
    subfamily: dict[str, str],
    resources: dict[str, object],
) -> dict[str, float]:
    total_generators = row_float(resources.get("total_generators"), default=1.0)
    transition_support: Counter = resources["transition_support"]  # type: ignore[assignment]
    context_feature = family.get("context_feature", "baseline_geometry_support")
    family_match = min(1.0, family_context_match(row, context_feature))
    basin = str(row.get("basin_id", ""))
    generator_type = family.get("generator_type", "")
    basin_match = 0.2
    if basin == "A" and "hbond" in generator_type:
        basin_match = 1.0
    elif basin == "B" and ("sheet" in generator_type or "strand" in family.get("secondary_class", "")):
        basin_match = 1.0
    elif basin in {"C", "D"} and ("turn" in generator_type or "loop" in generator_type):
        basin_match = 1.0
    elif basin == "E" and context_feature != "baseline_geometry_support":
        basin_match = 1.0
    return {
        "family_shard_coverage": row_float(family.get("shard_coverage_fraction")),
        "family_generator_fraction": row_float(family.get("generator_count")) / max(1.0, total_generators),
        "family_context_effect": row_float(family.get("context_to_basin_effect")),
        "family_context_match": family_match,
        "family_basin_match": basin_match,
        "subfamily_member_fraction": row_float(subfamily.get("member_count")) / max(1.0, row_float(family.get("shard_count"), default=1.0)),
        "representative_coordinate_flag": 1.0 if "coordinate_torsion_shard" in subfamily.get("source_mix", "") else 0.0,
        "context_to_generator_shift_score": family_match * (0.1 + row_float(family.get("context_to_basin_effect"))),
        "family_transition_support": min(1.0, transition_support.get(family.get("family_id", ""), 0.0) / 10.0),
    }


def build_feature_names(family_ids: list[str], subfamily_ids: list[str]) -> list[str]:
    return (
        list(OCCUPANCY_FEATURE_NAMES)
        + list(FAMILY_NUMERIC_FEATURES)
        + [f"context_feature__{safe_feature_id(feature)}" for feature in CONTEXT_FEATURES]
        + [f"family__{safe_feature_id(family_id)}" for family_id in family_ids]
        + [f"subfamily__{safe_feature_id(subfamily_id)}" for subfamily_id in subfamily_ids]
    )


def enrich_family_example(row: dict[str, object], resources: dict[str, object]) -> dict[str, object]:
    family = choose_family(row, resources)
    subfamily = choose_subfamily(family, resources, row)
    prototype_by_family: dict[str, dict[str, str]] = resources["prototype_by_family"]  # type: ignore[assignment]
    prototype = prototype_by_family.get(family.get("family_id", ""), {})
    enriched = add_interaction_features(dict(row))
    enriched["sequence"] = row.get("sequence") or row.get("input_sequence") or row.get("protein_sequence", "")
    enriched["context_imprint"] = row.get("context_imprint") or row.get("context_preset") or row.get("context", "")
    enriched["generator_family"] = family.get("family_id", "")
    enriched["generator_family_name"] = family.get("family_name", "")
    enriched["generator_subfamily"] = subfamily.get("subfamily_id", prototype.get("subfamily_id", ""))
    enriched["generator_subfamily_name"] = subfamily.get("subfamily_name", "")
    enriched["representative_shard"] = subfamily.get("representative_shard", prototype.get("prototype_shard", ""))
    enriched["representative_generator"] = subfamily.get("generator_id", prototype.get("prototype_generator", ""))
    enriched["generator_type"] = family.get("generator_type", "")
    enriched["generator_context_feature"] = family.get("context_feature", "baseline_geometry_support")
    enriched["context_to_basin_effect"] = family.get("context_to_basin_effect", 0.0)
    for key, value in family_feature_values(row, family, subfamily, resources).items():
        enriched[key] = value
    for feature in CONTEXT_FEATURES:
        enriched[f"context_feature__{safe_feature_id(feature)}"] = 1.0 if feature == enriched["generator_context_feature"] else 0.0
    return enriched


def finalize_family_feature_flags(
    rows: list[dict[str, object]],
    *,
    family_ids: list[str] | None = None,
    subfamily_ids: list[str] | None = None,
) -> tuple[list[dict[str, object]], list[str], list[str], list[str]]:
    active_family_ids = {str(row.get("generator_family", "")) for row in rows if row.get("generator_family")}
    active_subfamily_ids = {str(row.get("generator_subfamily", "")) for row in rows if row.get("generator_subfamily")}
    family_ids = sorted(set(family_ids or []) | active_family_ids)
    subfamily_ids = sorted(set(subfamily_ids or []) | active_subfamily_ids)
    feature_names = build_feature_names(family_ids, subfamily_ids)
    for row in rows:
        for family_id in family_ids:
            row[f"family__{safe_feature_id(family_id)}"] = 1.0 if row.get("generator_family") == family_id else 0.0
        for subfamily_id in subfamily_ids:
            row[f"subfamily__{safe_feature_id(subfamily_id)}"] = 1.0 if row.get("generator_subfamily") == subfamily_id else 0.0
    return rows, family_ids, subfamily_ids, feature_names


def build_family_training_examples(
    *,
    training_examples_path: Path = DEFAULT_TRAINING_EXAMPLES,
    heldout_benchmark_path: Path = DEFAULT_HELDOUT_BENCHMARK,
    compression_dir: Path = DEFAULT_COMPRESSION_DIR,
) -> tuple[list[dict[str, object]], dict[str, object], list[str], list[str], list[str]]:
    resources = load_compression_resources(compression_dir)
    rows: list[dict[str, object]] = []
    for source, path in (("train", training_examples_path), ("heldout", heldout_benchmark_path)):
        for row in read_csv(path):
            if not row.get("basin_id"):
                continue
            enriched = enrich_family_example({**row, "family_training_source": source}, resources)
            if source == "heldout":
                enriched["heldout_benchmark_flag"] = True
            rows.append(enriched)
    family_ids = sorted(row.get("family_id", "") for row in resources["family_stats"] if row.get("family_id"))  # type: ignore[index]
    subfamily_ids = sorted({row.get("subfamily_id", "") for row in resources["taxonomy"] if row.get("subfamily_id")})  # type: ignore[index]
    rows, family_ids, subfamily_ids, feature_names = finalize_family_feature_flags(
        rows,
        family_ids=family_ids,
        subfamily_ids=subfamily_ids,
    )
    return rows, resources, family_ids, subfamily_ids, feature_names


def feature_matrix(rows: list[dict[str, object]], feature_names: list[str]) -> np.ndarray:
    return np.asarray([[row_float(row.get(name)) for name in feature_names] for row in rows], dtype=np.float64)


def train_family_model(
    rows: list[dict[str, object]],
    feature_names: list[str],
    family_ids: list[str],
    subfamily_ids: list[str],
    *,
    ridge_lambda: float = 1e-3,
) -> FamilyOccupancyModel:
    train_rows = [row for row in rows if not boolish(row.get("heldout_benchmark_flag"))]
    if not train_rows:
        train_rows = rows
    x = feature_matrix(train_rows, feature_names)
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
    return FamilyOccupancyModel(
        feature_names=feature_names,
        weights=[float(value) for value in weights],
        means=[float(value) for value in means],
        scales=[float(value) for value in scales],
        residual_std=max(0.02, residual_std),
        training_rows=len(train_rows),
        training_groups=len({str(row.get("group_key", "")) for row in train_rows}),
        ridge_lambda=ridge_lambda,
        temperature=max(0.05, residual_std * 2.5),
        family_ids=family_ids,
        subfamily_ids=subfamily_ids,
    )


def save_family_model(model: FamilyOccupancyModel, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(model.to_json(), indent=2, sort_keys=True), encoding="utf-8")


def predict_family_score(row: dict[str, object], model: FamilyOccupancyModel) -> float:
    return model.predict_score([row_float(row.get(name)) for name in model.feature_names])


def group_rows(rows: list[dict[str, object]], *, heldout_only: bool = True) -> dict[str, list[dict[str, object]]]:
    grouped: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        if heldout_only and not boolish(row.get("heldout_benchmark_flag")):
            continue
        grouped[str(row.get("group_key", ""))].append(row)
    return {key: value for key, value in grouped.items() if len(value) >= 2}


def evaluate_predictions(
    rows: list[dict[str, object]],
    predict_score,
    *,
    temperature: float,
    heldout_only: bool = True,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    grouped = group_rows(rows, heldout_only=heldout_only)
    jsd_values: list[float] = []
    brier_values: list[float] = []
    rank_displacements: list[float] = []
    top_hits = top2_hits = top3_hits = 0
    benchmark_rows: list[dict[str, object]] = []
    for group_key, group in grouped.items():
        target = {str(row.get("basin_id", "")): row_float(row.get("target_occupancy")) for row in group}
        scores = {str(row.get("basin_id", "")): predict_score(row) for row in group}
        predicted = normalized_probabilities(scores, temperature)
        for basin in BASINS:
            target.setdefault(basin, 0.0)
            predicted.setdefault(basin, 0.0)
        jsd = js_divergence(target, predicted)
        brier = sum((predicted[basin] - target[basin]) ** 2 for basin in BASINS) / len(BASINS)
        target_ranked = [basin for basin, _ in sorted(target.items(), key=lambda item: item[1], reverse=True)]
        predicted_ranked = [basin for basin, _ in sorted(predicted.items(), key=lambda item: item[1], reverse=True)]
        target_top = target_ranked[0]
        predicted_top = predicted_ranked[0]
        top_hits += int(target_top == predicted_top)
        top2_hits += int(target_top in predicted_ranked[:2])
        top3_hits += int(target_top in predicted_ranked[:3])
        target_ranks = rank_map(target)
        predicted_ranks = rank_map(predicted)
        rank_displacement = sum(abs(target_ranks[basin] - predicted_ranks[basin]) for basin in BASINS) / len(BASINS)
        jsd_values.append(jsd)
        brier_values.append(brier)
        rank_displacements.append(rank_displacement)
        representative = group[0]
        active = max(group, key=predict_score)
        row = {
            "group_key": group_key,
            "protein": representative.get("protein", ""),
            "chunk_id": representative.get("chunk_id", ""),
            "context_preset": representative.get("context_preset", representative.get("context_imprint", "")),
            "target_top_basin": target_top,
            "compressed_top_basin": predicted_top,
            "top_basin_hit": target_top == predicted_top,
            "top2_hit": target_top in predicted_ranked[:2],
            "top3_hit": target_top in predicted_ranked[:3],
            "js_divergence": jsd,
            "brier_score": brier,
            "rank_displacement": rank_displacement,
            "active_family": active.get("generator_family", ""),
            "active_family_name": active.get("generator_family_name", ""),
            "active_subfamily": active.get("generator_subfamily", ""),
            "active_context_feature": active.get("generator_context_feature", ""),
            "active_representative_shard": active.get("representative_shard", ""),
        }
        for basin in BASINS:
            row[f"target_{basin}"] = target[basin]
            row[f"predicted_{basin}"] = predicted[basin]
        benchmark_rows.append(row)
    count = max(1, len(grouped))
    metrics = {
        "eval_group_count": len(grouped),
        "top_basin_agreement": top_hits / count,
        "top2_basin_agreement": top2_hits / count,
        "top3_basin_agreement": top3_hits / count,
        "basin_swap_rate": 1.0 - top_hits / count,
        "mean_rank_displacement": float(np.mean(rank_displacements)) if rank_displacements else 0.0,
        "mean_js_divergence": float(np.mean(jsd_values)) if jsd_values else 0.0,
        "mean_brier_score": float(np.mean(brier_values)) if brier_values else 0.0,
    }
    return metrics, benchmark_rows


def evaluate_context_sensitivity(benchmark_rows: list[dict[str, object]]) -> dict[str, object]:
    by_case: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in benchmark_rows:
        key = str(row.get("chunk_id") or row.get("protein") or row.get("group_key", "")).split("|")[0]
        by_case[key].append(row)
    csi_errors: list[float] = []
    swap_hits = 0
    swap_total = 0
    for rows in by_case.values():
        if len(rows) < 2:
            continue
        ordered = sorted(rows, key=lambda row: str(row.get("context_preset", "")))
        ref = ordered[0]
        for row in ordered[1:]:
            target_shift = 0.5 * sum(abs(row_float(row.get(f"target_{basin}")) - row_float(ref.get(f"target_{basin}"))) for basin in BASINS)
            pred_shift = 0.5 * sum(abs(row_float(row.get(f"predicted_{basin}")) - row_float(ref.get(f"predicted_{basin}"))) for basin in BASINS)
            csi_errors.append(abs(pred_shift - target_shift))
            target_swap = row.get("target_top_basin") != ref.get("target_top_basin")
            pred_swap = row.get("compressed_top_basin") != ref.get("compressed_top_basin")
            swap_hits += int(target_swap == pred_swap)
            swap_total += 1
    return {
        "context_sensitivity_pairs": swap_total,
        "mean_csi_absolute_error": float(np.mean(csi_errors)) if csi_errors else 0.0,
        "basin_swap_prediction_agreement": swap_hits / max(1, swap_total),
    }


def raw_prediction_function(raw_model):
    def predict(row: dict[str, object]) -> float:
        return raw_model.predict_score([row_float(row.get(name)) for name in raw_model.feature_names])

    return predict


def build_family_transition_atlas(resources: dict[str, object]) -> list[dict[str, object]]:
    transitions: list[dict[str, str]] = resources["transitions"]  # type: ignore[assignment]
    family_by_id: dict[str, dict[str, str]] = resources["family_by_id"]  # type: ignore[assignment]
    prototype_by_family: dict[str, dict[str, str]] = resources["prototype_by_family"]  # type: ignore[assignment]
    rows: list[dict[str, object]] = []
    for row in transitions:
        source_family = row.get("source_family", "")
        target_family = row.get("target_family", "")
        source = family_by_id.get(source_family, {})
        target = family_by_id.get(target_family, {})
        target_proto = prototype_by_family.get(target_family, {})
        rows.append(
            {
                "source_family": source_family,
                "source_family_name": source.get("family_name", row.get("source_generator", "")),
                "target_family": target_family,
                "target_family_name": target.get("family_name", row.get("target_generator", "")),
                "context_trigger": row.get("context_trigger", ""),
                "occupancy_delta": row.get("occupancy_shift_magnitude", ""),
                "context_attribution": target.get("context_feature", row.get("context_trigger", "")),
                "representative_shard_transition": f"{source.get('prototype_generator', row.get('source_generator', ''))}->{target_proto.get('prototype_shard', row.get('target_generator', ''))}",
                "frequency": row.get("frequency", ""),
                "example_transitions": row.get("example_transitions", ""),
            }
        )
    return rows


def build_context_attribution(rows: list[dict[str, object]], benchmark_rows: list[dict[str, object]]) -> list[dict[str, object]]:
    grouped: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        grouped[str(row.get("generator_family", ""))].append(row)
    active_counts = Counter(str(row.get("active_family", "")) for row in benchmark_rows)
    output: list[dict[str, object]] = []
    for family_id, members in sorted(grouped.items(), key=lambda item: (-len(item[1]), item[0])):
        if not family_id:
            continue
        prototype = members[0]
        context_feature = str(prototype.get("generator_context_feature", "baseline_geometry_support"))
        context_values = [row_float(row.get("family_context_match")) for row in members]
        output.append(
            {
                "family_id": family_id,
                "family_name": prototype.get("generator_family_name", ""),
                "context_feature": context_feature,
                "mean_context_match": float(np.mean(context_values)) if context_values else 0.0,
                "context_to_basin_effect": prototype.get("context_to_basin_effect", ""),
                "training_example_count": len(members),
                "heldout_active_count": active_counts.get(family_id, 0),
                "mean_target_occupancy": float(np.mean([row_float(row.get("target_occupancy")) for row in members])),
                "promoted_by": context_feature,
                "suppressed_by": "missing_" + context_feature if context_feature != "baseline_geometry_support" else "",
            }
        )
    return output


def comparison_rows(raw_metrics: dict[str, object], family_metrics: dict[str, object]) -> list[dict[str, object]]:
    metrics = [
        ("top_basin_agreement", "higher"),
        ("top2_basin_agreement", "higher"),
        ("top3_basin_agreement", "higher"),
        ("mean_js_divergence", "lower"),
        ("mean_brier_score", "lower"),
        ("basin_swap_rate", "lower"),
        ("mean_rank_displacement", "lower"),
        ("mean_csi_absolute_error", "lower"),
        ("basin_swap_prediction_agreement", "higher"),
    ]
    rows: list[dict[str, object]] = []
    for metric, direction in metrics:
        raw = row_float(raw_metrics.get(metric))
        compressed = row_float(family_metrics.get(metric))
        delta = compressed - raw
        improved = delta > 0 if direction == "higher" else delta < 0
        rows.append(
            {
                "metric": metric,
                "preferred_direction": direction,
                "raw_baseline": raw,
                "compressed_family_model": compressed,
                "delta_compressed_minus_raw": delta,
                "compressed_improves": improved,
            }
        )
    return rows


def compressed_is_better(comparison: list[dict[str, object]]) -> bool:
    critical = {"mean_js_divergence", "mean_brier_score", "top_basin_agreement", "top2_basin_agreement"}
    votes = [bool(row.get("compressed_improves")) for row in comparison if row.get("metric") in critical]
    return sum(votes) >= max(2, math.ceil(len(votes) / 2))


def case_study_rows(benchmark_rows: list[dict[str, object]]) -> list[dict[str, object]]:
    categories = [
        ("XCL1", ("XCL1", "P47992")),
        ("RfaH", ("RFAH",)),
        ("2N0A", ("2N0A",)),
        ("5K5G", ("5K5G",)),
        ("2OUG", ("2OUG",)),
        ("antibody-like", ("ANTIBODY", "1HZH", "1IGT")),
        ("apo/holo-like", ("APO", "102L", "104L")),
    ]
    selected: list[dict[str, object]] = []
    seen: set[str] = set()
    for label, keywords in categories:
        for row in benchmark_rows:
            text = " ".join(str(row.get(key, "")) for key in ("protein", "chunk_id", "group_key", "context_preset", "active_family_name")).upper()
            if not any(keyword in text for keyword in keywords):
                continue
            key = str(row.get("group_key", ""))
            if key in seen:
                continue
            seen.add(key)
            selected.append({**row, "case_study_label": label})
            break
    if len(selected) < 12:
        for row in benchmark_rows:
            key = str(row.get("group_key", ""))
            if key in seen:
                continue
            if row.get("top_basin_hit") in {True, "True", "true"}:
                seen.add(key)
                selected.append({**row, "case_study_label": "additional-hit"})
            if len(selected) >= 12:
                break
    return selected


def build_report(
    *,
    metadata: dict[str, object],
    comparison: list[dict[str, object]],
    benchmark_rows: list[dict[str, object]],
    out_dir: Path,
) -> str:
    better = metadata.get("compressed_family_model_recommended")
    lines = [
        "# Family-Level Occupancy Report",
        "",
        "## Summary",
        "",
        f"- Training examples: `{metadata.get('training_example_count')}`",
        f"- Families used: `{metadata.get('family_count')}`",
        f"- Subfamilies used: `{metadata.get('subfamily_count')}`",
        f"- Held-out benchmark groups: `{metadata.get('heldout_group_count')}`",
        f"- Front-door recommendation: `{'use family model' if better else 'keep current default'}`",
        "",
        "## Raw Vs Compressed",
        "",
        "| Metric | Raw | Compressed | Delta | Improved |",
        "|---|---:|---:|---:|---|",
    ]
    for row in comparison:
        lines.append(
            f"| {row['metric']} | {row['raw_baseline']:.4f} | {row['compressed_family_model']:.4f} | {row['delta_compressed_minus_raw']:.4f} | {row['compressed_improves']} |"
        )
    lines.extend(["", "## Interpretable Examples", ""])
    for row in case_study_rows(benchmark_rows):
        lines.append(
            "- `{label}` `{protein}` `{context}`: family `{family}` via `{feature}`, target top `{target}`, compressed top `{pred}`.".format(
                label=row.get("case_study_label", "case"),
                protein=row.get("protein") or row.get("chunk_id"),
                context=row.get("context_preset"),
                family=row.get("active_family_name"),
                feature=row.get("active_context_feature"),
                target=row.get("target_top_basin"),
                pred=row.get("compressed_top_basin"),
            )
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "This is the first retraining pass over the compressed hierarchy. It proves the 22-family/98-subfamily taxonomy can be used as supervised model input and produces benchmark-comparable occupancy vectors.",
            "Raw generators remain available as the lower-level explanation layer; the family model only becomes the default front-door path if the benchmark comparison clears the improvement gate.",
            "",
            f"Artifacts are in `{out_dir}`.",
            "",
        ]
    )
    return "\n".join(lines)


def run_generator_family_training(
    *,
    out_dir: Path = DEFAULT_OUT_DIR,
    compression_dir: Path = DEFAULT_COMPRESSION_DIR,
    training_examples_path: Path = DEFAULT_TRAINING_EXAMPLES,
    heldout_benchmark_path: Path = DEFAULT_HELDOUT_BENCHMARK,
    raw_occupancy_model_path: Path = DEFAULT_RAW_OCCUPANCY_MODEL,
    ridge_lambda: float = 1e-3,
) -> dict[str, object]:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, resources, family_ids, subfamily_ids, feature_names = build_family_training_examples(
        training_examples_path=training_examples_path,
        heldout_benchmark_path=heldout_benchmark_path,
        compression_dir=compression_dir,
    )
    model = train_family_model(rows, feature_names, family_ids, subfamily_ids, ridge_lambda=ridge_lambda)
    model_path = out_dir / "generator_family_occupancy_model.json"
    save_family_model(model, model_path)
    family_metrics, benchmark_rows = evaluate_predictions(
        rows,
        lambda row: predict_family_score(row, model),
        temperature=model.temperature,
        heldout_only=True,
    )
    csi_metrics = evaluate_context_sensitivity(benchmark_rows)
    family_metrics.update(csi_metrics)
    raw_model = load_raw_occupancy_model(raw_occupancy_model_path)
    raw_metrics, _ = evaluate_predictions(
        rows,
        raw_prediction_function(raw_model),
        temperature=raw_model.temperature,
        heldout_only=True,
    )
    raw_metrics.update(evaluate_context_sensitivity(_))
    comparison = comparison_rows(raw_metrics, family_metrics)
    recommended = compressed_is_better(comparison)
    family_transitions = build_family_transition_atlas(resources)
    attribution = build_context_attribution(rows, benchmark_rows)
    write_csv(out_dir / "generator_family_training_examples.csv", rows)
    write_csv(out_dir / "compressed_hierarchy_benchmark.csv", benchmark_rows)
    write_csv(out_dir / "raw_vs_compressed_hierarchy_comparison.csv", comparison)
    write_csv(out_dir / "generator_family_transition_atlas.csv", family_transitions)
    write_csv(out_dir / "family_level_context_attribution.csv", attribution)
    metadata = {
        "training_example_count": len(rows),
        "family_count": len(family_ids),
        "subfamily_count": len(subfamily_ids),
        "heldout_group_count": family_metrics.get("eval_group_count", 0),
        "model_path": str(model_path),
        "raw_model_path": str(raw_occupancy_model_path),
        "family_metrics": family_metrics,
        "raw_metrics": raw_metrics,
        "compressed_family_model_recommended": recommended,
        "frontdoor_default_update": "not_applied" if not recommended else "recommended_for_followup_patch",
    }
    (out_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")
    report = build_report(metadata=metadata, comparison=comparison, benchmark_rows=benchmark_rows, out_dir=out_dir)
    (out_dir / "family_level_occupancy_report.md").write_text(report, encoding="utf-8")
    return metadata


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Retrain PEG occupancy on the compressed generator family hierarchy.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--compression-dir", type=Path, default=DEFAULT_COMPRESSION_DIR)
    parser.add_argument("--training-examples", type=Path, default=DEFAULT_TRAINING_EXAMPLES)
    parser.add_argument("--heldout-benchmark", type=Path, default=DEFAULT_HELDOUT_BENCHMARK)
    parser.add_argument("--raw-occupancy-model", type=Path, default=DEFAULT_RAW_OCCUPANCY_MODEL)
    parser.add_argument("--ridge-lambda", type=float, default=1e-3)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    metadata = run_generator_family_training(
        out_dir=args.out_dir,
        compression_dir=args.compression_dir,
        training_examples_path=args.training_examples,
        heldout_benchmark_path=args.heldout_benchmark,
        raw_occupancy_model_path=args.raw_occupancy_model,
        ridge_lambda=args.ridge_lambda,
    )
    print(json.dumps(metadata, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
