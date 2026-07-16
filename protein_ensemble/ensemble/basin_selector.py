from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from protein_ensemble.ensemble.context_presets import ContextPreset, PRESETS, build_context_imprint
from protein_ensemble.ensemble.torsion_path_sampler import row_float, row_int, safe_id


DEFAULT_MODEL_PATH = Path("data/peg_basin_selector/basin_ranker_model.json")
DEFAULT_TRAINING_OUT = Path("data/peg_basin_selector")
DEFAULT_GENERATED_TABLES = (
    Path("data/psibelius_torsion_sampler/generated_structures.csv"),
    Path("data/psibelius_torsion_sampler_xcl1/generated_structures.csv"),
)
DEFAULT_ACCEPTANCE_TABLES = (
    Path("data/psibelius_physics_refinement/ensemble_acceptance.csv"),
    Path("data/psibelius_physics_refinement_xcl1/ensemble_acceptance.csv"),
)
DEFAULT_PROPAGATION_TABLES = (
    Path("data/psibelius_ensemble_demo/propagation_summary.csv"),
    Path("data/psibelius_ensemble_demo_xcl1/propagation_summary.csv"),
)
DEFAULT_SENSITIVE_TABLES = (
    Path("data/psibelius_ensemble_demo/transition_sensitive_sites.csv"),
    Path("data/psibelius_ensemble_demo_xcl1/transition_sensitive_sites.csv"),
)
DEFAULT_SWITCHABILITY_TABLE = Path("data/switchability/switchability_scores.csv")

FEATURE_NAMES = [
    "log_length",
    "cysteine_fraction",
    "histidine_fraction",
    "proline_fraction",
    "glycine_fraction",
    "charged_fraction",
    "acidic_fraction",
    "basic_fraction",
    "hydrophobic_fraction",
    "polar_fraction",
    "metal_ligating_fraction",
    "aromatic_fraction",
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
    "basin_A",
    "basin_B",
    "basin_C",
    "basin_D",
    "basin_E",
    "basin_priority_scaled",
    "template_occupancy",
    "template_diversity",
    "template_context_plausibility",
    "template_physical_plausibility",
    "template_rank_score",
    "template_rank_inverse",
    "propagation_confidence",
    "basin_b_probability",
    "affected_residue_scaled",
    "cascade_length_scaled",
    "context_trigger_scaled",
    "sensitive_residue_fraction",
    "boundary_sensitive_fraction",
    "mean_sensitive_torsion_scaled",
    "mean_sensitive_context_scaled",
    "switchability_score",
    "context_dependence_score",
    "misfold_like_score",
]


@dataclass
class BasinRanker:
    feature_names: list[str]
    weights: list[float]
    means: list[float]
    scales: list[float]
    residual_std: float
    training_rows: int
    training_groups: int
    ridge_lambda: float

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
            "model_type": "numpy_ridge_basin_ranker_v1",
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


def sequence_features(sequence: str) -> dict[str, float]:
    sequence = clean_sequence(sequence)
    length = max(1, len(sequence))
    return {
        "length": float(len(sequence)),
        "log_length": math.log1p(len(sequence)) / math.log(1001.0),
        "cysteine_fraction": sequence.count("C") / length,
        "histidine_fraction": sequence.count("H") / length,
        "proline_fraction": sequence.count("P") / length,
        "glycine_fraction": sequence.count("G") / length,
        "charged_fraction": sum(sequence.count(aa) for aa in "DEKRH") / length,
        "acidic_fraction": sum(sequence.count(aa) for aa in "DE") / length,
        "basic_fraction": sum(sequence.count(aa) for aa in "KRH") / length,
        "hydrophobic_fraction": sum(sequence.count(aa) for aa in "AILMFWVY") / length,
        "polar_fraction": sum(sequence.count(aa) for aa in "STNQCY") / length,
        "metal_ligating_fraction": sum(sequence.count(aa) for aa in "CHDE") / length,
        "aromatic_fraction": sum(sequence.count(aa) for aa in "FWYH") / length,
    }


def context_numeric_features(sequence: str, preset: ContextPreset) -> dict[str, float]:
    seq = sequence_features(sequence)
    oxidizing = 1.0 if "oxid" in preset.redox_state else 0.0
    mixed = 1.0 if "mixed" in preset.redox_state else 0.0
    crowding_map = {"low": 0.15, "moderate": 0.45, "protein_rich": 0.75, "high": 0.85, "very_high": 1.0}
    crowding = crowding_map.get(preset.crowding, 0.55)
    interface = 0.0 if preset.partner_chain_assumption in {"", "none"} else 1.0
    membrane = 0.0 if preset.membrane_assumption in {"", "none"} else 1.0
    acidic_pressure = max(0.0, (7.0 - preset.pH) / 2.5) * (0.55 + seq["charged_fraction"])
    high_ph_pressure = max(0.0, (preset.pH - 8.0) / 2.0) * (0.45 + seq["basic_fraction"])
    disulfide_support = (1.0 if oxidizing else 0.25 + 0.35 * mixed) * min(1.0, seq["cysteine_fraction"] * 80.0)
    metal_support = min(1.0, len(preset.metals) / 2.0) * min(1.0, seq["metal_ligating_fraction"] * 8.0)
    interface_support = interface * (0.35 + 0.65 * min(1.0, seq["charged_fraction"] + seq["hydrophobic_fraction"]))
    membrane_support = membrane * min(1.0, seq["hydrophobic_fraction"] * 2.5)
    return {
        "pH_scaled": max(0.0, min(1.0, (preset.pH - 4.0) / 6.0)),
        "ionic_strength_scaled": max(0.0, min(1.0, preset.ionic_strength_mM / 250.0)),
        "oxidizing_flag": oxidizing,
        "mixed_redox_flag": mixed,
        "metal_count_scaled": min(1.0, len(preset.metals) / 3.0),
        "ligand_count_scaled": min(1.0, len(preset.ligands) / 3.0),
        "interface_context_flag": interface,
        "membrane_context_flag": membrane,
        "antibody_context_flag": 0.0 if preset.antibody_mode in {"", "none"} else 1.0,
        "crowding_scaled": crowding,
        "acidic_pressure": min(1.0, acidic_pressure),
        "high_ph_pressure": min(1.0, high_ph_pressure),
        "disulfide_support": min(1.0, disulfide_support),
        "metal_support": min(1.0, metal_support),
        "interface_support": min(1.0, interface_support),
        "membrane_support": min(1.0, membrane_support),
    }


def context_compatibility_proxy(row: dict[str, object], preset: ContextPreset, sequence: str) -> float:
    basin = str(row.get("basin_id", ""))
    role = str(row.get("basin_role", "")).lower()
    summary = str(row.get("representative_basin_summary", "")).lower()
    effects = context_numeric_features(sequence, preset)
    score = 0.50 * row_float(row.get("context_plausibility"), default=0.62)
    if basin == "A":
        score += 0.15
    if basin == "B" or "alternate" in role:
        score += 0.09 + 0.12 * effects["acidic_pressure"] + 0.10 * effects["interface_support"]
    if basin == "C" or "intermediate" in role:
        score += 0.06 + 0.10 * effects["acidic_pressure"] + 0.12 * effects["metal_support"]
    if basin in {"D", "E"} or "tail" in role:
        score += 0.03 + 0.08 * effects["crowding_scaled"]
    if "beta" in summary:
        score += 0.08 * (effects["interface_support"] + effects["crowding_scaled"]) / 2.0
    if "turn" in summary or "boundary" in summary:
        score += 0.08 * (effects["acidic_pressure"] + effects["metal_support"]) / 2.0
    score += 0.07 * effects["disulfide_support"] + 0.06 * effects["metal_support"] + 0.04 * effects["membrane_support"]
    return min(1.0, max(0.0, score))


def status_weight(status: str) -> float:
    if status == "accepted_clean":
        return 1.0
    if status == "accepted_but_needs_refinement":
        return 0.82
    if status == "rejected_clashing":
        return 0.04
    return 0.0


def basin_priority(basin_id: str) -> int:
    return {"A": 0, "B": 1, "C": 2, "D": 3, "E": 4}.get(basin_id, 5)


def stable_group_key(row: dict[str, object], preset_id: str) -> str:
    return "|".join(
        [
            str(row.get("chunk_id", "")),
            str(row.get("state_pair", "")),
            preset_id,
        ]
    )


def fold_id_for_group(group_key: str, folds: int = 5) -> int:
    digest = hashlib.sha1(group_key.encode("utf-8")).hexdigest()
    return int(digest[:8], 16) % folds


def load_generated_rows(paths: tuple[Path, ...]) -> dict[str, dict[str, str]]:
    rows: dict[str, dict[str, str]] = {}
    for path in paths:
        for row in read_csv(path):
            ensemble_id = row.get("ensemble_id", "")
            if ensemble_id:
                rows.setdefault(ensemble_id, row)
    return rows


def load_acceptance_rows(paths: tuple[Path, ...]) -> dict[str, dict[str, str]]:
    rows: dict[str, dict[str, str]] = {}
    for path in paths:
        for row in read_csv(path):
            ensemble_id = row.get("ensemble_id", "")
            if ensemble_id:
                rows[ensemble_id] = row
    return rows


def load_propagation_features(paths: tuple[Path, ...]) -> dict[tuple[str, str], dict[str, float]]:
    features: dict[tuple[str, str], dict[str, float]] = {}
    for path in paths:
        for row in read_csv(path):
            key = (row.get("chunk_id", ""), row.get("state_pair", ""))
            if not all(key):
                continue
            features[key] = {
                "propagation_confidence": row_float(row.get("confidence_score")),
                "basin_b_probability": row_float(row.get("basin_b_probability")),
                "affected_residue_scaled": min(1.0, row_float(row.get("affected_residue_count")) / 120.0),
                "cascade_length_scaled": min(1.0, row_float(row.get("cascade_length")) / 30.0),
                "context_trigger_scaled": max(-1.0, min(1.0, row_float(row.get("context_trigger_delta")) / 80.0)),
            }
    return features


def load_sensitive_features(paths: tuple[Path, ...]) -> dict[tuple[str, str], dict[str, float]]:
    grouped: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for path in paths:
        for row in read_csv(path):
            key = (row.get("chunk_id", ""), row.get("state_pair", ""))
            if all(key):
                grouped[key].append(row)
    features: dict[tuple[str, str], dict[str, float]] = {}
    for key, rows in grouped.items():
        roles = ";".join(row.get("sensitive_roles", "") for row in rows)
        length_hint = max(1.0, max(row_float(row.get("residue_position")) for row in rows) - min(row_float(row.get("residue_position")) for row in rows) + 1.0)
        torsions = [row_float(row.get("mean_torsion_displacement_deg")) for row in rows]
        contexts = [row_float(row.get("mean_context_change_score")) for row in rows]
        features[key] = {
            "sensitive_residue_fraction": min(1.0, len(rows) / length_hint),
            "boundary_sensitive_fraction": roles.count("boundary") / max(1, len(rows)),
            "mean_sensitive_torsion_scaled": min(1.0, float(np.mean(torsions)) / 180.0 if torsions else 0.0),
            "mean_sensitive_context_scaled": min(1.0, float(np.mean(contexts)) / 8.0 if contexts else 0.0),
        }
    return features


def load_switchability_features(path: Path) -> dict[str, dict[str, float]]:
    rows: dict[str, dict[str, float]] = {}
    for row in read_csv(path):
        protein_id = row.get("protein_id", "")
        if not protein_id:
            continue
        values = {
            "switchability_score": row_float(row.get("switchability_score")),
            "context_dependence_score": row_float(row.get("context_dependence_score_norm")),
            "misfold_like_score": row_float(row.get("misfold_like_score")),
        }
        rows[protein_id.lower()] = values
        rows[row.get("state_a", "").lower()] = values
        rows[row.get("state_b", "").lower()] = values
    return rows


def switchability_for_row(row: dict[str, object], switch_features: dict[str, dict[str, float]]) -> dict[str, float]:
    haystack = " ".join(
        [
            str(row.get("protein", "")),
            str(row.get("chunk_id", "")),
            str(row.get("state_pair", "")),
            str(row.get("representative_state", "")),
        ]
    ).lower()
    for key, features in switch_features.items():
        if key and key in haystack:
            return features
    return {"switchability_score": 0.0, "context_dependence_score": 0.0, "misfold_like_score": 0.0}


def candidate_feature_dict(
    row: dict[str, object],
    *,
    sequence: str,
    preset: ContextPreset,
    propagation: dict[str, float] | None = None,
    sensitive: dict[str, float] | None = None,
    switchability: dict[str, float] | None = None,
) -> dict[str, float]:
    basin = str(row.get("basin_id", ""))
    seq = sequence_features(sequence)
    ctx = context_numeric_features(sequence, preset)
    propagation = propagation or {}
    sensitive = sensitive or {}
    switchability = switchability or {}
    features: dict[str, float] = {name: 0.0 for name in FEATURE_NAMES}
    features.update({key: value for key, value in seq.items() if key in features})
    features.update({key: value for key, value in ctx.items() if key in features})
    for basin_id in ("A", "B", "C", "D", "E"):
        features[f"basin_{basin_id}"] = 1.0 if basin == basin_id else 0.0
    features["basin_priority_scaled"] = basin_priority(basin) / 5.0
    features["template_occupancy"] = row_float(row.get("occupancy_estimate"), default=0.35)
    features["template_diversity"] = row_float(row.get("diversity_score"), default=0.0)
    features["template_context_plausibility"] = row_float(row.get("context_plausibility"), default=0.60)
    features["template_physical_plausibility"] = row_float(row.get("physical_plausibility"), default=0.55)
    features["template_rank_score"] = row_float(row.get("rank_score"), default=0.4)
    features["template_rank_inverse"] = 1.0 / max(1.0, row_float(row.get("ensemble_rank"), default=row_float(row.get("basin_rank"), default=5)))
    for key in ("propagation_confidence", "basin_b_probability", "affected_residue_scaled", "cascade_length_scaled", "context_trigger_scaled"):
        features[key] = row_float(propagation.get(key), default=0.0)
    for key in ("sensitive_residue_fraction", "boundary_sensitive_fraction", "mean_sensitive_torsion_scaled", "mean_sensitive_context_scaled"):
        features[key] = row_float(sensitive.get(key), default=0.0)
    for key in ("switchability_score", "context_dependence_score", "misfold_like_score"):
        features[key] = row_float(switchability.get(key), default=0.0)
    return features


def feature_vector_from_dict(features: dict[str, float]) -> list[float]:
    return [row_float(features.get(name), default=0.0) for name in FEATURE_NAMES]


def target_score_for_example(
    row: dict[str, object],
    *,
    preset: ContextPreset,
    sequence: str,
    switchability: dict[str, float],
    sensitive: dict[str, float],
) -> float:
    status = str(row.get("final_acceptance_status") or row.get("acceptance_status", ""))
    acceptance = status_weight(status)
    context_score = context_compatibility_proxy(row, preset, sequence)
    rank_score = row_float(row.get("rank_score"), default=0.4)
    occupancy = row_float(row.get("occupancy_estimate"), default=0.35)
    diversity = row_float(row.get("diversity_score"), default=0.0)
    physical = row_float(row.get("physical_plausibility"), default=0.55)
    switch = row_float(switchability.get("switchability_score"), default=0.0)
    sensitive_signal = 0.5 * row_float(sensitive.get("sensitive_residue_fraction"), default=0.0) + 0.5 * row_float(
        sensitive.get("mean_sensitive_torsion_scaled"), default=0.0
    )
    score = (
        0.52 * acceptance
        + 0.12 * rank_score
        + 0.10 * occupancy
        + 0.10 * context_score
        + 0.07 * physical
        + 0.04 * diversity
        + 0.03 * switch
        + 0.02 * sensitive_signal
    )
    if status.startswith("rejected"):
        score *= 0.22
    return min(1.0, max(0.0, score))


def build_training_dataset(
    *,
    generated_tables: tuple[Path, ...] = DEFAULT_GENERATED_TABLES,
    acceptance_tables: tuple[Path, ...] = DEFAULT_ACCEPTANCE_TABLES,
    propagation_tables: tuple[Path, ...] = DEFAULT_PROPAGATION_TABLES,
    sensitive_tables: tuple[Path, ...] = DEFAULT_SENSITIVE_TABLES,
    switchability_table: Path = DEFAULT_SWITCHABILITY_TABLE,
    preset_ids: tuple[str, ...] | None = None,
) -> list[dict[str, object]]:
    generated = load_generated_rows(generated_tables)
    acceptance = load_acceptance_rows(acceptance_tables)
    propagation = load_propagation_features(propagation_tables)
    sensitive = load_sensitive_features(sensitive_tables)
    switchability = load_switchability_features(switchability_table)
    preset_ids = preset_ids or tuple(sorted(PRESETS))

    rows: list[dict[str, object]] = []
    for ensemble_id, generated_row in sorted(generated.items()):
        joined: dict[str, object] = dict(generated_row)
        joined.update(acceptance.get(ensemble_id, {}))
        sequence = clean_sequence(str(joined.get("input_sequence", "")))
        if not sequence:
            continue
        key = (str(joined.get("chunk_id", "")), str(joined.get("state_pair", "")))
        prop = propagation.get(key, {})
        sens = sensitive.get(key, {})
        switch = switchability_for_row(joined, switchability)
        for preset_id in preset_ids:
            preset = build_context_imprint(preset_id)
            features = candidate_feature_dict(
                joined,
                sequence=sequence,
                preset=preset,
                propagation=prop,
                sensitive=sens,
                switchability=switch,
            )
            target = target_score_for_example(joined, preset=preset, sequence=sequence, switchability=switch, sensitive=sens)
            group_key = stable_group_key(joined, preset.preset_id)
            row = {
                "ensemble_id": ensemble_id,
                "protein": joined.get("protein", ""),
                "chunk_id": joined.get("chunk_id", ""),
                "state_pair": joined.get("state_pair", ""),
                "context_preset": preset.preset_id,
                "basin_id": joined.get("basin_id", ""),
                "basin_role": joined.get("basin_role", ""),
                "sequence": sequence,
                "target_score": target,
                "final_acceptance_status": joined.get("final_acceptance_status") or joined.get("acceptance_status", ""),
                "group_key": group_key,
                "fold_id": fold_id_for_group(group_key),
                "heuristic_rank_score": row_float(joined.get("rank_score"), default=0.0),
                "heuristic_rank": row_int(joined.get("ensemble_rank"), default=row_int(joined.get("basin_rank"), default=999)),
                "context_compatibility_proxy": context_compatibility_proxy(joined, preset, sequence),
            }
            for name in FEATURE_NAMES:
                row[name] = features[name]
            rows.append(row)
    return rows


def train_ranker(rows: list[dict[str, object]], *, ridge_lambda: float = 1e-3, holdout_fold: int = 0) -> BasinRanker:
    train_rows = [row for row in rows if row_int(row.get("fold_id")) != holdout_fold]
    if not train_rows:
        raise ValueError("Cannot train basin selector: no training rows")
    x = np.asarray([[row_float(row.get(name)) for name in FEATURE_NAMES] for row in train_rows], dtype=np.float64)
    y = np.asarray([row_float(row.get("target_score")) for row in train_rows], dtype=np.float64)
    means = x.mean(axis=0)
    scales = x.std(axis=0)
    scales[scales < 1e-8] = 1.0
    z = (x - means) / scales
    design = np.concatenate([np.ones((z.shape[0], 1), dtype=np.float64), z], axis=1)
    penalty = np.eye(design.shape[1], dtype=np.float64) * ridge_lambda
    penalty[0, 0] = 0.0
    weights = np.linalg.solve(design.T @ design + penalty, design.T @ y)
    predictions = design @ weights
    residual_std = float(np.sqrt(np.mean((predictions - y) ** 2)))
    group_count = len({str(row.get("group_key", "")) for row in train_rows})
    return BasinRanker(
        feature_names=list(FEATURE_NAMES),
        weights=[float(value) for value in weights],
        means=[float(value) for value in means],
        scales=[float(value) for value in scales],
        residual_std=max(0.02, residual_std),
        training_rows=len(train_rows),
        training_groups=group_count,
        ridge_lambda=ridge_lambda,
    )


def save_model(model: BasinRanker, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(model.to_json(), indent=2, sort_keys=True), encoding="utf-8")


def load_model(path: str | Path = DEFAULT_MODEL_PATH) -> BasinRanker:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return BasinRanker(
        feature_names=list(payload["feature_names"]),
        weights=[float(value) for value in payload["weights"]],
        means=[float(value) for value in payload["means"]],
        scales=[float(value) for value in payload["scales"]],
        residual_std=float(payload.get("residual_std", 0.1)),
        training_rows=int(payload.get("training_rows", 0)),
        training_groups=int(payload.get("training_groups", 0)),
        ridge_lambda=float(payload.get("ridge_lambda", 0.0)),
    )


def softmax_scores(scores: list[float]) -> list[float]:
    values = np.asarray(scores, dtype=np.float64)
    if values.size == 0:
        return []
    values = values - values.max()
    exp_values = np.exp(values)
    total = exp_values.sum()
    if total <= 0:
        return [1.0 / len(scores)] * len(scores)
    return [float(value) for value in exp_values / total]


def score_candidate_rows(
    *,
    sequence: str,
    preset: ContextPreset,
    candidate_rows: list[dict[str, object]],
    model: BasinRanker,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    scored: list[dict[str, object]] = []
    raw_scores: list[float] = []
    for row in candidate_rows:
        features = candidate_feature_dict(row, sequence=sequence, preset=preset)
        vector = feature_vector_from_dict(features)
        predicted = model.predict_score(vector)
        learned = dict(row)
        learned["learned_basin_score"] = predicted
        learned["rank_score"] = predicted
        learned["occupancy_estimate"] = min(1.0, max(0.0, 0.65 * predicted + 0.35 * row_float(row.get("occupancy_estimate"), default=0.35)))
        learned["context_plausibility"] = context_compatibility_proxy(row, preset, sequence)
        learned["candidate_backbone_status"] = "front_door_learned_torsion_basin"
        scored.append(learned)
        raw_scores.append(predicted)
    probabilities = softmax_scores([score / max(model.residual_std, 0.04) for score in raw_scores])
    for row, probability in zip(scored, probabilities):
        row["learned_basin_probability"] = probability
    scored.sort(key=lambda row: (-row_float(row.get("learned_basin_score")), basin_priority(str(row.get("basin_id", "")))))
    for index, row in enumerate(scored, start=1):
        row["ensemble_rank"] = index
    top = row_float(scored[0].get("learned_basin_score")) if scored else 0.0
    second = row_float(scored[1].get("learned_basin_score")) if len(scored) > 1 else 0.0
    confidence = min(1.0, max(0.0, (top - second) / max(model.residual_std * 2.0, 0.08)))
    metadata = {
        "learned_top_basin": scored[0].get("basin_id", "") if scored else "",
        "learned_top_score": top,
        "learned_second_score": second,
        "learned_margin": top - second,
        "learned_confidence": confidence,
        "model_residual_std": model.residual_std,
    }
    return scored, metadata


def evaluate_ranker(rows: list[dict[str, object]], model: BasinRanker, *, holdout_fold: int = 0) -> dict[str, object]:
    eval_rows = [row for row in rows if row_int(row.get("fold_id")) == holdout_fold]
    grouped: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in eval_rows:
        grouped[str(row.get("group_key", ""))].append(row)
    learned_hits = 0
    heuristic_hits = 0
    learned_acceptance = []
    heuristic_acceptance = []
    ndcg_values = []
    false_positive_alternate = 0
    alternate_total = 0
    for group in grouped.values():
        if len(group) < 2:
            continue
        target_best = max(group, key=lambda row: row_float(row.get("target_score")))
        learned_best = max(
            group,
            key=lambda row: model.predict_score([row_float(row.get(name)) for name in FEATURE_NAMES]),
        )
        heuristic_best = min(group, key=lambda row: (row_int(row.get("heuristic_rank"), default=999), -row_float(row.get("heuristic_rank_score"))))
        learned_hits += int(learned_best.get("basin_id") == target_best.get("basin_id"))
        heuristic_hits += int(heuristic_best.get("basin_id") == target_best.get("basin_id"))
        learned_acceptance.append(status_weight(str(learned_best.get("final_acceptance_status", ""))))
        heuristic_acceptance.append(status_weight(str(heuristic_best.get("final_acceptance_status", ""))))
        sorted_learned = sorted(
            group,
            key=lambda row: model.predict_score([row_float(row.get(name)) for name in FEATURE_NAMES]),
            reverse=True,
        )
        ideal = sorted(group, key=lambda row: row_float(row.get("target_score")), reverse=True)
        dcg = sum((2 ** row_float(row.get("target_score")) - 1) / math.log2(index + 2) for index, row in enumerate(sorted_learned[:5]))
        idcg = sum((2 ** row_float(row.get("target_score")) - 1) / math.log2(index + 2) for index, row in enumerate(ideal[:5]))
        if idcg > 0:
            ndcg_values.append(dcg / idcg)
        if learned_best.get("basin_id") != "A":
            alternate_total += 1
            if status_weight(str(learned_best.get("final_acceptance_status", ""))) < 0.5:
                false_positive_alternate += 1
    group_count = max(1, len(grouped))
    return {
        "holdout_fold": holdout_fold,
        "eval_row_count": len(eval_rows),
        "eval_group_count": len(grouped),
        "learned_top1_basin_agreement": learned_hits / group_count,
        "heuristic_top1_basin_agreement": heuristic_hits / group_count,
        "learned_mean_top_acceptance_weight": float(np.mean(learned_acceptance)) if learned_acceptance else 0.0,
        "heuristic_mean_top_acceptance_weight": float(np.mean(heuristic_acceptance)) if heuristic_acceptance else 0.0,
        "mean_ndcg_at_5": float(np.mean(ndcg_values)) if ndcg_values else 0.0,
        "false_positive_alternate_rate": false_positive_alternate / max(1, alternate_total),
        "alternate_top_prediction_count": alternate_total,
    }


def write_evaluation_rows(rows: list[dict[str, object]], model: BasinRanker, out_path: Path, *, holdout_fold: int = 0) -> None:
    grouped: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        if row_int(row.get("fold_id")) == holdout_fold:
            grouped[str(row.get("group_key", ""))].append(row)
    output: list[dict[str, object]] = []
    for group_key, group in sorted(grouped.items()):
        if len(group) < 2:
            continue
        target_best = max(group, key=lambda row: row_float(row.get("target_score")))
        learned_sorted = sorted(
            group,
            key=lambda row: model.predict_score([row_float(row.get(name)) for name in FEATURE_NAMES]),
            reverse=True,
        )
        heuristic_best = min(group, key=lambda row: (row_int(row.get("heuristic_rank"), default=999), -row_float(row.get("heuristic_rank_score"))))
        learned_best = learned_sorted[0]
        second_score = model.predict_score([row_float(learned_sorted[1].get(name)) for name in FEATURE_NAMES]) if len(learned_sorted) > 1 else 0.0
        top_score = model.predict_score([row_float(learned_best.get(name)) for name in FEATURE_NAMES])
        output.append(
            {
                "group_key": group_key,
                "protein": target_best.get("protein", ""),
                "chunk_id": target_best.get("chunk_id", ""),
                "context_preset": target_best.get("context_preset", ""),
                "target_top_basin": target_best.get("basin_id", ""),
                "learned_top_basin": learned_best.get("basin_id", ""),
                "heuristic_top_basin": heuristic_best.get("basin_id", ""),
                "learned_top_score": top_score,
                "learned_second_score": second_score,
                "learned_margin": top_score - second_score,
                "learned_status": learned_best.get("final_acceptance_status", ""),
                "heuristic_status": heuristic_best.get("final_acceptance_status", ""),
                "target_score": target_best.get("target_score", ""),
                "learned_target_score": learned_best.get("target_score", ""),
                "heuristic_target_score": heuristic_best.get("target_score", ""),
            }
        )
    write_csv(out_path, output)


def train_and_evaluate(
    *,
    out_dir: Path = DEFAULT_TRAINING_OUT,
    model_path: Path = DEFAULT_MODEL_PATH,
    ridge_lambda: float = 1e-3,
    holdout_fold: int = 0,
) -> dict[str, object]:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = build_training_dataset()
    write_csv(out_dir / "basin_selector_training_dataset.csv", rows)
    model = train_ranker(rows, ridge_lambda=ridge_lambda, holdout_fold=holdout_fold)
    save_model(model, model_path)
    evaluation = evaluate_ranker(rows, model, holdout_fold=holdout_fold)
    (out_dir / "basin_selector_evaluation.json").write_text(json.dumps(evaluation, indent=2, sort_keys=True), encoding="utf-8")
    write_evaluation_rows(rows, model, out_dir / "heuristic_vs_learned_comparison.csv", holdout_fold=holdout_fold)
    metadata = {
        "training_dataset_rows": len(rows),
        "training_groups": len({str(row.get("group_key", "")) for row in rows}),
        "model_path": str(model_path),
        "evaluation": evaluation,
    }
    (out_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")
    return metadata


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train and evaluate the PEG learned fallback basin selector.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_TRAINING_OUT)
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--ridge-lambda", type=float, default=1e-3)
    parser.add_argument("--holdout-fold", type=int, default=0)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    metadata = train_and_evaluate(
        out_dir=args.out_dir,
        model_path=args.model_path,
        ridge_lambda=args.ridge_lambda,
        holdout_fold=args.holdout_fold,
    )
    evaluation = metadata["evaluation"]
    print(
        "Done: "
        f"{metadata['training_dataset_rows']} training examples, "
        f"learned top-1={evaluation['learned_top1_basin_agreement']:.3f}, "
        f"heuristic top-1={evaluation['heuristic_top1_basin_agreement']:.3f}. "
        f"Model: {args.model_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
