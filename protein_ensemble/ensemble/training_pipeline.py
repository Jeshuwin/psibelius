from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from protein_ensemble.ensemble.basin_occupancy import (
    DEFAULT_OCCUPANCY_MODEL,
    DEFAULT_OCCUPANCY_OUT,
    OCCUPANCY_FEATURE_NAMES,
    build_occupancy_training_dataset,
    compute_context_occupancy,
    evaluate_occupancy_model,
    save_model as save_occupancy_model,
    train_occupancy_model,
)
from protein_ensemble.ensemble.basin_selector import (
    DEFAULT_MODEL_PATH as DEFAULT_SELECTOR_MODEL,
    DEFAULT_TRAINING_OUT as DEFAULT_SELECTOR_OUT,
    FEATURE_NAMES,
    evaluate_ranker,
    row_float,
    row_int,
    save_model as save_selector_model,
    train_ranker,
)
from protein_ensemble.ensemble.context_presets import build_context_imprint
from protein_ensemble.ensemble.torsion_path_sampler import safe_id


DEFAULT_TRAINING_PIPELINE_OUT = Path("data/peg_training_pipeline")
DEFAULT_CONTEXT_MANIFESTS = (
    Path("data/psibelius_experimental_atlas/peg_context_manifest.csv"),
    Path("data/pdbe_experimental_corpus/peg_context_manifest.csv"),
    Path("data/human_candidate_context_experimental_expanded/candidate_context_manifest.csv"),
    Path("data/fold_switcher_context/context_manifest.csv"),
    Path("data/fold_switcher_context_smoke/context_manifest.csv"),
)
DEFAULT_CONTEXT_PERTURBATIONS = (
    Path("data/human_candidate_context_perturbations/perturbation_summary.csv"),
    Path("data/human_candidate_context_perturbations_xcl1/perturbation_summary.csv"),
)
DEFAULT_EXTRA_TRAINING_EXAMPLES = (
    Path("data/psibelius_experimental_atlas/peg_training_examples.csv"),
    Path("data/pdbe_experimental_corpus/peg_training_examples.csv"),
)
DEFAULT_ACCEPTANCE_TABLES = (
    Path("data/psibelius_physics_refinement/ensemble_acceptance.csv"),
    Path("data/psibelius_physics_refinement_xcl1/ensemble_acceptance.csv"),
)
DEFAULT_ACCEPTANCE_SUMMARIES = (
    Path("data/psibelius_physics_refinement/acceptance_summary.csv"),
    Path("data/psibelius_physics_refinement_xcl1/acceptance_summary.csv"),
)
DEFAULT_OCCUPANCY_REPORTS = (
    Path("data/peg_basin_occupancy_demo_set/demo_set_summary.csv"),
    Path("data/peg_frontdoor_xcl1_with_occupancy/occupancy/basin_occupancy_summary.csv"),
    Path("data/peg_basin_occupancy_xcl1/basin_occupancy_summary.csv"),
)
DEFAULT_SWITCHABILITY = Path("data/switchability/switchability_scores.csv")
DEFAULT_FOLD_SWITCHER_SUMMARY = Path("data/fold_switchers/summary/fold_switcher_summary.csv")
DEFAULT_CONTRAST_SUMMARY = Path("data/fold_switcher_contrasts_smoke/summary/fold_switcher_summary.csv")
CURRICULUM_STAGES = ("A_clean_high_confidence", "B_switch_context_sensitive", "C_hard_uncertain")
DEFAULT_CONTEXTS = (
    "default_cellular",
    "extracellular",
    "acidic_endosomal",
    "tumor_microenvironment_like",
    "antibody_antigen_facing",
)
KEY_SWITCHERS = ("XCL1", "RfaH", "2N0A", "5K5G", "2OUG", "2n0aD", "5k5gA", "RfaH_6c6s_D_2oug_C", "2ougC")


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


def stable_hash(value: str) -> int:
    return int(hashlib.sha1(value.encode("utf-8")).hexdigest()[:12], 16)


def stable_fraction(value: str) -> float:
    return stable_hash(value) / float(16**12 - 1)


def length_bin(length: int | float) -> str:
    length = int(float(length or 0))
    if length < 40:
        return "lt40"
    if length < 80:
        return "40_79"
    if length < 140:
        return "80_139"
    if length < 250:
        return "140_249"
    return "ge250"


def boolish(value: object) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def join_nonempty(values: list[str]) -> str:
    return ";".join(value for value in values if value)


def load_context_annotations(paths: tuple[Path, ...] = DEFAULT_CONTEXT_MANIFESTS) -> dict[str, dict[str, object]]:
    by_chunk: dict[str, dict[str, object]] = {}
    for path in paths:
        for row in read_csv(path):
            chunk_id = row.get("chunk_id", "")
            if not chunk_id:
                continue
            current = by_chunk.setdefault(
                chunk_id,
                {
                    "chunk_id": chunk_id,
                    "accession": row.get("accession", ""),
                    "gene_name": row.get("gene_name", ""),
                    "context_record_count": 0,
                    "experimental_context_count": 0,
                    "complex_context_count": 0,
                    "hetero_context_count": 0,
                    "ligand_context_count": 0,
                    "ion_context_count": 0,
                    "metal_context_count": 0,
                    "zinc_context_count": 0,
                    "water_context_count": 0,
                    "external_chain_context_count": 0,
                    "interface_residue_count_max": 0,
                    "mean_packing_density_max": 0.0,
                    "source_ligand_types": set(),
                    "source_ion_types": set(),
                    "context_scopes": set(),
                    "resolved_coverage_max": 0.0,
                },
            )
            current["context_record_count"] += 1
            source = row.get("source", "")
            scope = row.get("context_scope", "")
            current["experimental_context_count"] += int("experimental" in source or "experimental" in scope)
            current["complex_context_count"] += int("complex" in scope or row_int(row.get("source_chain_count"), 1) > 1)
            current["hetero_context_count"] += int(row_int(row.get("hetero_context_residue_count")) > 0)
            current["ligand_context_count"] += int(bool(row.get("source_ligand_types") or row.get("nearby_ligands_6A")))
            current["ion_context_count"] += int(bool(row.get("source_ion_types") or row.get("nearby_ions_6A")))
            current["metal_context_count"] += int(row_int(row.get("metal_context_residue_count")) > 0)
            current["zinc_context_count"] += int(row_int(row.get("zinc_context_residue_count")) > 0 or "ZN" in row.get("source_ion_types", ""))
            current["water_context_count"] += int(boolish(row.get("source_has_waters")) or row_int(row.get("nearby_water_node_count_6A")) > 0)
            current["external_chain_context_count"] += int(row_int(row.get("neighboring_external_chains_6A")) > 0)
            current["interface_residue_count_max"] = max(
                row_int(current["interface_residue_count_max"]),
                row_int(row.get("external_interface_residue_count")),
            )
            current["mean_packing_density_max"] = max(
                row_float(current["mean_packing_density_max"]),
                row_float(row.get("mean_protein_packing_density_8A")),
            )
            for ligand in str(row.get("source_ligand_types", "") or "").split(";"):
                if ligand:
                    current["source_ligand_types"].add(ligand)
            for ion in str(row.get("source_ion_types", "") or "").split(";"):
                if ion:
                    current["source_ion_types"].add(ion)
            if scope:
                current["context_scopes"].add(scope)
            resolved = row_float(row.get("resolved_length"))
            chunk_len = max(1.0, row_float(row.get("chunk_end_1based")) - row_float(row.get("chunk_start_1based")) + 1.0)
            current["resolved_coverage_max"] = max(row_float(current["resolved_coverage_max"]), min(1.0, resolved / chunk_len))

    finalized: dict[str, dict[str, object]] = {}
    for chunk_id, row in by_chunk.items():
        finalized[chunk_id] = {
            **row,
            "source_ligand_types": ";".join(sorted(row["source_ligand_types"])),
            "source_ion_types": ";".join(sorted(row["source_ion_types"])),
            "context_scopes": ";".join(sorted(row["context_scopes"])),
        }
    return finalized


def load_context_perturbation_features(paths: tuple[Path, ...] = DEFAULT_CONTEXT_PERTURBATIONS) -> dict[str, dict[str, object]]:
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for path in paths:
        for row in read_csv(path):
            chunk_id = row.get("chunk_id", "")
            if chunk_id:
                grouped[chunk_id].append(row)
    output: dict[str, dict[str, object]] = {}
    for chunk_id, rows in grouped.items():
        output[chunk_id] = {
            "perturbation_count": len(rows),
            "max_perturbation_delta_score": max(row_float(row.get("max_perturbation_delta_score")) for row in rows),
            "mean_perturbation_delta_score": float(np.mean([row_float(row.get("mean_perturbation_delta_score")) for row in rows])),
            "zinc_perturbation_count": sum("ZN" in row.get("perturbation_element", "") for row in rows),
            "perturbation_affected_residue_count_8A_max": max(row_int(row.get("affected_residue_count_8A")) for row in rows),
        }
    return output


def load_acceptance_by_chunk(paths: tuple[Path, ...] = DEFAULT_ACCEPTANCE_TABLES) -> dict[str, dict[str, object]]:
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for path in paths:
        for row in read_csv(path):
            chunk_id = row.get("chunk_id", "")
            if chunk_id:
                grouped[chunk_id].append(row)
    output: dict[str, dict[str, object]] = {}
    for chunk_id, rows in grouped.items():
        accepted = [row for row in rows if row.get("final_acceptance_status") in {"accepted_clean", "accepted_but_needs_refinement"}]
        output[chunk_id] = {
            "structure_count": len(rows),
            "accepted_count": len(accepted),
            "accepted_fraction": len(accepted) / max(1, len(rows)),
            "accepted_clean_count": sum(row.get("final_acceptance_status") == "accepted_clean" for row in rows),
            "rejected_clashing_count": sum(row.get("final_acceptance_status") == "rejected_clashing" for row in rows),
            "refinement_success_count": sum(str(row.get("refinement_success")) == "True" for row in rows),
            "mean_clash_severity": float(np.mean([row_float(row.get("clash_severity")) for row in rows])) if rows else 0.0,
            "mean_basin_retention": float(np.mean([row_float(row.get("basin_identity_retention_score"), 1.0) for row in rows])) if rows else 1.0,
        }
    return output


def load_switchability_by_key(path: Path = DEFAULT_SWITCHABILITY) -> dict[str, dict[str, object]]:
    by_key: dict[str, dict[str, object]] = {}
    for row in read_csv(path):
        values = {
            "switchability_score": row_float(row.get("switchability_score")),
            "switchability_classification": row.get("classification", ""),
            "switchability_label": row.get("label", ""),
            "mean_torsion_displacement_deg": row.get("mean_torsion_displacement_deg", ""),
            "top_switching_residues": row.get("top_switching_residues", ""),
        }
        for key in (row.get("protein_id", ""), row.get("state_a", ""), row.get("state_b", "")):
            if key:
                by_key[key.lower()] = values
    return by_key


def switchability_for_text(text: str, switchability: dict[str, dict[str, object]]) -> dict[str, object]:
    lowered = text.lower()
    for key, values in switchability.items():
        if key and key in lowered:
            return values
    return {
        "switchability_score": 0.0,
        "switchability_classification": "",
        "switchability_label": "",
        "mean_torsion_displacement_deg": "",
        "top_switching_residues": "",
    }


def load_occupancy_by_protein(paths: tuple[Path, ...] = DEFAULT_OCCUPANCY_REPORTS) -> dict[str, dict[str, object]]:
    by_protein: dict[str, dict[str, object]] = {}
    for path in paths:
        rows = read_csv(path)
        if not rows:
            continue
        if "protein_id" in rows[0]:
            for row in rows:
                by_protein[row.get("protein_id", "")] = {
                    "max_context_sensitivity_index": row_float(row.get("max_context_sensitivity_index")),
                    "max_csi_context": row.get("max_csi_context", ""),
                    "max_csi_explanation": row.get("max_csi_explanation", ""),
                    "reference_dominant_basin": row.get("reference_dominant_basin", ""),
                }
        elif "context_preset" in rows[0]:
            max_row = max(rows, key=lambda row: row_float(row.get("context_sensitivity_index")))
            by_protein["XCL1"] = {
                "max_context_sensitivity_index": row_float(max_row.get("context_sensitivity_index")),
                "max_csi_context": max_row.get("context_preset", ""),
                "max_csi_explanation": max_row.get("shift_explanation", ""),
                "reference_dominant_basin": rows[0].get("dominant_basin", ""),
            }
    return by_protein


def load_extra_training_examples(paths: tuple[Path, ...] = DEFAULT_EXTRA_TRAINING_EXAMPLES) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for path in paths:
        for row in read_csv(path):
            if not row.get("group_key") or not row.get("basin_id"):
                continue
            if row.get("target_score") == "" and row.get("target_occupancy") == "":
                continue
            rows.append({**row, "extra_training_source": str(path)})
    return rows


def context_complexity(row: dict[str, object]) -> float:
    signals = [
        row_float(row.get("complex_context_count")),
        row_float(row.get("hetero_context_count")),
        row_float(row.get("ligand_context_count")),
        row_float(row.get("ion_context_count")),
        row_float(row.get("metal_context_count")),
        row_float(row.get("water_context_count")),
        row_float(row.get("external_chain_context_count")),
        min(3.0, row_float(row.get("perturbation_count")) / 3.0),
    ]
    return min(1.0, sum(min(1.0, value) for value in signals) / 6.0)


def infer_switchability_bin(score: float, label: str = "") -> str:
    lowered = str(label).lower()
    if "known" in lowered or score >= 0.70:
        return "strong_switch"
    if score >= 0.35:
        return "moderate_switch"
    return "stable_or_control"


def stage_for_example(row: dict[str, object]) -> str:
    declared_stage = str(row.get("curriculum_stage", ""))
    if row.get("source_supervision") == "pdbe_experimental_pseudo_label" and declared_stage in CURRICULUM_STAGES:
        return declared_stage
    accepted_fraction = row_float(row.get("accepted_fraction"), default=0.0)
    switch_score = row_float(row.get("switchability_score"), default=0.0)
    csi = row_float(row.get("max_context_sensitivity_index"), default=0.0)
    complexity = row_float(row.get("context_complexity"), default=0.0)
    uncertainty = row_float(row.get("occupancy_uncertainty_proxy"), default=0.0)
    status = str(row.get("final_acceptance_status", ""))
    text = " ".join(str(row.get(key, "")) for key in ("protein", "chunk_id", "state_pair", "switchability_label"))
    is_key_switcher = any(key.lower() in text.lower() for key in KEY_SWITCHERS)

    if (
        accepted_fraction >= 0.75
        and switch_score < 0.35
        and csi < 0.04
        and complexity < 0.45
        and status in {"accepted_clean", "accepted_but_needs_refinement", ""}
    ):
        return "A_clean_high_confidence"
    if is_key_switcher or switch_score >= 0.35 or csi >= 0.04:
        return "B_switch_context_sensitive"
    if accepted_fraction < 0.5 or complexity >= 0.45 or uncertainty >= 0.6 or status.startswith("rejected"):
        return "C_hard_uncertain"
    return "A_clean_high_confidence"


def explanation_features(row: dict[str, object]) -> str:
    parts: list[str] = []
    if row_float(row.get("switchability_score")) >= 0.35:
        parts.append(f"switchability={row_float(row.get('switchability_score')):.2f}")
    if row_float(row.get("max_context_sensitivity_index")) >= 0.03:
        parts.append(f"CSI={row_float(row.get('max_context_sensitivity_index')):.2f}:{row.get('max_csi_explanation', '')}")
    if row_float(row.get("accepted_fraction")) >= 0.75:
        parts.append("high_refinement_acceptance")
    elif row_float(row.get("accepted_fraction")) < 0.4:
        parts.append("low_refinement_acceptance")
    if row_float(row.get("ligand_context_count")):
        parts.append(f"ligand_context:{row.get('source_ligand_types', '')}")
    if row_float(row.get("ion_context_count")):
        parts.append(f"ion_context:{row.get('source_ion_types', '')}")
    if row_float(row.get("metal_context_count")) or row_float(row.get("zinc_context_count")):
        parts.append("metal_coordination_context")
    if row_float(row.get("external_chain_context_count")) or row_float(row.get("interface_residue_count_max")):
        parts.append("interface_context")
    if row_float(row.get("perturbation_count")):
        parts.append(f"perturbation_delta={row_float(row.get('max_perturbation_delta_score')):.2f}")
    if row.get("top_switching_residues"):
        parts.append(f"switching_residues:{row.get('top_switching_residues')}")
    return "; ".join(parts) if parts else "clean geometry/context supervision"


def build_corpus_manifest(
    *,
    context_annotations: dict[str, dict[str, object]],
    acceptance_by_chunk: dict[str, dict[str, object]],
    switchability: dict[str, dict[str, object]],
    occupancy_by_protein: dict[str, dict[str, object]],
    perturbations: dict[str, dict[str, object]],
) -> list[dict[str, object]]:
    chunk_ids = sorted(set(context_annotations) | set(acceptance_by_chunk))
    rows: list[dict[str, object]] = []
    for chunk_id in chunk_ids:
        context = context_annotations.get(chunk_id, {"chunk_id": chunk_id})
        acceptance = acceptance_by_chunk.get(chunk_id, {})
        perturb = perturbations.get(chunk_id, {})
        text = " ".join(str(context.get(key, "")) for key in ("chunk_id", "gene_name", "accession"))
        switch = switchability_for_text(text, switchability)
        protein = context.get("gene_name", "") or chunk_id.split("_")[0]
        occupancy = occupancy_by_protein.get(str(protein), occupancy_by_protein.get(str(context.get("gene_name", "")), {}))
        row = {
            **context,
            **acceptance,
            **perturb,
            **switch,
            **occupancy,
            "protein": protein,
            "sequence_length_bin": "",
            "context_complexity": 0.0,
            "switchability_bin": infer_switchability_bin(row_float(switch.get("switchability_score")), str(switch.get("switchability_label"))),
        }
        row["context_complexity"] = context_complexity(row)
        row["source_priority"] = "experimental_context" if row_float(row.get("experimental_context_count")) else "accepted_ensemble_only"
        rows.append(row)
    return rows


def enrich_training_examples(
    examples: list[dict[str, object]],
    corpus_by_chunk: dict[str, dict[str, object]],
) -> list[dict[str, object]]:
    enriched: list[dict[str, object]] = []
    for row in examples:
        chunk_id = str(row.get("chunk_id", ""))
        corpus = corpus_by_chunk.get(chunk_id, {})
        merged = {**row, **{f"corpus_{key}": value for key, value in corpus.items()}}
        # Keep the most useful corpus fields unprefixed for easy filtering.
        for key in (
            "accepted_fraction",
            "context_complexity",
            "switchability_score",
            "switchability_classification",
            "switchability_label",
            "max_context_sensitivity_index",
            "max_csi_context",
            "max_csi_explanation",
            "ligand_context_count",
            "ion_context_count",
            "metal_context_count",
            "zinc_context_count",
            "water_context_count",
            "external_chain_context_count",
            "interface_residue_count_max",
            "source_ligand_types",
            "source_ion_types",
            "perturbation_count",
            "max_perturbation_delta_score",
            "top_switching_residues",
        ):
            merged[key] = corpus.get(key, row.get(key, ""))
        merged["length_bin"] = length_bin(row_float(row.get("length"), default=len(str(row.get("sequence", "")))))
        merged["switchability_bin"] = infer_switchability_bin(
            row_float(merged.get("switchability_score")),
            str(merged.get("switchability_label")),
        )
        merged["context_complexity_bin"] = (
            "high_context" if row_float(merged.get("context_complexity")) >= 0.45 else "medium_context" if row_float(merged.get("context_complexity")) >= 0.2 else "low_context"
        )
        merged["acceptance_bin"] = (
            "high_acceptance" if row_float(merged.get("accepted_fraction")) >= 0.75 else "low_acceptance" if row_float(merged.get("accepted_fraction")) < 0.4 else "medium_acceptance"
        )
        merged["occupancy_uncertainty_proxy"] = 1.0 - row_float(row.get("target_occupancy"), default=0.0)
        merged["curriculum_stage"] = stage_for_example(merged)
        merged["diversity_stratum"] = "|".join(
            [
                str(merged["curriculum_stage"]),
                str(merged["length_bin"]),
                str(merged["switchability_bin"]),
                str(merged["context_complexity_bin"]),
                str(row.get("basin_id", "")),
            ]
        )
        merged["heldout_benchmark_flag"] = fixed_benchmark_flag(merged)
        merged["training_explanation_features"] = explanation_features(merged)
        enriched.append(merged)
    return enriched


def fixed_benchmark_flag(row: dict[str, object]) -> bool:
    text = " ".join(str(row.get(key, "")) for key in ("protein", "chunk_id", "state_pair", "switchability_label"))
    lowered = text.lower()
    group_key = str(row.get("group_key", "")) or str(row.get("chunk_id", ""))
    key_switcher = any(key.lower() in lowered for key in KEY_SWITCHERS)
    stable_control = (
        row_float(row.get("accepted_fraction")) >= 0.9
        and row_float(row.get("switchability_score")) < 0.2
        and row_float(row.get("context_complexity")) < 0.25
    )
    hard_context = row_float(row.get("context_complexity")) >= 0.55 or row_float(row.get("max_context_sensitivity_index")) >= 0.05
    if key_switcher:
        return stable_fraction(f"key_switcher:{group_key}") < 0.35
    if stable_control:
        return stable_fraction(f"stable_control:{group_key}") < 0.20
    if hard_context:
        return stable_fraction(f"hard_context:{group_key}") < 0.20
    return stable_fraction(f"unseen:{group_key}") < 0.08


def balanced_sample(
    rows: list[dict[str, object]],
    *,
    max_per_stratum: int = 80,
    include_heldout: bool = False,
) -> list[dict[str, object]]:
    grouped: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        if not include_heldout and boolish(row.get("heldout_benchmark_flag")):
            continue
        grouped[str(row.get("diversity_stratum", ""))].append(row)
    selected: list[dict[str, object]] = []
    for stratum, group in sorted(grouped.items()):
        ordered = sorted(
            group,
            key=lambda row: (
                -row_float(row.get("target_occupancy")),
                stable_hash(str(row.get("ensemble_id", "")) + str(row.get("context_preset", ""))),
            ),
        )
        selected.extend(ordered[:max_per_stratum])
    return selected


def curriculum_schedule(rows: list[dict[str, object]], balanced_rows: list[dict[str, object]]) -> list[dict[str, object]]:
    output: list[dict[str, object]] = []
    for stage in CURRICULUM_STAGES:
        all_rows = [row for row in rows if row.get("curriculum_stage") == stage]
        selected = [row for row in balanced_rows if row.get("curriculum_stage") == stage]
        output.append(
            {
                "curriculum_stage": stage,
                "all_example_count": len(all_rows),
                "balanced_example_count": len(selected),
                "unique_groups": len({row.get("group_key", "") for row in all_rows}),
                "unique_chunks": len({row.get("chunk_id", "") for row in all_rows}),
                "mean_target_occupancy": float(np.mean([row_float(row.get("target_occupancy")) for row in all_rows])) if all_rows else 0.0,
                "mean_acceptance_fraction": float(np.mean([row_float(row.get("accepted_fraction")) for row in all_rows])) if all_rows else 0.0,
                "mean_context_complexity": float(np.mean([row_float(row.get("context_complexity")) for row in all_rows])) if all_rows else 0.0,
            }
        )
    return output


def train_models_from_curriculum(
    balanced_rows: list[dict[str, object]],
    benchmark_rows: list[dict[str, object]],
    *,
    out_dir: Path,
    ridge_lambda: float = 1e-3,
) -> dict[str, object]:
    train_rows = [row for row in balanced_rows if not boolish(row.get("heldout_benchmark_flag"))]
    if not train_rows:
        train_rows = balanced_rows
    selector_model = train_ranker(train_rows, ridge_lambda=ridge_lambda, holdout_fold=-1)
    occupancy_model = train_occupancy_model(train_rows, ridge_lambda=ridge_lambda, holdout_fold=-1)
    selector_model_path = out_dir / "models" / "curriculum_basin_ranker_model.json"
    occupancy_model_path = out_dir / "models" / "curriculum_basin_occupancy_model.json"
    save_selector_model(selector_model, selector_model_path)
    save_occupancy_model(occupancy_model, occupancy_model_path)

    # Reuse the existing evaluators by marking benchmark rows as fold 0 and
    # training rows as fold 1 in a combined view.
    eval_rows = []
    for row in train_rows:
        eval_rows.append({**row, "fold_id": 1})
    for row in benchmark_rows:
        eval_rows.append({**row, "fold_id": 0})
    selector_eval = evaluate_ranker(eval_rows, selector_model, holdout_fold=0)
    occupancy_eval = evaluate_occupancy_model(eval_rows, occupancy_model, holdout_fold=0)
    return {
        "selector_model_path": str(selector_model_path),
        "occupancy_model_path": str(occupancy_model_path),
        "selector_evaluation": selector_eval,
        "occupancy_evaluation": occupancy_eval,
        "train_example_count": len(train_rows),
        "benchmark_example_count": len(benchmark_rows),
    }


def pseudo_label_rows(
    corpus_rows: list[dict[str, object]],
    *,
    max_rows: int = 250,
    min_support: float = 0.08,
    max_uncertainty: float = 0.985,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    seen: set[str] = set()
    contexts = DEFAULT_CONTEXTS
    for corpus in sorted(corpus_rows, key=lambda row: stable_hash(str(row.get("chunk_id", "")))):
        if row_float(corpus.get("accepted_fraction")) < 0.65:
            continue
        chunk_id = str(corpus.get("chunk_id", ""))
        if not chunk_id or chunk_id in seen:
            continue
        # Use a representative accepted chunk sequence when available from the
        # occupancy training examples later; here we only create a manifest-level
        # pseudo-label plan that points to accepted/refined structures.
        protein = str(corpus.get("protein", chunk_id))
        sequence_proxy = str(corpus.get("accession", "")) or chunk_id
        for context_id in contexts:
            pseudo_id = f"pseudo_{safe_id(chunk_id)}_{context_id}"
            support = min(
                1.0,
                0.45 * row_float(corpus.get("accepted_fraction"))
                + 0.25 * (1.0 - row_float(corpus.get("context_complexity")))
                + 0.20 * row_float(corpus.get("resolved_coverage_max"), default=1.0)
                + 0.10 * min(1.0, row_float(corpus.get("context_record_count")) / 5.0),
            )
            uncertainty = max(0.0, 1.0 - support)
            if support < min_support or uncertainty > max_uncertainty:
                continue
            rows.append(
                {
                    "pseudo_label_id": pseudo_id,
                    "protein": protein,
                    "chunk_id": chunk_id,
                    "context_preset": context_id,
                    "sequence_proxy": sequence_proxy,
                    "accepted_fraction": corpus.get("accepted_fraction", ""),
                    "context_complexity": corpus.get("context_complexity", ""),
                    "support_calibration_score": support,
                    "uncertainty_score": uncertainty,
                    "physical_gate": "accepted_refinement_survivor",
                    "pseudo_label_status": "accepted_for_self_training",
                    "reason": explanation_features(corpus),
                }
            )
            if len(rows) >= max_rows:
                return rows
        seen.add(chunk_id)
    return rows


def benchmark_suite(rows: list[dict[str, object]], *, max_per_bucket: int = 120) -> list[dict[str, object]]:
    buckets: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        if not boolish(row.get("heldout_benchmark_flag")):
            continue
        if row_float(row.get("switchability_score")) >= 0.35 or any(key.lower() in str(row).lower() for key in KEY_SWITCHERS):
            bucket = "known_or_context_sensitive_switchers"
        elif row_float(row.get("accepted_fraction")) >= 0.85:
            bucket = "stable_controls"
        elif row_float(row.get("context_complexity")) >= 0.45:
            bucket = "hard_context_cases"
        else:
            bucket = "unseen_hash_folds"
        buckets[bucket].append(row)
    output: list[dict[str, object]] = []
    for bucket, group in sorted(buckets.items()):
        for row in sorted(group, key=lambda item: stable_hash(str(item.get("group_key", ""))))[:max_per_bucket]:
            output.append({**row, "benchmark_bucket": bucket})
    return output


def human_readable_training_summary(
    *,
    schedule_rows: list[dict[str, object]],
    model_metrics: dict[str, object],
    pseudo_rows: list[dict[str, object]],
    benchmark_rows: list[dict[str, object]],
) -> str:
    lines = [
        "PEG Occupancy Training Pipeline Summary",
        "",
        "Curriculum:",
    ]
    for row in schedule_rows:
        lines.append(
            f"- {row['curriculum_stage']}: {row['balanced_example_count']} balanced / "
            f"{row['all_example_count']} total examples; "
            f"mean acceptance {row['mean_acceptance_fraction']:.3f}; "
            f"mean context complexity {row['mean_context_complexity']:.3f}"
        )
    selector_eval = model_metrics.get("selector_evaluation", {})
    occupancy_eval = model_metrics.get("occupancy_evaluation", {})
    lines.extend(
        [
            "",
            "Held-out Benchmark:",
            f"- Benchmark examples: {len(benchmark_rows)}",
            f"- Selector top-basin agreement: {row_float(selector_eval.get('learned_top1_basin_agreement')):.3f}",
            f"- Selector NDCG@5: {row_float(selector_eval.get('mean_ndcg_at_5')):.3f}",
            f"- Occupancy top-basin agreement: {row_float(occupancy_eval.get('top_basin_agreement')):.3f}",
            f"- Occupancy top-2 basin agreement: {row_float(occupancy_eval.get('top2_basin_agreement')):.3f}",
            f"- Occupancy top-3 basin agreement: {row_float(occupancy_eval.get('top3_basin_agreement')):.3f}",
            f"- Occupancy basin swap rate: {row_float(occupancy_eval.get('basin_swap_rate')):.3f}",
            f"- Occupancy mean rank displacement: {row_float(occupancy_eval.get('mean_rank_displacement')):.3f}",
            f"- Occupancy mean JS divergence: {row_float(occupancy_eval.get('mean_js_divergence')):.4f}",
            f"- Occupancy mean Brier score: {row_float(occupancy_eval.get('mean_brier_score')):.4f}",
            "",
            "Self-training:",
            f"- Accepted pseudo-label candidates: {len(pseudo_rows)}",
            "- Pseudo-labels are restricted to chunks with accepted/refined structure support.",
        ]
    )
    return "\n".join(lines) + "\n"


def run_training_pipeline(
    *,
    out_dir: Path = DEFAULT_TRAINING_PIPELINE_OUT,
    max_per_stratum: int = 80,
    pseudo_label_max: int = 250,
    ridge_lambda: float = 1e-3,
) -> dict[str, object]:
    out_dir.mkdir(parents=True, exist_ok=True)
    context_annotations = load_context_annotations()
    perturbations = load_context_perturbation_features()
    acceptance = load_acceptance_by_chunk()
    switchability = load_switchability_by_key()
    occupancy = load_occupancy_by_protein()

    corpus_rows = build_corpus_manifest(
        context_annotations=context_annotations,
        acceptance_by_chunk=acceptance,
        switchability=switchability,
        occupancy_by_protein=occupancy,
        perturbations=perturbations,
    )
    corpus_by_chunk = {str(row.get("chunk_id", "")): row for row in corpus_rows}
    base_examples = build_occupancy_training_dataset()
    extra_examples = load_extra_training_examples()
    base_examples.extend(extra_examples)
    examples = enrich_training_examples(base_examples, corpus_by_chunk)
    benchmark_rows = benchmark_suite(examples)
    balanced_rows = balanced_sample(examples, max_per_stratum=max_per_stratum)
    schedule_rows = curriculum_schedule(examples, balanced_rows)
    pseudo_rows = pseudo_label_rows(corpus_rows, max_rows=pseudo_label_max)

    write_csv(out_dir / "training_corpus_manifest.csv", corpus_rows)
    write_csv(out_dir / "interpretable_training_examples.csv", examples)
    write_csv(out_dir / "balanced_training_sample.csv", balanced_rows)
    write_csv(out_dir / "heldout_benchmark_suite.csv", benchmark_rows)
    write_csv(out_dir / "curriculum_schedule.csv", schedule_rows)
    write_csv(out_dir / "self_training_pseudo_labels.csv", pseudo_rows)

    model_metrics = train_models_from_curriculum(
        balanced_rows,
        benchmark_rows,
        out_dir=out_dir,
        ridge_lambda=ridge_lambda,
    )
    summary_text = human_readable_training_summary(
        schedule_rows=schedule_rows,
        model_metrics=model_metrics,
        pseudo_rows=pseudo_rows,
        benchmark_rows=benchmark_rows,
    )
    (out_dir / "training_summary.txt").write_text(summary_text, encoding="utf-8")
    metadata = {
        "corpus_chunk_count": len(corpus_rows),
        "interpretable_example_count": len(examples),
        "extra_training_example_count": len(extra_examples),
        "balanced_training_example_count": len(balanced_rows),
        "heldout_benchmark_example_count": len(benchmark_rows),
        "self_training_pseudo_label_count": len(pseudo_rows),
        "max_per_stratum": max_per_stratum,
        "model_metrics": model_metrics,
        "outputs": {
            "training_corpus_manifest": str(out_dir / "training_corpus_manifest.csv"),
            "interpretable_training_examples": str(out_dir / "interpretable_training_examples.csv"),
            "balanced_training_sample": str(out_dir / "balanced_training_sample.csv"),
            "heldout_benchmark_suite": str(out_dir / "heldout_benchmark_suite.csv"),
            "curriculum_schedule": str(out_dir / "curriculum_schedule.csv"),
            "self_training_pseudo_labels": str(out_dir / "self_training_pseudo_labels.csv"),
            "training_summary": str(out_dir / "training_summary.txt"),
        },
    }
    (out_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")
    return metadata


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build the PEG occupancy/fallback curriculum training pipeline.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_TRAINING_PIPELINE_OUT)
    parser.add_argument("--max-per-stratum", type=int, default=80)
    parser.add_argument("--pseudo-label-max", type=int, default=250)
    parser.add_argument("--ridge-lambda", type=float, default=1e-3)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    metadata = run_training_pipeline(
        out_dir=args.out_dir,
        max_per_stratum=args.max_per_stratum,
        pseudo_label_max=args.pseudo_label_max,
        ridge_lambda=args.ridge_lambda,
    )
    print(
        "Done: "
        f"{metadata['balanced_training_example_count']} balanced examples, "
        f"{metadata['heldout_benchmark_example_count']} benchmark examples, "
        f"{metadata['self_training_pseudo_label_count']} pseudo-labels. "
        f"Output: {args.out_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
