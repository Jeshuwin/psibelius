from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path

from protein_ensemble.corpus.data_expansion import (
    DEFAULT_CONTEXT_TRANSITION_ATLAS,
    DEFAULT_PDB_INDEX_DIR,
    DEFAULT_TRAINING_CONTEXTS,
    METAL_IONS,
    clean_sequence,
    read_csv,
    row_float,
    safe_id,
    stable_hash,
    unique_join,
    write_csv,
)


DEFAULT_BASIN_SPACE_OUT = Path("data/psibelius_basin_space")
DEFAULT_CONTEXT_ATLAS_OUT = Path("data/psibelius_context_atlas")
DEFAULT_BASIN_SHIFT_OUT = Path("data/psibelius_basin_shift_dataset")
DEFAULT_BENCHMARK_UPGRADE_OUT = Path("data/peg_context_landscape_benchmark")
DEFAULT_PDB_METADATA_INDEX = DEFAULT_PDB_INDEX_DIR / "pdb_metadata_index.csv"
DEFAULT_HARD_BENCHMARK = Path("data/peg_hard_benchmark/benchmark_manifest.csv")
DEFAULT_OCCUPANCY_MODEL = Path("data/peg_training_pipeline/models/curriculum_basin_occupancy_model.json")
DEFAULT_BASIN_WEIGHTS = {
    "tm_difference": 0.20,
    "ramapath_difference": 0.25,
    "secondary_structure_difference": 0.20,
    "contact_map_difference": 0.20,
    "context_difference": 0.15,
}
WATER_BINS = ((0, "dry"), (25, "low_water"), (100, "hydrated"), (400, "water_rich"))


def split_tokens(value: object) -> list[str]:
    tokens: list[str] = []
    for part in str(value or "").replace("|", ";").replace(",", ";").split(";"):
        token = part.strip().upper()
        if token and token not in {".", "?", "NONE", "NA", "N/A"}:
            tokens.append(token)
    return sorted(set(tokens))


def protein_rows(rows: list[dict[str, str]], *, include_nonprotein: bool = False) -> list[dict[str, str]]:
    if include_nonprotein:
        return rows
    return [row for row in rows if row_float(row.get("polymer_count")) > 0]


def water_bin(count: object) -> str:
    value = row_float(count)
    label = "dry"
    for threshold, name in WATER_BINS:
        if value >= threshold:
            label = name
    return label


def resolution_bin(value: object) -> str:
    resolution = row_float(value, default=math.nan)
    if math.isnan(resolution) or resolution <= 0:
        return "resolution_unknown"
    if resolution <= 1.5:
        return "ultra_high_resolution"
    if resolution <= 2.0:
        return "high_resolution"
    if resolution <= 3.0:
        return "moderate_resolution"
    return "low_resolution"


def method_class(row: dict[str, str]) -> str:
    text = str(row.get("experimental_method", "")).lower()
    if "x-ray" in text or "diffraction" in text:
        return "xray"
    if "electron" in text or "microscopy" in text or "em" in text:
        return "em"
    if "nmr" in text:
        return "nmr"
    return "experimental_other"


def metals(row: dict[str, str]) -> list[str]:
    return [token for token in split_tokens(row.get("ions")) if token in METAL_IONS]


def ligand_tokens(row: dict[str, str]) -> list[str]:
    return [token for token in split_tokens(row.get("ligands")) if token not in METAL_IONS]


def assembly_class(row: dict[str, str]) -> str:
    polymer_count = int(row_float(row.get("polymer_count")))
    assembly_count = int(row_float(row.get("assembly_count")))
    if polymer_count <= 1 and assembly_count <= 1:
        return "monomeric_or_single_chain"
    if polymer_count <= 2:
        return "dimeric_or_two_chain"
    if polymer_count <= 6:
        return "oligomeric"
    return "large_complex"


def ligand_class(row: dict[str, str]) -> str:
    ligands = ligand_tokens(row)
    metal_list = metals(row)
    if ligands and metal_list:
        return "ligand_and_metal_bound"
    if ligands:
        return "ligand_bound"
    if metal_list:
        return "metal_bound"
    return "unliganded_or_no_hetero"


def modification_class(row: dict[str, str]) -> str:
    mods = split_tokens(row.get("modified_residues"))
    if not mods:
        return "unmodified"
    if any(token in {"MSE", "SEC", "PYL"} for token in mods):
        return "translation_or_seleno_modified"
    return "modified_residues_present"


def secondary_structure_signature(row: dict[str, str]) -> str:
    polymer_count = int(row_float(row.get("polymer_count")))
    if polymer_count <= 0:
        return "nonprotein_or_nucleic_acid"
    return f"ss_pending_geometry_polymer_count_{min(polymer_count, 9)}"


def ramapath_signature(row: dict[str, str]) -> str:
    polymer_count = int(row_float(row.get("polymer_count")))
    if polymer_count <= 0:
        return "ramapath_not_applicable"
    return "ramapath_pending_torsion_record"


def contact_signature(row: dict[str, str]) -> str:
    return unique_join(
        [
            assembly_class(row),
            f"polymer_count_{min(int(row_float(row.get('polymer_count'))), 9)}",
            f"assembly_count_{min(int(row_float(row.get('assembly_count'))), 9)}",
            ligand_class(row),
        ]
    )


def context_signature(row: dict[str, str]) -> str:
    ligand_count = len(ligand_tokens(row))
    metal_count = len(metals(row))
    return unique_join(
        [
            ligand_class(row),
            f"ligands_{min(ligand_count, 5)}",
            f"metals_{min(metal_count, 5)}",
            water_bin(row.get("water_count")),
            assembly_class(row),
            modification_class(row),
        ]
    )


def contact_tokens(row: dict[str, str]) -> set[str]:
    return set(contact_signature(row).split(";"))


def context_tokens(row: dict[str, str]) -> set[str]:
    return set(context_signature(row).split(";")) | set(ligand_tokens(row)) | set(metals(row))


def jaccard_distance(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 0.0
    return 1.0 - len(a & b) / max(1, len(a | b))


def basin_distance_components(a: dict[str, str], b: dict[str, str]) -> dict[str, float]:
    tm_difference = 0.0
    if assembly_class(a) != assembly_class(b):
        tm_difference += 0.15
    if abs(row_float(a.get("polymer_count")) - row_float(b.get("polymer_count"))) >= 2:
        tm_difference += 0.10
    if method_class(a) != method_class(b):
        tm_difference += 0.05
    return {
        "tm_difference": min(1.0, tm_difference),
        "ramapath_difference": 0.0 if ramapath_signature(a) == ramapath_signature(b) else 1.0,
        "secondary_structure_difference": 0.0 if secondary_structure_signature(a) == secondary_structure_signature(b) else 1.0,
        "contact_map_difference": jaccard_distance(contact_tokens(a), contact_tokens(b)),
        "context_difference": jaccard_distance(context_tokens(a), context_tokens(b)),
    }


def weighted_basin_distance(
    components: dict[str, float],
    weights: dict[str, float] = DEFAULT_BASIN_WEIGHTS,
) -> float:
    total_weight = sum(max(0.0, value) for value in weights.values()) or 1.0
    return sum(max(0.0, weights.get(name, 0.0)) * components.get(name, 0.0) for name in weights) / total_weight


def basin_key(row: dict[str, str]) -> str:
    return "|".join(
        [
            method_class(row),
            resolution_bin(row.get("resolution")),
            secondary_structure_signature(row),
            ramapath_signature(row),
            contact_signature(row),
            context_signature(row),
        ]
    )


def basin_id_for_key(key: str) -> str:
    return f"basin_{stable_hash(key) % 10**10:010d}"


def representative_quality(row: dict[str, str]) -> tuple[float, float, str]:
    resolution = row_float(row.get("resolution"), default=9.0)
    if math.isnan(resolution) or resolution <= 0:
        resolution = 9.0
    context_richness = len(ligand_tokens(row)) + len(metals(row)) + min(5.0, row_float(row.get("water_count")) / 100.0)
    return (-resolution, context_richness, str(row.get("pdb_id", "")))


def basin_diversity_rows(cluster_rows: list[dict[str, object]], basin_members: dict[str, list[dict[str, str]]]) -> list[dict[str, object]]:
    output: list[dict[str, object]] = []
    for cluster in cluster_rows:
        basin_id = str(cluster["basin_id"])
        members = basin_members.get(basin_id, [])
        if not members:
            continue
        context_set = {context_signature(row) for row in members}
        contact_set = {contact_signature(row) for row in members}
        ss_set = {secondary_structure_signature(row) for row in members}
        rama_set = {ramapath_signature(row) for row in members}
        method_set = {method_class(row) for row in members}
        size = len(members)
        output.append(
            {
                "basin_id": basin_id,
                "cluster_size": size,
                "tm_diversity_proxy": min(1.0, (len(method_set) - 1) / 4.0),
                "ramapath_diversity": min(1.0, (len(rama_set) - 1) / max(1, size)),
                "secondary_structure_diversity": min(1.0, (len(ss_set) - 1) / max(1, size)),
                "contact_map_diversity": min(1.0, (len(contact_set) - 1) / max(1, size)),
                "context_diversity": min(1.0, (len(context_set) - 1) / max(1, size)),
                "unique_context_signatures": len(context_set),
                "unique_contact_signatures": len(contact_set),
            }
        )
    return output


def pairwise_representative_distances(
    representatives: list[dict[str, str]],
    *,
    weights: dict[str, float],
    max_pairs: int,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    if max_pairs <= 0:
        return rows
    count = 0
    for i, left in enumerate(representatives):
        for right in representatives[i + 1 :]:
            components = basin_distance_components(left, right)
            rows.append(
                {
                    "left_basin_id": left["basin_id"],
                    "right_basin_id": right["basin_id"],
                    "left_representative": left["pdb_id"],
                    "right_representative": right["pdb_id"],
                    **components,
                    "basin_distance": weighted_basin_distance(components, weights),
                    "tm_available": False,
                    "note": "TM term is a metadata proxy until coordinate basin representatives are aligned.",
                }
            )
            count += 1
            if count >= max_pairs:
                return rows
    return rows


def build_basin_space(
    *,
    metadata_index: Path = DEFAULT_PDB_METADATA_INDEX,
    out_dir: Path = DEFAULT_BASIN_SPACE_OUT,
    limit: int = 0,
    include_nonprotein: bool = False,
    max_distance_pairs: int = 5000,
    weights: dict[str, float] = DEFAULT_BASIN_WEIGHTS,
) -> dict[str, object]:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = protein_rows(read_csv(metadata_index), include_nonprotein=include_nonprotein)
    if limit and limit > 0:
        rows = rows[:limit]
    basin_members: dict[str, list[dict[str, str]]] = defaultdict(list)
    manifest: list[dict[str, object]] = []
    for row in rows:
        key = basin_key(row)
        basin_id = basin_id_for_key(key)
        enriched = {
            **row,
            "chain_id": row.get("chain_ids", ""),
            "basin_id": basin_id,
            "basin_key": key,
            "secondary_structure_signature": secondary_structure_signature(row),
            "ramapath_signature": ramapath_signature(row),
            "contact_signature": contact_signature(row),
            "context_signature": context_signature(row),
            "tm_proxy_signature": unique_join([method_class(row), assembly_class(row), resolution_bin(row.get("resolution"))]),
            "geometry_status": "metadata_only_geometry_pending",
        }
        basin_members[basin_id].append(enriched)
        manifest.append(enriched)
    cluster_rows: list[dict[str, object]] = []
    representative_rows: list[dict[str, str]] = []
    for basin_id, members in sorted(basin_members.items()):
        representative = sorted(members, key=representative_quality, reverse=True)[0]
        cluster_size = len(members)
        for member in members:
            member["cluster_size"] = cluster_size
            member["representative_structure"] = representative.get("pdb_id", "")
        cluster_rows.append(
            {
                "basin_id": basin_id,
                "cluster_size": cluster_size,
                "representative_structure": representative.get("pdb_id", ""),
                "representative_mmcif": representative.get("mmcif_path", ""),
                "secondary_structure_signature": representative.get("secondary_structure_signature", ""),
                "ramapath_signature": representative.get("ramapath_signature", ""),
                "contact_signature": representative.get("contact_signature", ""),
                "context_signature": representative.get("context_signature", ""),
                "basin_key": representative.get("basin_key", ""),
            }
        )
        representative_rows.append(dict(representative))
    diversity = basin_diversity_rows(cluster_rows, basin_members)
    distances = pairwise_representative_distances(representative_rows, weights=weights, max_pairs=max_distance_pairs)
    write_csv(out_dir / "basin_space_manifest.csv", manifest)
    write_csv(out_dir / "basin_clusters.csv", cluster_rows)
    write_csv(out_dir / "basin_diversity_metrics.csv", diversity)
    write_csv(out_dir / "basin_distance_components.csv", distances)
    (out_dir / "basin_distance_weights.json").write_text(json.dumps(weights, indent=2, sort_keys=True), encoding="utf-8")
    metadata = {
        "input_metadata_index": str(metadata_index),
        "structure_count": len(manifest),
        "basin_count": len(cluster_rows),
        "distance_pair_count": len(distances),
        "include_nonprotein": include_nonprotein,
        "note": "Initial basin space is metadata/context based; torsion, contact-map, and TM components are ready to be replaced by coordinate-derived records.",
    }
    (out_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")
    return metadata


def context_proxy_features(row: dict[str, str]) -> dict[str, object]:
    ligand_count = len(ligand_tokens(row))
    metal_count = len(metals(row))
    water_count = row_float(row.get("water_count"))
    polymer_count = row_float(row.get("polymer_count"))
    assembly_count = row_float(row.get("assembly_count"))
    mod_count = len(split_tokens(row.get("modified_residues")))
    interface_support = min(1.0, max(0.0, polymer_count - 1.0) / 5.0)
    assembly_support = min(1.0, assembly_count / 4.0)
    return {
        "pH_like": 0.5,
        "oxidation_like": min(1.0, 0.2 * mod_count + 0.15 * metal_count),
        "metal_support": min(1.0, metal_count / 3.0),
        "ligand_support": min(1.0, ligand_count / 5.0),
        "interface_support": interface_support,
        "assembly_support": assembly_support,
        "water_support": min(1.0, water_count / 500.0),
        "crowding_proxy": min(1.0, (polymer_count + assembly_count) / 10.0),
        "modified_residue_support": min(1.0, mod_count / 3.0),
    }


def context_fingerprint(row: dict[str, str]) -> str:
    return unique_join(
        [
            f"ligands={','.join(ligand_tokens(row)) or 'none'}",
            f"metals={','.join(metals(row)) or 'none'}",
            f"waters={water_bin(row.get('water_count'))}",
            f"interfaces={assembly_class(row)}",
            f"assemblies={min(int(row_float(row.get('assembly_count'))), 9)}",
            f"modifications={modification_class(row)}",
        ]
    )


def build_context_atlas(
    *,
    metadata_index: Path = DEFAULT_PDB_METADATA_INDEX,
    out_dir: Path = DEFAULT_CONTEXT_ATLAS_OUT,
    transition_source: Path = DEFAULT_CONTEXT_TRANSITION_ATLAS / "transition_records.csv",
    limit: int = 0,
    include_nonprotein: bool = False,
) -> dict[str, object]:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = protein_rows(read_csv(metadata_index), include_nonprotein=include_nonprotein)
    if limit and limit > 0:
        rows = rows[:limit]
    manifest: list[dict[str, object]] = []
    fingerprints: list[dict[str, object]] = []
    for row in rows:
        features = context_proxy_features(row)
        fingerprint = context_fingerprint(row)
        context_id = f"context_{stable_hash(fingerprint) % 10**10:010d}"
        base = {
            "context_id": context_id,
            "pdb_id": row.get("pdb_id", ""),
            "chain_ids": row.get("chain_ids", ""),
            "experimental_method": row.get("experimental_method", ""),
            "resolution": row.get("resolution", ""),
            "context_fingerprint": fingerprint,
            "ligands": unique_join(ligand_tokens(row)),
            "metals": unique_join(metals(row)),
            "waters": row.get("water_count", ""),
            "interfaces": assembly_class(row),
            "assemblies": row.get("assembly_count", ""),
            "modifications": row.get("modified_residues", ""),
            **features,
        }
        manifest.append(base)
        fingerprints.append(
            {
                "context_id": context_id,
                "pdb_id": row.get("pdb_id", ""),
                "fingerprint": fingerprint,
                "context_signature": context_signature(row),
                "ligand_class": ligand_class(row),
                "assembly_class": assembly_class(row),
                "water_bin": water_bin(row.get("water_count")),
                "modification_class": modification_class(row),
            }
        )
    transitions = normalize_transition_manifest(read_csv(transition_source))
    summary = [
        {"field": "context_count", "value": len(manifest)},
        {"field": "unique_context_fingerprints", "value": len({row["context_fingerprint"] for row in manifest})},
        {"field": "transition_count", "value": len(transitions)},
        {"field": "metal_context_count", "value": sum(1 for row in manifest if row_float(row.get("metal_support")) > 0)},
        {"field": "ligand_context_count", "value": sum(1 for row in manifest if row_float(row.get("ligand_support")) > 0)},
        {"field": "interface_context_count", "value": sum(1 for row in manifest if row_float(row.get("interface_support")) > 0)},
    ]
    write_csv(out_dir / "context_atlas_manifest.csv", manifest)
    write_csv(out_dir / "context_fingerprints.csv", fingerprints)
    write_csv(out_dir / "context_transition_manifest.csv", transitions)
    write_csv(out_dir / "context_summary.csv", summary)
    schema = {
        "pH_like": "Neutral placeholder proxy until explicit crystallization/assay pH is normalized.",
        "oxidation_like": "Modified-residue and metal-derived redox/oxidation proxy.",
        "metal_support": "Normalized count of bound metal ions.",
        "ligand_support": "Normalized count of non-metal ligands.",
        "interface_support": "Protein-chain multiplicity proxy for interface context.",
        "assembly_support": "Biological/asymmetric assembly count proxy.",
        "water_support": "Bound water count proxy.",
        "crowding_proxy": "Polymer and assembly multiplicity proxy.",
        "modified_residue_support": "Modified residue count proxy.",
    }
    (out_dir / "context_feature_schema.json").write_text(json.dumps(schema, indent=2, sort_keys=True), encoding="utf-8")
    metadata = {
        "input_metadata_index": str(metadata_index),
        "context_count": len(manifest),
        "transition_count": len(transitions),
        "include_nonprotein": include_nonprotein,
    }
    (out_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")
    return metadata


def normalize_transition_manifest(rows: list[dict[str, str]]) -> list[dict[str, object]]:
    output: list[dict[str, object]] = []
    for row in rows:
        transition_type = row.get("transition_type", "context_transition")
        output.append(
            {
                "transition_id": row.get("transition_id", ""),
                "source": row.get("source", ""),
                "transition_type": transition_type,
                "protein_id": row.get("protein_id", ""),
                "sequence": clean_sequence(row.get("sequence", "")),
                "sequence_available": bool(clean_sequence(row.get("sequence", ""))),
                "state_a": row.get("state_a", ""),
                "state_b": row.get("state_b", ""),
                "context_a": row.get("context_a", ""),
                "context_b": row.get("context_b", ""),
                "context_driver": row.get("context_driver", ""),
                "ligands_a": row.get("ligands_a", ""),
                "ligands_b": row.get("ligands_b", ""),
                "ions_a": row.get("ions_a", ""),
                "ions_b": row.get("ions_b", ""),
                "occupancy_evidence": row.get("occupancy_evidence", ""),
            }
        )
    return output


def context_for_transition(label: str, driver: str):
    from protein_ensemble.ensemble.context_presets import build_context_imprint

    base = build_context_imprint("default_cellular")
    label_text = str(label or "").lower()
    driver_tokens = tuple(token for token in split_tokens(driver) if token)
    if "apo" in label_text or "unliganded" in label_text or "ligand_free" in label_text:
        return replace(base, preset_id="transition_unliganded", display_name="Transition / unliganded", ligands=())
    if "metal_free" in label_text:
        return replace(base, preset_id="transition_metal_free", display_name="Transition / metal free", metals=())
    if "antigen_bound" in label_text:
        return build_context_imprint("antigen_bound")
    if "antigen_free" in label_text:
        return build_context_imprint("antigen_free")
    if "oligomer" in label_text or "complex" in label_text or "interface" in label_text:
        return replace(base, preset_id="transition_interface_engaged", display_name="Transition / interface engaged", partner_chain_assumption="bound_partner", crowding="protein_rich")
    if "metal_bound" in label_text:
        metals = tuple(token for token in driver_tokens if token in METAL_IONS) or ("ZN",)
        return replace(base, preset_id="transition_metal_bound", display_name="Transition / metal bound", metals=metals)
    if "holo" in label_text or "ligand" in label_text:
        ligands = tuple(token for token in driver_tokens if token not in METAL_IONS) or ("LIG",)
        return replace(base, preset_id="transition_ligand_bound", display_name="Transition / ligand bound", ligands=ligands)
    return base


def load_current_occupancy_model(model_path: Path):
    from protein_ensemble.ensemble.basin_occupancy import DEFAULT_OCCUPANCY_MODEL, ensure_model, load_model

    if model_path.exists():
        return load_model(model_path)
    if DEFAULT_OCCUPANCY_MODEL.exists():
        return load_model(DEFAULT_OCCUPANCY_MODEL)
    return ensure_model(DEFAULT_OCCUPANCY_MODEL)


def estimate_for_context(sequence: str, preset, model) -> tuple[dict[str, float], dict[str, object]]:
    from protein_ensemble.ensemble.basin_occupancy import estimate_occupancy

    return estimate_occupancy(sequence=sequence, preset=preset, model=model)


def counterfactual_contexts(preset, driver: str) -> list[tuple[str, object]]:
    variants = []
    driver_tokens = split_tokens(driver)
    if preset.metals:
        variants.append(("remove_metals", replace(preset, preset_id=f"{preset.preset_id}__no_metals", display_name=f"{preset.display_name} / no metals", metals=())))
    if any(token == "ZN" for token in preset.metals + preset.ions):
        variants.append(("remove_zinc", replace(preset, preset_id=f"{preset.preset_id}__no_zinc", display_name=f"{preset.display_name} / no zinc", metals=tuple(m for m in preset.metals if m != "ZN"), ions=tuple(i for i in preset.ions if i != "ZN"))))
    if preset.ligands or any(token not in METAL_IONS for token in driver_tokens):
        variants.append(("remove_ligands", replace(preset, preset_id=f"{preset.preset_id}__no_ligands", display_name=f"{preset.display_name} / no ligands", ligands=())))
    if preset.partner_chain_assumption not in {"", "none"}:
        variants.append(("remove_interface", replace(preset, preset_id=f"{preset.preset_id}__no_interface", display_name=f"{preset.display_name} / no interface", partner_chain_assumption="none")))
    if preset.redox_state != "reducing":
        variants.append(("reduce_redox", replace(preset, preset_id=f"{preset.preset_id}__reducing", display_name=f"{preset.display_name} / reducing", redox_state="reducing")))
    return variants


def build_basin_shift_dataset(
    *,
    transition_manifest: Path = DEFAULT_CONTEXT_ATLAS_OUT / "context_transition_manifest.csv",
    out_dir: Path = DEFAULT_BASIN_SHIFT_OUT,
    model_path: Path = DEFAULT_OCCUPANCY_MODEL,
    limit: int = 0,
) -> dict[str, object]:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = [row for row in read_csv(transition_manifest) if clean_sequence(row.get("sequence", "")) or row.get("sequence_available") == "True"]
    if not rows:
        rows = [row for row in read_csv(DEFAULT_CONTEXT_TRANSITION_ATLAS / "transition_records.csv") if clean_sequence(row.get("sequence", ""))]
    if limit and limit > 0:
        rows = rows[:limit]
    model = load_current_occupancy_model(model_path)
    shift_rows: list[dict[str, object]] = []
    counterfactual_rows: list[dict[str, object]] = []
    for row in rows:
        sequence = clean_sequence(row.get("sequence", ""))
        if not sequence:
            continue
        context_a = context_for_transition(row.get("context_a", ""), row.get("context_driver", ""))
        context_b = context_for_transition(row.get("context_b", ""), row.get("context_driver", ""))
        occupancy_a, meta_a = estimate_for_context(sequence, context_a, model)
        occupancy_b, meta_b = estimate_for_context(sequence, context_b, model)
        for basin_id in sorted(occupancy_a):
            shift_rows.append(
                {
                    "transition_id": row.get("transition_id", ""),
                    "protein_id": row.get("protein_id", ""),
                    "transition_type": row.get("transition_type", ""),
                    "context_a": context_a.preset_id,
                    "context_b": context_b.preset_id,
                    "context_driver": row.get("context_driver", ""),
                    "basin_id": basin_id,
                    "occupancy_a": occupancy_a[basin_id],
                    "occupancy_b": occupancy_b[basin_id],
                    "delta_occupancy": occupancy_b[basin_id] - occupancy_a[basin_id],
                    "top_basin_a": meta_a["dominant_basin"],
                    "top_basin_b": meta_b["dominant_basin"],
                    "basin_swap": meta_a["dominant_basin"] != meta_b["dominant_basin"],
                }
            )
        for feature, variant in counterfactual_contexts(context_b, row.get("context_driver", "")):
            occupancy_cf, meta_cf = estimate_for_context(sequence, variant, model)
            for basin_id in sorted(occupancy_b):
                counterfactual_rows.append(
                    {
                        "transition_id": row.get("transition_id", ""),
                        "protein_id": row.get("protein_id", ""),
                        "feature_removed": feature,
                        "context_before": context_b.preset_id,
                        "context_after": variant.preset_id,
                        "basin_id": basin_id,
                        "occupancy_before": occupancy_b[basin_id],
                        "occupancy_after": occupancy_cf[basin_id],
                        "delta_occupancy": occupancy_cf[basin_id] - occupancy_b[basin_id],
                        "top_basin_before": meta_b["dominant_basin"],
                        "top_basin_after": meta_cf["dominant_basin"],
                    }
                )
    write_csv(out_dir / "basin_shift_training_examples.csv", shift_rows)
    write_csv(out_dir / "counterfactual_basin_shift_examples.csv", counterfactual_rows)
    metadata = {
        "transition_count": len({row.get("transition_id", "") for row in shift_rows}),
        "shift_example_count": len(shift_rows),
        "counterfactual_example_count": len(counterfactual_rows),
        "model_path": str(model_path),
    }
    (out_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")
    return metadata


def build_benchmark_upgrade(
    *,
    out_dir: Path = DEFAULT_BENCHMARK_UPGRADE_OUT,
    hard_benchmark: Path = DEFAULT_HARD_BENCHMARK,
    transition_manifest: Path = DEFAULT_CONTEXT_ATLAS_OUT / "context_transition_manifest.csv",
) -> dict[str, object]:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []
    for row in read_csv(hard_benchmark):
        category = row.get("category", "")
        rows.append(
            {
                "benchmark_id": row.get("benchmark_id", ""),
                "source": "peg_hard_benchmark",
                "category": category,
                "protein_id": row.get("protein_id", ""),
                "sequence_available": bool(clean_sequence(row.get("sequence", ""))),
                "expected_behavior": row.get("expected_behavior", ""),
            }
        )
    for row in read_csv(transition_manifest):
        transition_type = row.get("transition_type", "")
        if transition_type == "apo_holo":
            category = "apo_holo"
        elif transition_type == "antibody":
            category = "antibody_bound_unbound"
        elif transition_type == "metal":
            category = "metal_context_transition"
        elif transition_type == "assembly":
            category = "assembly_transition"
        else:
            category = "context_transition"
        rows.append(
            {
                "benchmark_id": row.get("transition_id", ""),
                "source": row.get("source", ""),
                "category": category,
                "protein_id": row.get("protein_id", ""),
                "sequence_available": row.get("sequence_available", ""),
                "expected_behavior": "context_sensitive_landscape",
            }
        )
    metrics = [
        "top_1_basin",
        "top_2_basin",
        "top_3_basin",
        "js_divergence",
        "brier_score",
        "context_sensitivity_index",
        "basin_swap_rate",
        "diversity_retention",
    ]
    write_csv(out_dir / "benchmark_upgrade_manifest.csv", rows)
    (out_dir / "metric_catalog.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    summary = [{"category": key, "row_count": value} for key, value in sorted(Counter(str(row.get("category", "")) for row in rows).items())]
    write_csv(out_dir / "benchmark_category_summary.csv", summary)
    metadata = {"benchmark_row_count": len(rows), "metric_count": len(metrics)}
    (out_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")
    return metadata


def build_basin_context_program(
    *,
    metadata_index: Path = DEFAULT_PDB_METADATA_INDEX,
    basin_out: Path = DEFAULT_BASIN_SPACE_OUT,
    context_out: Path = DEFAULT_CONTEXT_ATLAS_OUT,
    shift_out: Path = DEFAULT_BASIN_SHIFT_OUT,
    benchmark_out: Path = DEFAULT_BENCHMARK_UPGRADE_OUT,
    transition_source: Path = DEFAULT_CONTEXT_TRANSITION_ATLAS / "transition_records.csv",
    occupancy_model: Path = DEFAULT_OCCUPANCY_MODEL,
    limit: int = 0,
    max_distance_pairs: int = 5000,
    include_nonprotein: bool = False,
    skip_shift: bool = False,
) -> dict[str, object]:
    basin = build_basin_space(
        metadata_index=metadata_index,
        out_dir=basin_out,
        limit=limit,
        include_nonprotein=include_nonprotein,
        max_distance_pairs=max_distance_pairs,
    )
    context = build_context_atlas(
        metadata_index=metadata_index,
        out_dir=context_out,
        transition_source=transition_source,
        limit=limit,
        include_nonprotein=include_nonprotein,
    )
    shift: dict[str, object] = {"skipped": True}
    if not skip_shift:
        shift = build_basin_shift_dataset(
            transition_manifest=context_out / "context_transition_manifest.csv",
            out_dir=shift_out,
            model_path=occupancy_model,
        )
    benchmark = build_benchmark_upgrade(out_dir=benchmark_out, transition_manifest=context_out / "context_transition_manifest.csv")
    return {"basin_space": basin, "context_atlas": context, "basin_shift": shift, "benchmark_upgrade": benchmark}


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build PEG Basin Space and Context Atlas before large-scale retraining.")
    parser.add_argument("--metadata-index", type=Path, default=DEFAULT_PDB_METADATA_INDEX)
    parser.add_argument("--basin-out", type=Path, default=DEFAULT_BASIN_SPACE_OUT)
    parser.add_argument("--context-out", type=Path, default=DEFAULT_CONTEXT_ATLAS_OUT)
    parser.add_argument("--shift-out", type=Path, default=DEFAULT_BASIN_SHIFT_OUT)
    parser.add_argument("--benchmark-out", type=Path, default=DEFAULT_BENCHMARK_UPGRADE_OUT)
    parser.add_argument("--transition-source", type=Path, default=DEFAULT_CONTEXT_TRANSITION_ATLAS / "transition_records.csv")
    parser.add_argument("--occupancy-model", type=Path, default=DEFAULT_OCCUPANCY_MODEL)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--max-distance-pairs", type=int, default=5000)
    parser.add_argument("--include-nonprotein", action="store_true")
    parser.add_argument("--skip-shift", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    metadata = build_basin_context_program(
        metadata_index=args.metadata_index,
        basin_out=args.basin_out,
        context_out=args.context_out,
        shift_out=args.shift_out,
        benchmark_out=args.benchmark_out,
        transition_source=args.transition_source,
        occupancy_model=args.occupancy_model,
        limit=args.limit,
        max_distance_pairs=args.max_distance_pairs,
        include_nonprotein=args.include_nonprotein,
        skip_shift=args.skip_shift,
    )
    print(json.dumps(metadata, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
