from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from protein_ensemble.chunking.registry import (
    GeometryRecord,
    basin_labels,
    chunk_specs_for_record,
    load_pisces_records,
)
from protein_ensemble.corpus.data_expansion import (
    clean_sequence,
    read_csv,
    row_float,
    safe_id,
    stable_hash,
    unique_join,
    write_csv,
)


DEFAULT_OUT_DIR = Path("data/psibelius_geometry_shards")
DEFAULT_PISCES_MANIFEST = Path("data/processed/manifest.jsonl")
DEFAULT_BASIN_SPACE = Path("data/psibelius_basin_space/basin_space_manifest.csv")
DEFAULT_CONTEXT_ATLAS = Path("data/psibelius_context_atlas/context_atlas_manifest.csv")
DEFAULT_SWITCHING_ATLAS = Path("data/psibelius_switching_atlas_v2/switching_atlas_manifest.csv")
DEFAULT_CONTEXT_TRANSITIONS = Path("data/psibelius_context_atlas/context_transition_manifest.csv")
DEFAULT_BASIN_SHIFT = Path("data/psibelius_basin_shift_dataset/basin_shift_training_examples.csv")
DEFAULT_COUNTERFACTUAL_SHIFT = Path("data/psibelius_basin_shift_dataset/counterfactual_basin_shift_examples.csv")
DEFAULT_BENCHMARK = Path("data/peg_context_landscape_benchmark/benchmark_upgrade_manifest.csv")


GENERATOR_BY_CHUNK = {
    "alpha_helix_torsion_run": "helix_propagation_generator",
    "beta_strand_torsion_run": "sheet_extension_generator",
    "loop_boundary_torsion_run": "loop_boundary_generator",
    "beta_turn_geometry": "turn_inversion_or_closure_generator",
    "backbone_hbond_motif": "backbone_hbond_generator",
    "beta_sheet_hbond_pair": "beta_sheet_pairing_generator",
    "cysteine_pair_backbone_candidate": "disulfide_lock_candidate_generator",
    "interface_context_segment": "interface_packing_generator",
    "hetero_context_segment": "ligand_facing_generator",
    "metal_context_segment": "metal_coordination_generator",
    "zinc_context_segment": "zinc_coordination_generator",
    "dense_packing_context_segment": "packing_density_generator",
    "sequence_window": "generic_local_geometry_generator",
}


def compact_count_signature(values: list[str]) -> str:
    counts = Counter(value for value in values if value)
    return ";".join(f"{key}:{value}" for key, value in sorted(counts.items())) or "none"


def dominant_label(values: list[str], default: str = "unknown") -> str:
    counts = Counter(value for value in values if value)
    return counts.most_common(1)[0][0] if counts else default


def torsion_bin(degrees: float) -> str:
    if math.isnan(degrees):
        return "nan"
    if degrees < -120:
        return "neg_far"
    if degrees < -30:
        return "neg_mid"
    if degrees < 60:
        return "near_zero"
    if degrees < 140:
        return "pos_mid"
    return "pos_far"


def torsion_signature(record: GeometryRecord, offsets: list[int], labels: list[str]) -> str:
    phi_values: list[float] = []
    psi_values: list[float] = []
    omega_trans = 0
    omega_cis = 0
    for offset in offsets:
        if offset >= record.torsion_angles.shape[0]:
            continue
        if record.torsion_mask[offset, 0]:
            phi_values.append(math.degrees(float(record.torsion_angles[offset, 0])))
        if record.torsion_mask[offset, 1]:
            psi_values.append(math.degrees(float(record.torsion_angles[offset, 1])))
        if record.torsion_mask[offset, 2]:
            omega = abs(math.degrees(float(record.torsion_angles[offset, 2])))
            if omega >= 120:
                omega_trans += 1
            else:
                omega_cis += 1
    mean_phi = float(np.mean(phi_values)) if phi_values else math.nan
    mean_psi = float(np.mean(psi_values)) if psi_values else math.nan
    local_labels = [labels[offset] for offset in offsets if offset < len(labels)]
    return unique_join(
        [
            compact_count_signature(local_labels),
            f"phi_{torsion_bin(mean_phi)}",
            f"psi_{torsion_bin(mean_psi)}",
            f"omega_trans_{omega_trans}",
            f"omega_nontrans_{omega_cis}",
        ]
    )


def secondary_signature_from_chunk(chunk_type: str, local_labels: list[str]) -> str:
    if "alpha" in chunk_type:
        return "helix_fragment"
    if "beta_sheet" in chunk_type:
        return "beta_sheet_pair"
    if "beta_strand" in chunk_type:
        return "beta_fragment"
    if "turn" in chunk_type:
        return "turn_fragment"
    if "loop" in chunk_type:
        return "loop_or_boundary_fragment"
    dominant = dominant_label(local_labels)
    if dominant == "alpha_right":
        return "helix_like_window"
    if dominant == "beta_extended":
        return "beta_like_window"
    if dominant in {"turn_bridge", "gly_flexible"}:
        return "turn_like_window"
    if dominant == "loop_or_boundary":
        return "loop_like_window"
    return f"{dominant}_window"


def contact_signature_from_chunk(chunk_type: str, edge_types: list[str]) -> str:
    if edge_types:
        return compact_count_signature(edge_types)
    if "hbond" in chunk_type:
        return "backbone_hbond_topology"
    if "cysteine" in chunk_type:
        return "cysteine_pair_topology"
    if "interface" in chunk_type:
        return "interface_contact_topology"
    if "dense_packing" in chunk_type:
        return "dense_packing_topology"
    return "local_sequential_topology"


def context_signature_from_chunk(chunk_type: str, record: GeometryRecord) -> str:
    context = record.context_manifest or {}
    if "metal" in chunk_type:
        return "metal_facing"
    if "zinc" in chunk_type:
        return "zinc_facing"
    if "hetero" in chunk_type:
        return "ligand_or_hetero_facing"
    if "interface" in chunk_type:
        return "interface_facing"
    if "dense_packing" in chunk_type:
        return "crowding_or_packing_facing"
    fields = [
        context.get("source_ligand_types", ""),
        context.get("source_ion_types", ""),
        context.get("context_scope", ""),
        context.get("curriculum_stage", ""),
    ]
    return unique_join([field for field in fields if field]) or "context_unspecified"


def positive_count_token(signature: str, prefix: str) -> bool:
    for token in re.split(r"[;,\s|]+", signature.lower()):
        if not token.startswith(f"{prefix.lower()}_"):
            continue
        value = token.rsplit("_", 1)[-1]
        try:
            return float(value) > 0
        except ValueError:
            return bool(value and value not in {"none", "false", "no"})
    return False


def nonempty_key_value(signature: str, key: str) -> bool:
    for token in re.split(r"[;\s|]+", signature.lower()):
        if not token.startswith(f"{key.lower()}="):
            continue
        value = token.split("=", 1)[1].strip()
        return bool(value and value not in {"none", "0", "false", "no", "unmodified"})
    return False


def has_metal_context(signature: str) -> bool:
    text = signature.lower()
    return (
        "zinc_facing" in text
        or "metal_facing" in text
        or "metal_bound" in text
        or "zinc_bound" in text
        or positive_count_token(text, "metals")
        or nonempty_key_value(text, "metals")
    )


def has_ligand_context(signature: str) -> bool:
    text = signature.lower()
    return (
        "ligand_or_hetero_facing" in text
        or "ligand_bound" in text
        or "hetero_facing" in text
        or positive_count_token(text, "ligands")
        or nonempty_key_value(text, "ligands")
    )


def generator_type_for_shard(shard_type: str, context_signature: str) -> str:
    context = context_signature.lower()
    if "zinc" in context:
        return "zinc_coordination_generator"
    if has_metal_context(context):
        return "metal_coordination_generator"
    if has_ligand_context(context):
        return "ligand_facing_generator"
    if "interface" in context:
        return "interface_packing_generator"
    return GENERATOR_BY_CHUNK.get(shard_type, "generic_local_geometry_generator")


def shard_row_from_chunk(record: GeometryRecord, chunk_index: int, spec, labels: list[str]) -> dict[str, object]:
    offsets = sorted(offset for offset in set(spec.offsets) if 0 <= offset < record.length)
    local_labels = [labels[offset] for offset in offsets if offset < len(labels)]
    edge_types = [str(edge.get("edge_type", "")) for edge in spec.edges]
    torsion = torsion_signature(record, offsets, labels)
    secondary = secondary_signature_from_chunk(spec.chunk_type, local_labels)
    contact = contact_signature_from_chunk(spec.chunk_type, edge_types)
    context = context_signature_from_chunk(spec.chunk_type, record)
    generator_type = generator_type_for_shard(spec.chunk_type, context)
    shard_seed = f"{record.source_dataset}:{record.record_id}:{spec.chunk_type}:{offsets[:2]}:{offsets[-2:]}"
    return {
        "shard_id": f"shard_{stable_hash(shard_seed) % 10**12:012d}",
        "source_dataset": record.source_dataset,
        "source_structure": record.record_id,
        "geometry_npz": str(record.geometry_path),
        "pdb_id": record.metadata.get("pdb_id", ""),
        "chain_id": record.metadata.get("chain_id", ""),
        "residue_start": (offsets[0] + 1) if offsets else "",
        "residue_end": (offsets[-1] + 1) if offsets else "",
        "residue_count": len(offsets),
        "shard_type": spec.chunk_type,
        "generator_type": generator_type,
        "torsion_signature": torsion,
        "secondary_structure_signature": secondary,
        "contact_signature": contact,
        "context_signature": context,
        "sequence": "".join(record.sequence[offset] for offset in offsets),
        "ramapath_mode": spec.ramapath_modes,
        "selection_rule": spec.selection_rule,
        "edge_count": len(spec.edges),
        "source_status": "coordinate_torsion_shard",
    }


def extract_coordinate_shards(
    *,
    manifest_path: Path,
    geometry_limit: int,
    sequence_window: int,
    sequence_stride: int,
    include_hbond_motifs: bool,
) -> list[dict[str, object]]:
    records = load_pisces_records(manifest_path, limit=geometry_limit if geometry_limit > 0 else None)
    rows: list[dict[str, object]] = []
    for record in records:
        labels = basin_labels(record)
        specs = chunk_specs_for_record(
            record,
            sequence_window=sequence_window,
            sequence_stride=sequence_stride,
            include_hbond_motifs=include_hbond_motifs,
        )
        for index, spec in enumerate(specs):
            rows.append(shard_row_from_chunk(record, index, spec, labels))
    return rows


def metadata_shard_type(row: dict[str, str]) -> str:
    context = str(row.get("context_signature", "")).lower()
    contact = str(row.get("contact_signature", "")).lower()
    if "zinc" in context:
        return "zinc_context_shard"
    if "metal_bound" in context or "metals_" in context and "metals_0" not in context:
        return "metal_context_shard"
    if "ligand_bound" in context:
        return "ligand_context_shard"
    if "dimeric" in contact or "oligomeric" in contact or "complex" in contact:
        return "interface_context_shard"
    if "water_rich" in context or "hydrated" in context:
        return "water_context_shard"
    return "basin_context_shard"


def extract_metadata_shards(
    *,
    basin_space_path: Path,
    context_atlas_path: Path,
    metadata_limit: int,
) -> list[dict[str, object]]:
    contexts = {row.get("pdb_id", ""): row for row in read_csv(context_atlas_path)}
    rows: list[dict[str, object]] = []
    for index, row in enumerate(read_csv(basin_space_path)):
        if metadata_limit > 0 and index >= metadata_limit:
            break
        pdb_id = row.get("pdb_id", "")
        context_row = contexts.get(pdb_id, {})
        shard_type = metadata_shard_type(row)
        context_signature = row.get("context_signature", "") or context_row.get("context_fingerprint", "")
        generator_type = generator_type_for_shard(shard_type, context_signature)
        seed = f"{pdb_id}:{row.get('basin_id', '')}:{shard_type}:{context_signature}"
        rows.append(
            {
                "shard_id": f"shard_{stable_hash(seed) % 10**12:012d}",
                "source_dataset": "pdb_metadata_basin_context",
                "source_structure": pdb_id,
                "geometry_npz": "",
                "pdb_id": pdb_id,
                "chain_id": row.get("chain_id", row.get("chain_ids", "")),
                "residue_start": "",
                "residue_end": "",
                "residue_count": "",
                "shard_type": shard_type,
                "generator_type": generator_type,
                "torsion_signature": row.get("ramapath_signature", "ramapath_pending_torsion_record"),
                "secondary_structure_signature": row.get("secondary_structure_signature", ""),
                "contact_signature": row.get("contact_signature", ""),
                "context_signature": context_signature,
                "sequence": "",
                "ramapath_mode": "ganesha_metadata_proxy",
                "selection_rule": "one_context_shard_per_indexed_structure",
                "edge_count": "",
                "source_status": "metadata_context_shard",
                "basin_id": row.get("basin_id", ""),
                "cluster_size": row.get("cluster_size", ""),
                "context_id": context_row.get("context_id", ""),
                "ligands": context_row.get("ligands", ""),
                "metals": context_row.get("metals", ""),
                "waters": context_row.get("waters", ""),
                "interface_support": context_row.get("interface_support", ""),
                "ligand_support": context_row.get("ligand_support", ""),
                "metal_support": context_row.get("metal_support", ""),
            }
        )
    return rows


def generator_key(row: dict[str, object]) -> str:
    return "|".join(
        [
            str(row.get("generator_type", "")),
            str(row.get("torsion_signature", "")),
            str(row.get("secondary_structure_signature", "")),
            str(row.get("contact_signature", "")),
            str(row.get("context_signature", "")),
        ]
    )


def build_generator_clusters(shards: list[dict[str, object]]) -> tuple[list[dict[str, object]], dict[str, str]]:
    grouped: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in shards:
        grouped[generator_key(row)].append(row)
    clusters: list[dict[str, object]] = []
    membership: dict[str, str] = {}
    for key, members in sorted(grouped.items(), key=lambda item: (-len(item[1]), item[0])):
        generator_id = f"generator_{stable_hash(key) % 10**12:012d}"
        representative = sorted(members, key=lambda row: (str(row.get("source_status")) != "coordinate_torsion_shard", str(row.get("shard_id"))))[0]
        for member in members:
            membership[str(member["shard_id"])] = generator_id
        clusters.append(
            {
                "generator_id": generator_id,
                "generator_type": representative.get("generator_type", ""),
                "member_count": len(members),
                "representative_shard": representative.get("shard_id", ""),
                "representative_structure": representative.get("source_structure", ""),
                "torsion_statistics": compact_count_signature([str(row.get("torsion_signature", "")) for row in members]),
                "contact_statistics": compact_count_signature([str(row.get("contact_signature", "")) for row in members]),
                "context_statistics": compact_count_signature([str(row.get("context_signature", "")) for row in members]),
                "coordinate_member_count": sum(str(row.get("source_status")) == "coordinate_torsion_shard" for row in members),
                "metadata_member_count": sum(str(row.get("source_status")) == "metadata_context_shard" for row in members),
            }
        )
    return clusters, membership


def build_group_statistics(
    shards: list[dict[str, object]],
    clusters: list[dict[str, object]],
    membership: dict[str, str],
    basin_shift_rows: list[dict[str, str]],
) -> list[dict[str, object]]:
    by_generator: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in shards:
        by_generator[membership.get(str(row.get("shard_id", "")), "")].append(row)
    max_count = max((len(rows) for rows in by_generator.values()), default=1)
    shift_by_feature = Counter()
    for row in basin_shift_rows:
        driver = str(row.get("context_driver", ""))
        if driver:
            shift_by_feature[driver] += abs(row_float(row.get("delta_occupancy")))
    output: list[dict[str, object]] = []
    cluster_by_id = {str(row.get("generator_id", "")): row for row in clusters}
    for generator_id, members in sorted(by_generator.items()):
        if not generator_id:
            continue
        contexts = {str(row.get("context_signature", "")) for row in members}
        basins = {str(row.get("basin_id", "")) for row in members if row.get("basin_id")}
        structures = {str(row.get("source_structure", "")) for row in members}
        generator_type = str(cluster_by_id.get(generator_id, {}).get("generator_type", ""))
        occupancy_coverage = 0.0
        if "metal" in generator_type or "zinc" in generator_type:
            occupancy_coverage += sum(value for key, value in shift_by_feature.items() if "ZN" in key or "MG" in key or "CA" in key)
        if "ligand" in generator_type:
            occupancy_coverage += sum(value for key, value in shift_by_feature.items() if key and not any(token in key for token in ("chain_count", "ZN", "MG", "CA")))
        if "interface" in generator_type or "packing" in generator_type:
            occupancy_coverage += sum(value for key, value in shift_by_feature.items() if "chain_count" in key)
        output.append(
            {
                "generator_id": generator_id,
                "generator_type": generator_type,
                "recurrence_frequency": len(members),
                "recurrence_fraction": len(members) / max_count,
                "fold_coverage": len(basins),
                "context_coverage": len(contexts),
                "structure_coverage": len(structures),
                "occupancy_coverage_proxy": occupancy_coverage,
                "finite_group_candidate": len(members) >= 20 and len(structures) >= 10,
            }
        )
    return output


def transition_generators(transition_type: str, driver: str) -> tuple[str, str, str]:
    text = f"{transition_type} {driver}".lower()
    if "metal" in text or any(token in text.upper() for token in ("ZN", "MG", "CA", "FE", "MN")):
        return "metal_free_context_generator", "metal_coordination_generator", "metal_support"
    if "apo" in text or "holo" in text or "ligand" in text:
        return "unliganded_context_generator", "ligand_facing_generator", "ligand_support"
    if "assembly" in text or "chain_count" in text or "interface" in text:
        return "interface_free_generator", "interface_packing_generator", "interface_support"
    if "antibody" in text or "antigen" in text:
        return "antigen_free_loop_generator", "interface_packing_generator", "interface_support"
    return "baseline_geometry_generator", "context_shifted_generator", "context_support"


def build_shard_transition_atlas(
    transitions: list[dict[str, str]],
    basin_shift_rows: list[dict[str, str]],
) -> list[dict[str, object]]:
    max_delta_by_transition: dict[str, float] = defaultdict(float)
    for row in basin_shift_rows:
        transition_id = str(row.get("transition_id", ""))
        max_delta_by_transition[transition_id] = max(max_delta_by_transition[transition_id], abs(row_float(row.get("delta_occupancy"))))
    counts: dict[tuple[str, str, str], dict[str, object]] = {}
    for row in transitions:
        source, target, context_feature = transition_generators(str(row.get("transition_type", "")), str(row.get("context_driver", "")))
        key = (source, target, context_feature)
        current = counts.setdefault(
            key,
            {
                "source_shard": source,
                "target_shard": target,
                "context": context_feature,
                "frequency": 0,
                "occupancy_change_sum": 0.0,
                "example_transitions": [],
            },
        )
        current["frequency"] = int(current["frequency"]) + 1
        current["occupancy_change_sum"] = float(current["occupancy_change_sum"]) + max_delta_by_transition.get(str(row.get("transition_id", "")), 0.0)
        examples = current["example_transitions"]
        if isinstance(examples, list) and len(examples) < 5:
            examples.append(row.get("transition_id", ""))
    output: list[dict[str, object]] = []
    for row in counts.values():
        frequency = int(row["frequency"])
        output.append(
            {
                "source_shard": row["source_shard"],
                "target_shard": row["target_shard"],
                "context": row["context"],
                "frequency": frequency,
                "mean_occupancy_change": float(row["occupancy_change_sum"]) / max(1, frequency),
                "example_transitions": unique_join(row["example_transitions"]),
            }
        )
    return sorted(output, key=lambda row: (-int(row["frequency"]), str(row["target_shard"])))


def build_context_generator_shift_table(
    transition_rows: list[dict[str, object]],
    counterfactual_rows: list[dict[str, str]],
) -> list[dict[str, object]]:
    effect_by_feature: dict[str, list[float]] = defaultdict(list)
    for row in counterfactual_rows:
        effect_by_feature[str(row.get("feature_removed", ""))].append(abs(row_float(row.get("delta_occupancy"))))
    output: list[dict[str, object]] = []
    for row in transition_rows:
        feature = str(row.get("context", ""))
        target = str(row.get("target_shard", ""))
        effects = effect_by_feature.get(f"remove_{feature.split('_')[0]}", [])
        if not effects:
            effects = [row_float(row.get("mean_occupancy_change"))]
        effect = sum(effects) / max(1, len(effects))
        confidence = min(1.0, 0.2 + 0.15 * row_float(row.get("frequency")) + 2.0 * effect)
        output.append(
            {
                "context_feature": feature,
                "affected_generators": target,
                "effect_size": effect,
                "confidence": confidence,
                "supporting_transition_frequency": row.get("frequency", ""),
            }
        )
    return output


def build_geometry_shard_benchmark(group_stats: list[dict[str, object]], shift_rows: list[dict[str, str]]) -> list[dict[str, object]]:
    generator_count = len(group_stats)
    finite_candidates = sum(str(row.get("finite_group_candidate", "")).lower() == "true" for row in group_stats)
    nonzero_shift = sum(abs(row_float(row.get("delta_occupancy"))) > 1e-6 for row in shift_rows)
    return [
        {
            "comparison": "current_peg_context_to_basin",
            "metric": "available_shift_examples",
            "value": len(shift_rows),
            "interpretation": "Baseline occupancy-shift supervision rows.",
        },
        {
            "comparison": "generator_peg_context_to_generator_to_basin",
            "metric": "generator_cluster_count",
            "value": generator_count,
            "interpretation": "Candidate reusable geometry-generator classes.",
        },
        {
            "comparison": "generator_peg_context_to_generator_to_basin",
            "metric": "finite_group_candidate_count",
            "value": finite_candidates,
            "interpretation": "Recurring generators with broad structure support.",
        },
        {
            "comparison": "generator_peg_context_to_generator_to_basin",
            "metric": "nonzero_shift_rows",
            "value": nonzero_shift,
            "interpretation": "Current occupancy model sensitivity available for generator mediation.",
        },
    ]


def build_geometry_shard_atlas(
    *,
    out_dir: Path = DEFAULT_OUT_DIR,
    pisces_manifest: Path = DEFAULT_PISCES_MANIFEST,
    basin_space_path: Path = DEFAULT_BASIN_SPACE,
    context_atlas_path: Path = DEFAULT_CONTEXT_ATLAS,
    switching_atlas_path: Path = DEFAULT_SWITCHING_ATLAS,
    context_transition_path: Path = DEFAULT_CONTEXT_TRANSITIONS,
    basin_shift_path: Path = DEFAULT_BASIN_SHIFT,
    counterfactual_shift_path: Path = DEFAULT_COUNTERFACTUAL_SHIFT,
    benchmark_path: Path = DEFAULT_BENCHMARK,
    geometry_limit: int = 500,
    metadata_limit: int = 0,
    sequence_window: int = 24,
    sequence_stride: int = 12,
    include_hbond_motifs: bool = True,
) -> dict[str, object]:
    out_dir.mkdir(parents=True, exist_ok=True)
    coordinate_shards = extract_coordinate_shards(
        manifest_path=pisces_manifest,
        geometry_limit=geometry_limit,
        sequence_window=sequence_window,
        sequence_stride=sequence_stride,
        include_hbond_motifs=include_hbond_motifs,
    )
    metadata_shards = extract_metadata_shards(
        basin_space_path=basin_space_path,
        context_atlas_path=context_atlas_path,
        metadata_limit=metadata_limit,
    )
    shards = coordinate_shards + metadata_shards
    clusters, membership = build_generator_clusters(shards)
    for row in shards:
        row["generator_id"] = membership.get(str(row.get("shard_id", "")), "")
    shift_rows = read_csv(basin_shift_path)
    group_stats = build_group_statistics(shards, clusters, membership, shift_rows)
    transition_rows = read_csv(context_transition_path)
    shard_transitions = build_shard_transition_atlas(transition_rows, shift_rows)
    context_shift = build_context_generator_shift_table(shard_transitions, read_csv(counterfactual_shift_path))
    benchmark_rows = build_geometry_shard_benchmark(group_stats, shift_rows)
    provenance = [
        {"source": "coordinate_shards", "row_count": len(coordinate_shards), "path": str(pisces_manifest)},
        {"source": "metadata_context_shards", "row_count": len(metadata_shards), "path": str(basin_space_path)},
        {"source": "switching_atlas", "row_count": len(read_csv(switching_atlas_path)), "path": str(switching_atlas_path)},
        {"source": "context_transitions", "row_count": len(transition_rows), "path": str(context_transition_path)},
        {"source": "basin_shift_examples", "row_count": len(shift_rows), "path": str(basin_shift_path)},
        {"source": "benchmark_upgrade", "row_count": len(read_csv(benchmark_path)), "path": str(benchmark_path)},
    ]
    write_csv(out_dir / "geometry_shards.csv", shards)
    write_csv(out_dir / "geometry_generator_clusters.csv", clusters)
    write_csv(out_dir / "geometry_group_statistics.csv", group_stats)
    write_csv(out_dir / "shard_transition_atlas.csv", shard_transitions)
    write_csv(out_dir / "context_generator_shift_table.csv", context_shift)
    write_csv(out_dir / "geometry_shard_benchmark.csv", benchmark_rows)
    write_csv(out_dir / "source_provenance.csv", provenance)
    metadata = {
        "shard_count": len(shards),
        "coordinate_shard_count": len(coordinate_shards),
        "metadata_shard_count": len(metadata_shards),
        "generator_cluster_count": len(clusters),
        "finite_group_candidate_count": sum(str(row.get("finite_group_candidate", "")).lower() == "true" for row in group_stats),
        "shard_transition_count": len(shard_transitions),
        "context_generator_shift_count": len(context_shift),
        "geometry_limit": geometry_limit,
        "metadata_limit": metadata_limit,
        "note": "First-pass generator discovery mixes real torsion shards where NPZ geometry exists with full-PDB metadata/context shards.",
    }
    (out_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")
    return metadata


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build PEG geometry shards and candidate geometry-generator groups.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--pisces-manifest", type=Path, default=DEFAULT_PISCES_MANIFEST)
    parser.add_argument("--basin-space", type=Path, default=DEFAULT_BASIN_SPACE)
    parser.add_argument("--context-atlas", type=Path, default=DEFAULT_CONTEXT_ATLAS)
    parser.add_argument("--switching-atlas", type=Path, default=DEFAULT_SWITCHING_ATLAS)
    parser.add_argument("--context-transitions", type=Path, default=DEFAULT_CONTEXT_TRANSITIONS)
    parser.add_argument("--basin-shift", type=Path, default=DEFAULT_BASIN_SHIFT)
    parser.add_argument("--counterfactual-shift", type=Path, default=DEFAULT_COUNTERFACTUAL_SHIFT)
    parser.add_argument("--benchmark", type=Path, default=DEFAULT_BENCHMARK)
    parser.add_argument("--geometry-limit", type=int, default=500)
    parser.add_argument("--metadata-limit", type=int, default=0)
    parser.add_argument("--sequence-window", type=int, default=24)
    parser.add_argument("--sequence-stride", type=int, default=12)
    parser.add_argument("--no-hbond-motifs", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    metadata = build_geometry_shard_atlas(
        out_dir=args.out_dir,
        pisces_manifest=args.pisces_manifest,
        basin_space_path=args.basin_space,
        context_atlas_path=args.context_atlas,
        switching_atlas_path=args.switching_atlas,
        context_transition_path=args.context_transitions,
        basin_shift_path=args.basin_shift,
        counterfactual_shift_path=args.counterfactual_shift,
        benchmark_path=args.benchmark,
        geometry_limit=args.geometry_limit,
        metadata_limit=args.metadata_limit,
        sequence_window=args.sequence_window,
        sequence_stride=args.sequence_stride,
        include_hbond_motifs=not args.no_hbond_motifs,
    )
    print(json.dumps(metadata, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
