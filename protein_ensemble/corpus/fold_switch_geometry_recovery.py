from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from protein_ensemble.chunking.registry import GeometryRecord, basin_labels
from protein_ensemble.corpus.data_expansion import read_csv, row_float, stable_hash, write_csv
from protein_ensemble.corpus.fold_switch_generator_atlas import (
    DEFAULT_BASIN_SPACE,
    DEFAULT_CONTEXT_FEATURES,
    DEFAULT_GENERATOR_PROTOTYPES,
    DEFAULT_GENERATOR_TAXONOMY,
    DEFAULT_OUT_DIR as DEFAULT_RANGE_ATLAS_DIR,
    DEFAULT_PAIR_METRICS,
    DEFAULT_RANGE_FILE,
    DEFAULT_TRANSITION_RECOVERY_CANDIDATES,
    boolish,
    build_basin_linkage,
    build_context_linkage,
    build_grammar_rows,
    build_pair_manifest,
    build_recovery_benchmark,
    choose_context_class,
    choose_taxonomy,
    context_trigger_for,
    load_basin_rows,
    load_prototypes,
    load_taxonomy,
    norm_pdb_chain,
    parse_range,
    range_len,
    row_int,
    target_chains,
    write_grammar_report,
)
from protein_ensemble.corpus.geometry_shards import generator_type_for_shard, torsion_signature
from protein_ensemble.preprocessing.download import download_mmcif
from protein_ensemble.preprocessing.geometry import (
    ATOM_NAMES,
    CA_IDX,
    build_backbone_graph,
    compute_backbone_torsions,
    compute_residue_frames,
)
from protein_ensemble.preprocessing.structure import BackboneChain, StructureParseError, extract_backbone_chain


DEFAULT_OUT_DIR = Path("data/psibelius_fold_switch_geometry_recovery")
DEFAULT_MMCIF_DIR = Path("data/mmcif")
DEFAULT_GRAPH_K = 16
DEFAULT_PRE_SWITCH_WINDOW = 12


@dataclass(frozen=True)
class WindowSelection:
    start_index: int
    end_index: int
    basis: str
    requested_start: int
    requested_end: int
    expected_length: int
    observed_length: int


@dataclass(frozen=True)
class RecoveredWindow:
    manifest: dict[str, object]
    shard: dict[str, object]
    generator: dict[str, object]
    residue_rows: list[dict[str, object]]
    graph_rows: list[dict[str, object]]
    projection: dict[str, object]
    pre_switch_shard: dict[str, object] | None


def find_mmcif_path(mmcif_dir: Path, pdb_id: str) -> Path | None:
    pdb_lower = pdb_id.lower()
    pdb_upper = pdb_id.upper()
    subdir = pdb_lower[1:3]
    candidates = [
        mmcif_dir / f"{pdb_upper}.cif",
        mmcif_dir / f"{pdb_lower}.cif",
        mmcif_dir / f"{pdb_upper}.cif.gz",
        mmcif_dir / f"{pdb_lower}.cif.gz",
        mmcif_dir / subdir / f"{pdb_lower}.cif.gz",
        mmcif_dir / subdir / f"{pdb_lower}.cif",
        mmcif_dir / subdir / f"{pdb_upper}.cif.gz",
        mmcif_dir / subdir / f"{pdb_upper}.cif",
        mmcif_dir / "~" / subdir / f"{pdb_lower}.cif.gz",
        mmcif_dir / "~" / subdir / f"{pdb_lower}.cif",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    matches = list(mmcif_dir.rglob(f"{pdb_lower}.cif*"))
    return matches[0] if matches else None


def residue_number_indices(backbone: BackboneChain, start: int, end: int) -> tuple[int, int] | None:
    if not start or not end:
        return None
    indices = [
        index
        for index, number in enumerate(backbone.residue_numbers)
        if number is not None and start <= int(number) <= end
    ]
    if not indices:
        return None
    return indices[0], indices[-1] + 1


def offset_indices(backbone: BackboneChain, start: int, end: int) -> tuple[int, int] | None:
    if not start or not end:
        return None
    length = len(backbone.sequence)
    if start < 1 or end < 1 or start > length:
        return None
    return start - 1, min(end, length)


def select_window(
    backbone: BackboneChain,
    *,
    predicted_range: str,
    switching_range: str,
    fallback_ranges: list[tuple[str, str]] | None = None,
) -> WindowSelection:
    pred_start, pred_end = parse_range(predicted_range)
    switch_start, switch_end = parse_range(switching_range)
    attempts = [
        ("predicted_residue_numbers", pred_start, pred_end, residue_number_indices(backbone, pred_start, pred_end)),
        ("switching_residue_numbers", switch_start, switch_end, residue_number_indices(backbone, switch_start, switch_end)),
        ("predicted_one_based_offsets", pred_start, pred_end, offset_indices(backbone, pred_start, pred_end)),
        ("switching_one_based_offsets", switch_start, switch_end, offset_indices(backbone, switch_start, switch_end)),
    ]
    for label, value in fallback_ranges or []:
        start, end = parse_range(value)
        attempts.extend(
            [
                (f"{label}_residue_numbers", start, end, residue_number_indices(backbone, start, end)),
                (f"{label}_one_based_offsets", start, end, offset_indices(backbone, start, end)),
            ]
        )
    for basis, start, end, match in attempts:
        if match is None:
            continue
        left, right = match
        if right <= left:
            continue
        return WindowSelection(
            start_index=left,
            end_index=right,
            basis=basis,
            requested_start=start,
            requested_end=end,
            expected_length=range_len(start, end),
            observed_length=right - left,
        )
    raise ValueError(
        "Could not map predicted or switching range to resolved chain residues: "
        f"predicted={predicted_range}, switching={switching_range}, chain_length={len(backbone.sequence)}"
    )


def degree_or_blank(angles: np.ndarray, mask: np.ndarray, index: int, torsion_index: int) -> str:
    if index >= len(angles) or not bool(mask[index, torsion_index]):
        return ""
    return f"{math.degrees(float(angles[index, torsion_index])):.3f}"


def secondary_class_from_labels(labels: list[str]) -> str:
    if not labels:
        return "secondary_pending"
    counts = Counter(labels)
    total = max(1, len(labels))
    alpha_fraction = counts.get("alpha_right", 0) / total
    beta_fraction = counts.get("beta_extended", 0) / total
    turn_fraction = (
        counts.get("turn_bridge", 0)
        + counts.get("loop_or_boundary", 0)
        + counts.get("gly_flexible", 0)
    ) / total
    if alpha_fraction >= 0.45:
        return "helix"
    if beta_fraction >= 0.35:
        return "sheet_pair"
    if turn_fraction >= 0.45:
        return "turn"
    return "secondary_pending"


def secondary_signature(labels: list[str]) -> str:
    counts = Counter(labels)
    return ";".join(f"{label}:{counts[label]}" for label in sorted(counts)) or "secondary_pending"


def contact_signature(coords: np.ndarray, graph) -> tuple[str, dict[str, object]]:
    ca = coords[:, CA_IDX]
    length = len(ca)
    if length <= 1:
        return "single_residue_or_empty_topology", {
            "sequential_edge_count": 0,
            "spatial_edge_count": 0,
            "long_range_contact_count": 0,
            "ca_contact_count_8A": 0,
            "mean_spatial_edge_distance": 0.0,
        }
    edge_index = graph.edge_index
    edge_kind = graph.edge_kind
    edge_distance = graph.edge_distance
    spatial_distances: list[float] = []
    long_range = 0
    spatial_edges = 0
    sequential_edges = 0
    for edge_i in range(edge_kind.shape[0]):
        source = int(edge_index[0, edge_i])
        target = int(edge_index[1, edge_i])
        kind = int(edge_kind[edge_i])
        if kind & 1:
            sequential_edges += 1
        if kind & 2:
            spatial_edges += 1
            spatial_distances.append(float(edge_distance[edge_i]))
            if abs(source - target) >= 4:
                long_range += 1
    deltas = ca[:, None, :] - ca[None, :, :]
    distances = np.linalg.norm(deltas, axis=-1)
    sequence_sep = np.abs(np.arange(length)[:, None] - np.arange(length)[None, :])
    ca_contact_count = int(np.sum((distances <= 8.0) & (sequence_sep >= 3)) // 2)
    bins = [
        f"seq_edges:{sequential_edges}",
        f"spatial_edges:{spatial_edges}",
        f"long_range:{long_range}",
        f"ca8_contacts:{ca_contact_count}",
    ]
    return ";".join(bins), {
        "sequential_edge_count": sequential_edges,
        "spatial_edge_count": spatial_edges,
        "long_range_contact_count": long_range,
        "ca_contact_count_8A": ca_contact_count,
        "mean_spatial_edge_distance": float(np.mean(spatial_distances)) if spatial_distances else 0.0,
    }


def index_context_features(path: Path) -> dict[str, list[dict[str, str]]]:
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in read_csv(path):
        compact = str(row.get("pdb_chain", "")).upper()
        if compact:
            grouped[compact].append(row)
    return grouped


def summarize_context(
    rows_by_chain: dict[str, list[dict[str, str]]],
    *,
    compact: str,
    residue_start: int,
    residue_end: int,
    fallback_start_index: int,
    fallback_end_index: int,
) -> dict[str, object]:
    rows = rows_by_chain.get(compact.upper(), [])
    selected = [
        row
        for row in rows
        if residue_start <= row_int(row.get("residue_number")) <= residue_end
    ]
    if not selected:
        selected = [
            row
            for row in rows
            if fallback_start_index <= row_int(row.get("residue_index")) <= fallback_end_index
        ]

    def mean(field: str) -> float:
        values = [row_float(row.get(field)) for row in selected if row.get(field, "") != ""]
        return float(np.mean(values)) if values else 0.0

    ligand_types = sorted({token for row in selected for token in str(row.get("nearby_ligand_types_6A", "")).split(";") if token})
    ion_types = sorted({token for row in selected for token in str(row.get("nearby_ion_types_6A", "")).split(";") if token})
    return {
        "context_rows": len(selected),
        "mean_interface_contacts": mean("interface_contact_count"),
        "mean_ligand_atoms_6A": mean("nearby_ligand_atom_count_6A"),
        "mean_ion_count_6A": mean("nearby_ion_count_6A"),
        "mean_water_atoms_6A": mean("nearby_water_atom_count_6A"),
        "mean_heteroatom_count_6A": mean("nearby_heteroatom_count_6A"),
        "mean_hydrophobic_environment": mean("local_hydrophobicity_environment"),
        "mean_charge_environment": mean("local_charge_environment"),
        "ligand_types": ";".join(ligand_types),
        "ion_types": ";".join(ion_types),
    }


def context_signature(summary: dict[str, object]) -> str:
    tokens: list[str] = []
    if row_float(summary.get("mean_ion_count_6A")) > 0:
        tokens.append("metal_or_ion_nearby")
    if row_float(summary.get("mean_ligand_atoms_6A")) > 0:
        tokens.append("ligand_nearby")
    if row_float(summary.get("mean_interface_contacts")) >= 2:
        tokens.append("interface_facing")
    if row_float(summary.get("mean_water_atoms_6A")) >= 4:
        tokens.append("hydrated")
    if not tokens:
        tokens.append("local_or_monomeric")
    if summary.get("ligand_types"):
        tokens.append(f"ligands={summary.get('ligand_types')}")
    if summary.get("ion_types"):
        tokens.append(f"ions={summary.get('ion_types')}")
    return ";".join(tokens)


def make_geometry_record(
    *,
    record_id: str,
    sequence: str,
    coords: np.ndarray,
    angles: np.ndarray,
    mask: np.ndarray,
    metadata: dict[str, object],
) -> GeometryRecord:
    return GeometryRecord(
        source_dataset="fold_switch_geometry_recovery",
        record_id=record_id,
        geometry_path=Path(""),
        sequence=sequence,
        coords=coords,
        torsion_angles=angles,
        torsion_mask=mask,
        metadata=metadata,
    )


def write_geometry_npz(
    path: Path,
    *,
    sequence: str,
    coords: np.ndarray,
    angles: np.ndarray,
    sincos: np.ndarray,
    mask: np.ndarray,
    frames: np.ndarray,
    translations: np.ndarray,
    graph,
    residue_numbers: list[int | None],
    residue_names: list[str],
    insertion_codes: list[str],
    metadata: dict[str, object],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        sequence=np.asarray(sequence),
        coords=coords.astype(np.float32),
        torsion_angles=angles.astype(np.float32),
        torsion_sincos=sincos.astype(np.float32),
        torsion_mask=mask.astype(bool),
        frames=frames.astype(np.float32),
        translations=translations.astype(np.float32),
        edge_index=graph.edge_index.astype(np.int64),
        edge_kind=graph.edge_kind.astype(np.uint8),
        edge_distance=graph.edge_distance.astype(np.float32),
        residue_numbers=np.asarray([number if number is not None else -999999 for number in residue_numbers], dtype=np.int32),
        residue_names=np.asarray(residue_names),
        insertion_codes=np.asarray(insertion_codes),
        atom_names=np.asarray(ATOM_NAMES),
        metadata_json=np.asarray(json.dumps(metadata, sort_keys=True)),
    )


def build_residue_rows(
    *,
    pair_id: str,
    side: str,
    pdb_chain: str,
    shard_id: str,
    sequence: str,
    residue_numbers: list[int | None],
    residue_names: list[str],
    insertion_codes: list[str],
    coords: np.ndarray,
    angles: np.ndarray,
    mask: np.ndarray,
    labels: list[str],
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for index, aa in enumerate(sequence):
        atom_values: dict[str, object] = {}
        for atom_i, atom_name in enumerate(ATOM_NAMES):
            atom_values[f"{atom_name}_x"] = f"{float(coords[index, atom_i, 0]):.3f}"
            atom_values[f"{atom_name}_y"] = f"{float(coords[index, atom_i, 1]):.3f}"
            atom_values[f"{atom_name}_z"] = f"{float(coords[index, atom_i, 2]):.3f}"
        rows.append(
            {
                "pair_id": pair_id,
                "side": side,
                "pdb_chain": pdb_chain,
                "shard_id": shard_id,
                "window_offset": index,
                "residue_index": index + 1,
                "residue_number": "" if residue_numbers[index] is None else residue_numbers[index],
                "insertion_code": insertion_codes[index],
                "residue_name": residue_names[index],
                "aa": aa,
                "ramachandran_basin": labels[index],
                "phi_deg": degree_or_blank(angles, mask, index, 0),
                "psi_deg": degree_or_blank(angles, mask, index, 1),
                "omega_deg": degree_or_blank(angles, mask, index, 2),
                **atom_values,
            }
        )
    return rows


def build_graph_rows(
    *,
    pair_id: str,
    side: str,
    pdb_chain: str,
    shard_id: str,
    graph,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for edge_i in range(graph.edge_kind.shape[0]):
        kind = int(graph.edge_kind[edge_i])
        labels = []
        if kind & 1:
            labels.append("sequential")
        if kind & 2:
            labels.append("spatial_knn")
        rows.append(
            {
                "pair_id": pair_id,
                "side": side,
                "pdb_chain": pdb_chain,
                "shard_id": shard_id,
                "source_offset": int(graph.edge_index[0, edge_i]),
                "target_offset": int(graph.edge_index[1, edge_i]),
                "edge_kind": kind,
                "edge_type": ";".join(labels),
                "distance": f"{float(graph.edge_distance[edge_i]):.3f}",
            }
        )
    return rows


def assign_taxonomy(
    *,
    taxonomy_rows: list[dict[str, str]],
    prototypes_by_family: dict[str, dict[str, str]],
    secondary_class: str,
    context_class: str,
) -> tuple[dict[str, str], dict[str, str]]:
    tax = choose_taxonomy(taxonomy_rows, prototypes_by_family, secondary_class, context_class)
    proto = prototypes_by_family.get(tax.get("family_id", ""), {})
    return tax, proto


def build_window_from_backbone(
    *,
    pair: dict[str, object],
    side: str,
    backbone: BackboneChain,
    cif_path: Path,
    predicted_range: str,
    switching_range: str,
    out_dir: Path,
    taxonomy_rows: list[dict[str, str]],
    prototypes_by_family: dict[str, dict[str, str]],
    basin_by_chain: dict[tuple[str, str], dict[str, str]],
    context_by_chain: dict[str, list[dict[str, str]]],
    graph_k: int,
    pre_switch_window: int,
) -> RecoveredWindow:
    pair_id = str(pair["pair_id"])
    compact = str(pair[f"pdb_chain_{side.lower()}"])
    pdb, chain, _ = norm_pdb_chain(compact)
    other_side = "b" if side == "A" else "a"
    selection = select_window(
        backbone,
        predicted_range=predicted_range,
        switching_range=switching_range,
        fallback_ranges=[
            (f"partner_predicted_{other_side}", str(pair.get(f"predicted_range_{other_side}", ""))),
            (f"partner_switching_{other_side}", str(pair.get(f"switching_range_{other_side}", ""))),
        ],
    )
    coords = np.asarray(backbone.coords[selection.start_index : selection.end_index], dtype=np.float32)
    sequence = backbone.sequence[selection.start_index : selection.end_index]
    residue_numbers = backbone.residue_numbers[selection.start_index : selection.end_index]
    residue_names = backbone.residue_names[selection.start_index : selection.end_index]
    insertion_codes = backbone.insertion_codes[selection.start_index : selection.end_index]
    angles, sincos, torsion_mask = compute_backbone_torsions(coords)
    frames, translations = compute_residue_frames(coords)
    graph = build_backbone_graph(coords, k_neighbors=graph_k)
    record = make_geometry_record(
        record_id=f"{compact}:{selection.start_index + 1}-{selection.end_index}",
        sequence=sequence,
        coords=coords,
        angles=angles,
        mask=torsion_mask,
        metadata={"pdb_id": pdb, "chain_id": chain},
    )
    labels = basin_labels(record)
    sec_class = secondary_class_from_labels(labels)
    sec_signature = secondary_signature(labels)
    torsion_sig = torsion_signature(record, list(range(len(sequence))), labels)
    contact_sig, contact_stats = contact_signature(coords, graph)
    residue_start = min(number for number in residue_numbers if number is not None) if any(number is not None for number in residue_numbers) else selection.start_index + 1
    residue_end = max(number for number in residue_numbers if number is not None) if any(number is not None for number in residue_numbers) else selection.end_index
    context_summary = summarize_context(
        context_by_chain,
        compact=compact,
        residue_start=int(residue_start),
        residue_end=int(residue_end),
        fallback_start_index=selection.start_index + 1,
        fallback_end_index=selection.end_index,
    )
    ctx_signature = context_signature(context_summary)
    context_class, context_feature = choose_context_class(context_summary, ctx_signature)
    tax, proto = assign_taxonomy(
        taxonomy_rows=taxonomy_rows,
        prototypes_by_family=prototypes_by_family,
        secondary_class=sec_class,
        context_class=context_class,
    )
    generator_type = generator_type_for_shard("fold_switch_residue_window", ctx_signature)
    if generator_type == "generic_local_geometry_generator" and tax.get("generator_type"):
        generator_type = str(tax.get("generator_type"))
    shard_seed = f"{pair_id}:{side}:{compact}:{selection.basis}:{residue_start}-{residue_end}:{torsion_sig}:{contact_sig}:{ctx_signature}"
    shard_id = f"fsgeom_{stable_hash(shard_seed) % 10**12:012d}"
    generator_id = str(tax.get("generator_id") or tax.get("prototype_generator") or proto.get("prototype_generator") or "")
    if not generator_id:
        generator_id = f"generator_fsgeom_{stable_hash(generator_type + torsion_sig + contact_sig + ctx_signature) % 10**12:012d}"
    basin_source = basin_by_chain.get((pdb, chain), {})
    basin_id = str(basin_source.get("basin_id", ""))
    if not basin_id:
        basin_id = f"basin_fsgeom_{stable_hash(sec_signature + torsion_sig + contact_sig + ctx_signature) % 10**10:010d}"
    geometry_npz = out_dir / "geometry_npz" / f"{compact}_{int(residue_start)}_{int(residue_end)}.npz"
    metadata = {
        "pair_id": pair_id,
        "side": side,
        "pdb_chain": compact,
        "pdb_id": pdb,
        "chain_id": chain,
        "predicted_range": predicted_range,
        "switching_range": switching_range,
        "window_basis": selection.basis,
        "residue_start": int(residue_start),
        "residue_end": int(residue_end),
        "shard_id": shard_id,
        "generator_family": tax.get("family_id", ""),
        "generator_subfamily": tax.get("subfamily_id", ""),
        "basin_id": basin_id,
    }
    write_geometry_npz(
        geometry_npz,
        sequence=sequence,
        coords=coords,
        angles=angles,
        sincos=sincos,
        mask=torsion_mask,
        frames=frames,
        translations=translations,
        graph=graph,
        residue_numbers=residue_numbers,
        residue_names=residue_names,
        insertion_codes=insertion_codes,
        metadata=metadata,
    )
    warning_text = "; ".join(backbone.warnings[:8])
    manifest = {
        "pair_id": pair_id,
        "side": side,
        "pdb_chain": compact,
        "pdb_id": pdb,
        "chain_id": chain,
        "cif_path": str(cif_path),
        "predicted_range": predicted_range,
        "switching_range": switching_range,
        "recovery_status": "recovered_geometry_window",
        "window_basis": selection.basis,
        "requested_start": selection.requested_start,
        "requested_end": selection.requested_end,
        "expected_length": selection.expected_length,
        "observed_residue_count": len(sequence),
        "residue_start": int(residue_start),
        "residue_end": int(residue_end),
        "sequence": sequence,
        "geometry_npz": str(geometry_npz),
        "warning_count": len(backbone.warnings),
        "warnings": warning_text,
    }
    shard = {
        "pair_id": pair_id,
        "side": side,
        "chain_state_id": f"{pair_id}_{side}_{compact}",
        "pdb_chain": compact,
        "pdb_id": pdb,
        "chain_id": chain,
        "shard_id": shard_id,
        "source_dataset": "fold_switch_recovered_geometry",
        "source_structure": compact,
        "geometry_npz": str(geometry_npz),
        "residue_start": int(residue_start),
        "residue_end": int(residue_end),
        "residue_count": len(sequence),
        "predicted_range": predicted_range,
        "switching_range": switching_range,
        "shard_type": "fold_switch_residue_window",
        "generator_type": generator_type,
        "generator_id": generator_id,
        "generator_family": tax.get("family_id", ""),
        "generator_family_name": tax.get("family_name", ""),
        "generator_subfamily": tax.get("subfamily_id", ""),
        "generator_subfamily_name": tax.get("subfamily_name", ""),
        "prototype_shard": proto.get("prototype_shard", tax.get("representative_shard", "")),
        "torsion_signature": torsion_sig,
        "secondary_structure_signature": sec_signature,
        "secondary_class": sec_class,
        "contact_signature": contact_sig,
        "context_signature": ctx_signature,
        "context_class": context_class,
        "context_feature": proto.get("context_feature", context_feature) or context_feature,
        "basin_id": basin_id,
        "source_basin_id": basin_source.get("basin_id", ""),
        "basin_key": basin_source.get("basin_key", ""),
        "sequence": sequence,
        "ramapath_mode": "ganesha_recovered_window",
        "selection_rule": selection.basis,
        "edge_count": len(graph.edge_kind),
        "source_status": "recovered_coordinate_window_shard",
        **contact_stats,
        **context_summary,
    }
    generator = {
        "pair_id": pair_id,
        "side": side,
        "pdb_chain": compact,
        "generator_family": shard["generator_family"],
        "generator_family_name": shard["generator_family_name"],
        "generator_subfamily": shard["generator_subfamily"],
        "generator_subfamily_name": shard["generator_subfamily_name"],
        "generator_id": generator_id,
        "shard_id": shard_id,
        "secondary_structure_signature": sec_signature,
        "torsion_signature": torsion_sig,
        "contact_signature": contact_sig,
        "context_class": context_class,
        "context_feature": shard["context_feature"],
        "basin_id": basin_id,
        "projection_status": "recovered_geometry_window",
    }
    residue_rows = build_residue_rows(
        pair_id=pair_id,
        side=side,
        pdb_chain=compact,
        shard_id=shard_id,
        sequence=sequence,
        residue_numbers=residue_numbers,
        residue_names=residue_names,
        insertion_codes=insertion_codes,
        coords=coords,
        angles=angles,
        mask=torsion_mask,
        labels=labels,
    )
    graph_rows = build_graph_rows(pair_id=pair_id, side=side, pdb_chain=compact, shard_id=shard_id, graph=graph)
    projection = {
        **shard,
        "switching_start": row_int(pair.get(f"switching_start_{side.lower()}")),
        "switching_end": row_int(pair.get(f"switching_end_{side.lower()}")),
        "switching_length": row_int(pair.get(f"switching_length_{side.lower()}")),
        "mean_ligand_atoms_6A": context_summary["mean_ligand_atoms_6A"],
        "mean_ion_count_6A": context_summary["mean_ion_count_6A"],
        "mean_interface_contacts": context_summary["mean_interface_contacts"],
        "mean_water_atoms_6A": context_summary["mean_water_atoms_6A"],
    }
    pre_switch_shard = build_pre_switch_shard(
        pair_id=pair_id,
        side=side,
        compact=compact,
        backbone=backbone,
        window_start=selection.start_index,
        out_dir=out_dir,
        taxonomy_rows=taxonomy_rows,
        prototypes_by_family=prototypes_by_family,
        context_by_chain=context_by_chain,
        pre_switch_window=pre_switch_window,
        graph_k=graph_k,
    )
    return RecoveredWindow(
        manifest=manifest,
        shard=shard,
        generator=generator,
        residue_rows=residue_rows,
        graph_rows=graph_rows,
        projection=projection,
        pre_switch_shard=pre_switch_shard,
    )


def build_pre_switch_shard(
    *,
    pair_id: str,
    side: str,
    compact: str,
    backbone: BackboneChain,
    window_start: int,
    out_dir: Path,
    taxonomy_rows: list[dict[str, str]],
    prototypes_by_family: dict[str, dict[str, str]],
    context_by_chain: dict[str, list[dict[str, str]]],
    pre_switch_window: int,
    graph_k: int,
) -> dict[str, object] | None:
    start = max(0, window_start - pre_switch_window)
    end = window_start
    if end - start < 3:
        return None
    pdb, chain, _ = norm_pdb_chain(compact)
    coords = np.asarray(backbone.coords[start:end], dtype=np.float32)
    sequence = backbone.sequence[start:end]
    residue_numbers = backbone.residue_numbers[start:end]
    angles, sincos, mask = compute_backbone_torsions(coords)
    frames, translations = compute_residue_frames(coords)
    graph = build_backbone_graph(coords, k_neighbors=graph_k)
    record = make_geometry_record(
        record_id=f"pre:{compact}:{start + 1}-{end}",
        sequence=sequence,
        coords=coords,
        angles=angles,
        mask=mask,
        metadata={"pdb_id": pdb, "chain_id": chain},
    )
    labels = basin_labels(record)
    sec_class = secondary_class_from_labels(labels)
    sec_signature = secondary_signature(labels)
    torsion_sig = torsion_signature(record, list(range(len(sequence))), labels)
    contact_sig, contact_stats = contact_signature(coords, graph)
    residue_start = min(number for number in residue_numbers if number is not None) if any(number is not None for number in residue_numbers) else start + 1
    residue_end = max(number for number in residue_numbers if number is not None) if any(number is not None for number in residue_numbers) else end
    context_summary = summarize_context(
        context_by_chain,
        compact=compact,
        residue_start=int(residue_start),
        residue_end=int(residue_end),
        fallback_start_index=start + 1,
        fallback_end_index=end,
    )
    ctx_signature = context_signature(context_summary)
    context_class, context_feature = choose_context_class(context_summary, ctx_signature)
    tax, proto = assign_taxonomy(
        taxonomy_rows=taxonomy_rows,
        prototypes_by_family=prototypes_by_family,
        secondary_class=sec_class,
        context_class=context_class,
    )
    shard_seed = f"pre:{pair_id}:{side}:{compact}:{residue_start}-{residue_end}:{torsion_sig}:{contact_sig}:{ctx_signature}"
    shard_id = f"fspreswitch_{stable_hash(shard_seed) % 10**12:012d}"
    geometry_npz = out_dir / "geometry_npz" / f"{compact}_pre_{int(residue_start)}_{int(residue_end)}.npz"
    metadata = {
        "pair_id": pair_id,
        "side": side,
        "pdb_chain": compact,
        "pre_switch": True,
        "residue_start": int(residue_start),
        "residue_end": int(residue_end),
        "shard_id": shard_id,
        "generator_family": tax.get("family_id", ""),
        "generator_subfamily": tax.get("subfamily_id", ""),
    }
    write_geometry_npz(
        geometry_npz,
        sequence=sequence,
        coords=coords,
        angles=angles,
        sincos=sincos,
        mask=mask,
        frames=frames,
        translations=translations,
        graph=graph,
        residue_numbers=residue_numbers,
        residue_names=backbone.residue_names[start:end],
        insertion_codes=backbone.insertion_codes[start:end],
        metadata=metadata,
    )
    return {
        "pair_id": pair_id,
        "side": side,
        "pdb_chain": compact,
        "pre_switch_shard_id": shard_id,
        "pre_switch_residue_start": int(residue_start),
        "pre_switch_residue_end": int(residue_end),
        "pre_switch_sequence": sequence,
        "pre_switch_generator_family": tax.get("family_id", ""),
        "pre_switch_generator_family_name": tax.get("family_name", ""),
        "pre_switch_generator_subfamily": tax.get("subfamily_id", ""),
        "pre_switch_torsion_signature": torsion_sig,
        "pre_switch_secondary_signature": sec_signature,
        "pre_switch_secondary_class": sec_class,
        "pre_switch_contact_signature": contact_sig,
        "pre_switch_context_signature": ctx_signature,
        "pre_switch_context_class": context_class,
        "pre_switch_context_feature": proto.get("context_feature", context_feature) or context_feature,
        "pre_switch_geometry_npz": str(geometry_npz),
        **{f"pre_switch_{key}": value for key, value in contact_stats.items()},
    }


def load_backbone(
    *,
    pdb_id: str,
    chain_id: str,
    mmcif_dir: Path,
    download: bool,
) -> tuple[BackboneChain, Path]:
    cif_path = find_mmcif_path(mmcif_dir, pdb_id)
    if cif_path is None:
        if not download:
            raise FileNotFoundError(f"Missing mmCIF for {pdb_id}; use --download-missing to fetch it.")
        cif_path = download_mmcif(pdb_id, mmcif_dir)
    return extract_backbone_chain(cif_path, pdb_id, chain_id), cif_path


def recover_geometry_windows(
    *,
    pair_manifest: list[dict[str, object]],
    out_dir: Path,
    mmcif_dir: Path,
    taxonomy_rows: list[dict[str, str]],
    prototypes_by_family: dict[str, dict[str, str]],
    basin_by_chain: dict[tuple[str, str], dict[str, str]],
    context_by_chain: dict[str, list[dict[str, str]]],
    graph_k: int,
    pre_switch_window: int,
    download_missing: bool,
) -> tuple[
    list[dict[str, object]],
    list[dict[str, object]],
    list[dict[str, object]],
    list[dict[str, object]],
    list[dict[str, object]],
    list[dict[str, object]],
    dict[tuple[str, str], dict[str, object]],
]:
    manifests: list[dict[str, object]] = []
    residues: list[dict[str, object]] = []
    shards: list[dict[str, object]] = []
    generators: list[dict[str, object]] = []
    graphs: list[dict[str, object]] = []
    pre_switch: list[dict[str, object]] = []
    projections: dict[tuple[str, str], dict[str, object]] = {}
    chain_cache: dict[tuple[str, str], tuple[BackboneChain, Path]] = {}
    for pair in pair_manifest:
        for side in ("A", "B"):
            compact = str(pair[f"pdb_chain_{side.lower()}"])
            pdb, chain, _ = norm_pdb_chain(compact)
            key = (pdb, chain)
            try:
                if key not in chain_cache:
                    chain_cache[key] = load_backbone(
                        pdb_id=pdb,
                        chain_id=chain,
                        mmcif_dir=mmcif_dir,
                        download=download_missing,
                    )
                backbone, cif_path = chain_cache[key]
                recovered = build_window_from_backbone(
                    pair=pair,
                    side=side,
                    backbone=backbone,
                    cif_path=cif_path,
                    predicted_range=str(pair.get(f"predicted_range_{side.lower()}", "")),
                    switching_range=str(pair.get(f"switching_range_{side.lower()}", "")),
                    out_dir=out_dir,
                    taxonomy_rows=taxonomy_rows,
                    prototypes_by_family=prototypes_by_family,
                    basin_by_chain=basin_by_chain,
                    context_by_chain=context_by_chain,
                    graph_k=graph_k,
                    pre_switch_window=pre_switch_window,
                )
            except (FileNotFoundError, StructureParseError, ValueError) as exc:
                manifests.append(
                    {
                        "pair_id": pair["pair_id"],
                        "side": side,
                        "pdb_chain": compact,
                        "pdb_id": pdb,
                        "chain_id": chain,
                        "predicted_range": pair.get(f"predicted_range_{side.lower()}", ""),
                        "switching_range": pair.get(f"switching_range_{side.lower()}", ""),
                        "recovery_status": "failed_geometry_recovery",
                        "failure_reason": str(exc),
                    }
                )
                continue
            manifests.append(recovered.manifest)
            shards.append(recovered.shard)
            generators.append(recovered.generator)
            residues.extend(recovered.residue_rows)
            graphs.extend(recovered.graph_rows)
            projections[(str(pair["pair_id"]), side)] = recovered.projection
            if recovered.pre_switch_shard is not None:
                pre_switch.append(recovered.pre_switch_shard)
    return manifests, residues, shards, generators, graphs, pre_switch, projections


def rebuild_transitions(pair_manifest: list[dict[str, object]], projections: dict[tuple[str, str], dict[str, object]]) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    transitions: list[dict[str, object]] = []
    atlas_rows: list[dict[str, object]] = []
    for pair in pair_manifest:
        pair_id = str(pair["pair_id"])
        proj_a = projections.get((pair_id, "A"))
        proj_b = projections.get((pair_id, "B"))
        if proj_a is None or proj_b is None:
            continue
        context_trigger = context_trigger_for(proj_a, proj_b)
        transition = {
            "pair_id": pair_id,
            "pdb_chain_a": pair["pdb_chain_a"],
            "pdb_chain_b": pair["pdb_chain_b"],
            "source_generator": proj_a["generator_family"],
            "target_generator": proj_b["generator_family"],
            "source_generator_name": proj_a["generator_family_name"],
            "target_generator_name": proj_b["generator_family_name"],
            "source_subfamily": proj_a["generator_subfamily"],
            "target_subfamily": proj_b["generator_subfamily"],
            "source_shard": proj_a["shard_id"],
            "target_shard": proj_b["shard_id"],
            "source_residue_window": f"{proj_a['residue_start']}-{proj_a['residue_end']}",
            "target_residue_window": f"{proj_b['residue_start']}-{proj_b['residue_end']}",
            "sequence_identity": pair["sequence_identity"],
            "region_length": min(row_int(pair.get("switching_length_a")), row_int(pair.get("switching_length_b"))),
            "context": context_trigger,
            "tm_delta": pair["tm_delta_whole_minus_switch"],
            "rmsd_delta": pair["rmsd_delta_switch_minus_whole"],
            "whole_tm_score": pair["whole_tm_score"],
            "fold_switch_tm_score": pair["fold_switch_tm_score"],
            "whole_rmsd": pair["whole_rmsd"],
            "fold_switch_rmsd": pair["fold_switch_rmsd"],
            "source_basin": proj_a["basin_id"],
            "target_basin": proj_b["basin_id"],
            "basin_shift": str(proj_a["basin_id"]) != str(proj_b["basin_id"]),
            "source_projection_status": "recovered_geometry_window",
            "target_projection_status": "recovered_geometry_window",
            "source_secondary": proj_a["secondary_structure_signature"],
            "target_secondary": proj_b["secondary_structure_signature"],
            "source_contact": proj_a["contact_signature"],
            "target_contact": proj_b["contact_signature"],
        }
        transitions.append(transition)
        atlas_rows.append(
            {
                **transition,
                "source_torsion_signature": proj_a["torsion_signature"],
                "target_torsion_signature": proj_b["torsion_signature"],
                "source_context_signature": proj_a["context_signature"],
                "target_context_signature": proj_b["context_signature"],
                "source_sequence": proj_a["sequence"],
                "target_sequence": proj_b["sequence"],
                "switch_locality": switch_locality(proj_a, proj_b, pair),
            }
        )
    return transitions, atlas_rows


def switch_locality(proj_a: dict[str, object], proj_b: dict[str, object], pair: dict[str, object]) -> str:
    tm_delta = row_float(pair.get("tm_delta_whole_minus_switch"))
    rmsd_delta = row_float(pair.get("rmsd_delta_switch_minus_whole"))
    same_family = str(proj_a.get("generator_family")) == str(proj_b.get("generator_family"))
    same_secondary = str(proj_a.get("secondary_class")) == str(proj_b.get("secondary_class"))
    if same_family and same_secondary and tm_delta < 0.15:
        return "local_geometry_adjustment"
    if not same_family or not same_secondary:
        return "generator_or_secondary_switch"
    if rmsd_delta >= 3.0:
        return "global_or_large_context_shift"
    return "ambiguous_mixed_scale_switch"


def build_pre_switch_outputs(
    *,
    pre_switch_rows: list[dict[str, object]],
    transitions: list[dict[str, object]],
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    by_pair_side = {(str(row.get("pair_id")), str(row.get("side"))): row for row in pre_switch_rows}
    shared_rows: list[dict[str, object]] = []
    precursor_counter: dict[tuple[str, str], list[dict[str, object]]] = defaultdict(list)
    for transition in transitions:
        pair_id = str(transition.get("pair_id"))
        pre_a = by_pair_side.get((pair_id, "A"), {})
        pre_b = by_pair_side.get((pair_id, "B"), {})
        source_pre = str(pre_a.get("pre_switch_generator_family", "")) or "no_pre_switch_window"
        target_pre = str(pre_b.get("pre_switch_generator_family", "")) or "no_pre_switch_window"
        source_switch = str(transition.get("source_generator", ""))
        target_switch = str(transition.get("target_generator", ""))
        shared_family = bool(source_pre and source_pre == target_pre)
        shared_secondary = bool(pre_a and pre_b and pre_a.get("pre_switch_secondary_class") == pre_b.get("pre_switch_secondary_class"))
        precursor = source_pre if shared_family else f"{source_pre}->{target_pre}"
        precursor_counter[(precursor, f"{source_switch}->{target_switch}")].append(transition)
        shared_rows.append(
            {
                "pair_id": pair_id,
                "pdb_chain_a": transition.get("pdb_chain_a", ""),
                "pdb_chain_b": transition.get("pdb_chain_b", ""),
                "source_pre_switch_shard": pre_a.get("pre_switch_shard_id", ""),
                "target_pre_switch_shard": pre_b.get("pre_switch_shard_id", ""),
                "source_pre_switch_generator": source_pre,
                "target_pre_switch_generator": target_pre,
                "source_pre_switch_secondary": pre_a.get("pre_switch_secondary_class", ""),
                "target_pre_switch_secondary": pre_b.get("pre_switch_secondary_class", ""),
                "shared_pre_switch_family": shared_family,
                "shared_pre_switch_secondary": shared_secondary,
                "switch_generator_transition": f"{source_switch}->{target_switch}",
                "precursor_label": precursor,
                "context": transition.get("context", ""),
                "tm_delta": transition.get("tm_delta", ""),
                "rmsd_delta": transition.get("rmsd_delta", ""),
            }
        )
    precursor_rows: list[dict[str, object]] = []
    for (precursor, transition_key), rows in sorted(precursor_counter.items(), key=lambda item: (-len(item[1]), item[0])):
        contexts = Counter(str(row.get("context", "")) for row in rows)
        precursor_rows.append(
            {
                "precursor_generator": precursor,
                "switch_generator_transition": transition_key,
                "frequency": len(rows),
                "context_support": ";".join(f"{context}:{count}" for context, count in contexts.most_common()),
                "average_tm_delta": float(np.mean([row_float(row.get("tm_delta")) for row in rows])),
                "average_rmsd_delta": float(np.mean([row_float(row.get("rmsd_delta")) for row in rows])),
                "example_pairs": ";".join(str(row.get("pair_id", "")) for row in rows[:10]),
            }
        )
    return shared_rows, precursor_rows


def build_supervision_rows(
    *,
    pair_manifest: list[dict[str, object]],
    shards: list[dict[str, object]],
    pre_switch_rows: list[dict[str, object]],
    transitions: list[dict[str, object]],
) -> list[dict[str, object]]:
    transition_by_pair = {str(row.get("pair_id")): row for row in transitions}
    pair_by_id = {str(row.get("pair_id")): row for row in pair_manifest}
    rows: list[dict[str, object]] = []
    for shard in shards:
        pair_id = str(shard.get("pair_id", ""))
        transition = transition_by_pair.get(pair_id, {})
        pair = pair_by_id.get(pair_id, {})
        side = str(shard.get("side", ""))
        rows.append(
            {
                "pair_id": pair_id,
                "pdb_chain": shard.get("pdb_chain", ""),
                "side": side,
                "sequence": shard.get("sequence", ""),
                "context": shard.get("context_signature", ""),
                "residue_window": f"{shard.get('residue_start')}-{shard.get('residue_end')}",
                "shard_id": shard.get("shard_id", ""),
                "generator_family": shard.get("generator_family", ""),
                "generator_subfamily": shard.get("generator_subfamily", ""),
                "basin_label": shard.get("basin_id", ""),
                "transition_label": f"{transition.get('source_generator', '')}->{transition.get('target_generator', '')}",
                "transition_role": "source_state" if side == "A" else "target_state",
                "switch_phase": "switching_region",
                "context_shift_flag": transition.get("context", "") not in {"", "geometry_only"},
                "pre_switch_post_switch_flag": "switching",
                "whole_tm_score": pair.get("whole_tm_score", ""),
                "fold_switch_tm_score": pair.get("fold_switch_tm_score", ""),
            }
        )
    for row in pre_switch_rows:
        pair_id = str(row.get("pair_id", ""))
        transition = transition_by_pair.get(pair_id, {})
        side = str(row.get("side", ""))
        rows.append(
            {
                "pair_id": pair_id,
                "pdb_chain": row.get("pdb_chain", ""),
                "side": side,
                "sequence": row.get("pre_switch_sequence", ""),
                "context": row.get("pre_switch_context_signature", ""),
                "residue_window": f"{row.get('pre_switch_residue_start')}-{row.get('pre_switch_residue_end')}",
                "shard_id": row.get("pre_switch_shard_id", ""),
                "generator_family": row.get("pre_switch_generator_family", ""),
                "generator_subfamily": row.get("pre_switch_generator_subfamily", ""),
                "basin_label": "",
                "transition_label": f"{transition.get('source_generator', '')}->{transition.get('target_generator', '')}",
                "transition_role": "source_pre_switch" if side == "A" else "target_pre_switch",
                "switch_phase": "pre_switch",
                "context_shift_flag": transition.get("context", "") not in {"", "geometry_only"},
                "pre_switch_post_switch_flag": "pre_switch",
                "whole_tm_score": "",
                "fold_switch_tm_score": "",
            }
        )
    return rows


def benchmark_rows(
    *,
    range_atlas_dir: Path,
    transitions: list[dict[str, object]],
    recovery_summary: list[dict[str, object]],
    shared_pre_switch: list[dict[str, object]],
    grammar_rows: list[dict[str, object]],
    manifest: list[dict[str, object]],
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    old_summary = read_csv(range_atlas_dir / "generator_transition_recovery_summary.csv")
    for row in old_summary:
        rows.append(
            {
                "comparison": "range_only_atlas",
                "model": row.get("model", ""),
                "transition_top1": row.get("top1", ""),
                "transition_top5": row.get("top5", ""),
                "recall": row.get("recall", ""),
                "miss_rate": row.get("miss_rate", ""),
                "generator_level_recovery": row.get("recall", ""),
                "basin_linkage_accuracy": "",
                "fold_switch_grammar_consistency": "",
            }
        )
    for row in recovery_summary:
        rows.append(
            {
                "comparison": "geometry_recovered_atlas",
                "model": row.get("model", ""),
                "transition_top1": row.get("top1", ""),
                "transition_top5": row.get("top5", ""),
                "recall": row.get("recall", ""),
                "miss_rate": row.get("miss_rate", ""),
                "generator_level_recovery": row.get("recall", ""),
                "basin_linkage_accuracy": basin_linkage_proxy(transitions),
                "fold_switch_grammar_consistency": grammar_consistency_proxy(transitions, grammar_rows),
            }
        )
    recovered = sum(str(row.get("recovery_status")) == "recovered_geometry_window" for row in manifest)
    rows.append(
        {
            "comparison": "geometry_recovery_coverage",
            "model": "recovered_residue_window_shards",
            "transition_top1": "",
            "transition_top5": "",
            "recall": recovered / max(1, len(manifest)),
            "miss_rate": 1.0 - recovered / max(1, len(manifest)),
            "generator_level_recovery": "",
            "basin_linkage_accuracy": basin_linkage_proxy(transitions),
            "fold_switch_grammar_consistency": grammar_consistency_proxy(transitions, grammar_rows),
            "shared_pre_switch_family_rate": float(np.mean([float(boolish(row.get("shared_pre_switch_family"))) for row in shared_pre_switch])) if shared_pre_switch else 0.0,
        }
    )
    return rows


def basin_linkage_proxy(transitions: list[dict[str, object]]) -> float:
    if not transitions:
        return 0.0
    linked = [
        bool(row.get("source_basin")) and bool(row.get("target_basin")) and str(row.get("source_basin")) != str(row.get("target_basin"))
        for row in transitions
    ]
    return float(np.mean([float(value) for value in linked]))


def grammar_consistency_proxy(transitions: list[dict[str, object]], grammar_rows: list[dict[str, object]]) -> float:
    if not transitions:
        return 0.0
    supported = sum(row_int(row.get("frequency")) for row in grammar_rows if row_int(row.get("frequency")) >= 2)
    return min(1.0, supported / max(1, len(transitions)))


def write_benchmark_report(path: Path, metadata: dict[str, object], benchmark: list[dict[str, object]], precursor_rows: list[dict[str, object]]) -> None:
    lines = [
        "# Fold-Switch Geometry Recovery Benchmark",
        "",
        "This pass rebuilds the fold-switch generator atlas from recovered residue-window backbone geometry rather than range-only projections.",
        "",
        "## Recovery Summary",
        "",
        f"- Pair count: `{metadata.get('pair_count')}`",
        f"- Chain states: `{metadata.get('chain_state_count')}`",
        f"- Recovered chain states: `{metadata.get('recovered_chain_state_count')}`",
        f"- Failed chain states: `{metadata.get('failed_chain_state_count')}`",
        f"- Rebuilt transitions: `{metadata.get('rebuilt_transition_count')}`",
        f"- Pre-switch shared rows: `{metadata.get('pre_switch_shared_count')}`",
        "",
        "## Benchmarks",
        "",
    ]
    for row in benchmark:
        lines.append(
            f"- `{row.get('comparison')}` / `{row.get('model')}`: top-1 `{row.get('transition_top1')}`, top-5 `{row.get('transition_top5')}`, recall `{row.get('recall')}`, BLA `{row.get('basin_linkage_accuracy')}`, grammar `{row.get('fold_switch_grammar_consistency')}`"
        )
    lines.extend(["", "## Top Switch Precursors", ""])
    for row in precursor_rows[:15]:
        lines.append(
            f"- `{row.get('precursor_generator')}` before `{row.get('switch_generator_transition')}`: frequency `{row.get('frequency')}`, contexts `{row.get('context_support')}`"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_pair_reports(out_dir: Path, atlas_rows: list[dict[str, object]], shared_rows: list[dict[str, object]]) -> None:
    report_dir = out_dir / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    shared_by_pair = {str(row.get("pair_id")): row for row in shared_rows}
    for row in atlas_rows:
        pair_id = str(row.get("pair_id"))
        shared = shared_by_pair.get(pair_id, {})
        lines = [
            f"# {pair_id} Fold-Switch Geometry Report",
            "",
            f"- States: `{row.get('pdb_chain_a')}` -> `{row.get('pdb_chain_b')}`",
            f"- Source window: `{row.get('source_residue_window')}`",
            f"- Target window: `{row.get('target_residue_window')}`",
            f"- Generator transition: `{row.get('source_generator')}` -> `{row.get('target_generator')}`",
            f"- Basin transition: `{row.get('source_basin')}` -> `{row.get('target_basin')}`",
            f"- Context trigger: `{row.get('context')}`",
            f"- Switch locality: `{row.get('switch_locality')}`",
            f"- Shared pre-switch family: `{shared.get('shared_pre_switch_family', '')}`",
            f"- Pre-switch precursor: `{shared.get('precursor_label', '')}`",
            "",
            "## Geometry",
            "",
            f"- Source secondary: `{row.get('source_secondary')}`",
            f"- Target secondary: `{row.get('target_secondary')}`",
            f"- Source contact: `{row.get('source_contact')}`",
            f"- Target contact: `{row.get('target_contact')}`",
        ]
        (report_dir / f"{pair_id}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_fold_switch_geometry_recovery(
    *,
    out_dir: Path = DEFAULT_OUT_DIR,
    mmcif_dir: Path = DEFAULT_MMCIF_DIR,
    pair_metrics_path: Path = DEFAULT_PAIR_METRICS,
    range_file_path: Path = DEFAULT_RANGE_FILE,
    generator_taxonomy_path: Path = DEFAULT_GENERATOR_TAXONOMY,
    generator_prototypes_path: Path = DEFAULT_GENERATOR_PROTOTYPES,
    basin_space_path: Path = DEFAULT_BASIN_SPACE,
    context_features_path: Path = DEFAULT_CONTEXT_FEATURES,
    transition_recovery_candidates_path: Path = DEFAULT_TRANSITION_RECOVERY_CANDIDATES,
    range_atlas_dir: Path = DEFAULT_RANGE_ATLAS_DIR,
    graph_k: int = DEFAULT_GRAPH_K,
    pre_switch_window: int = DEFAULT_PRE_SWITCH_WINDOW,
    download_missing: bool = False,
) -> dict[str, object]:
    out_dir.mkdir(parents=True, exist_ok=True)
    pair_manifest = build_pair_manifest(pair_metrics_path, range_file_path)
    taxonomy_by_generator, taxonomy_rows = load_taxonomy(generator_taxonomy_path)
    _ = taxonomy_by_generator
    prototypes_by_family = load_prototypes(generator_prototypes_path)
    basin_by_chain = load_basin_rows(basin_space_path, target_chains(pair_manifest))
    context_by_chain = index_context_features(context_features_path)
    manifests, residues, shards, generators, graphs, pre_switch_rows, projections = recover_geometry_windows(
        pair_manifest=pair_manifest,
        out_dir=out_dir,
        mmcif_dir=mmcif_dir,
        taxonomy_rows=taxonomy_rows,
        prototypes_by_family=prototypes_by_family,
        basin_by_chain=basin_by_chain,
        context_by_chain=context_by_chain,
        graph_k=graph_k,
        pre_switch_window=pre_switch_window,
        download_missing=download_missing,
    )
    transitions, atlas_rows = rebuild_transitions(pair_manifest, projections)
    frequency_rows = build_frequency_rows_local(transitions)
    network_rows = build_network_rows_local(transitions)
    basin_rows = build_basin_linkage(transitions)
    context_rows = build_context_linkage(transitions)
    grammar_rows = build_grammar_rows(transitions, generators)
    recovery_rows, recovery_summary = build_recovery_benchmark(transitions, transition_recovery_candidates_path)
    shared_pre_switch, precursor_rows = build_pre_switch_outputs(pre_switch_rows=pre_switch_rows, transitions=transitions)
    supervision_rows = build_supervision_rows(
        pair_manifest=pair_manifest,
        shards=shards,
        pre_switch_rows=pre_switch_rows,
        transitions=transitions,
    )
    benchmark = benchmark_rows(
        range_atlas_dir=range_atlas_dir,
        transitions=transitions,
        recovery_summary=recovery_summary,
        shared_pre_switch=shared_pre_switch,
        grammar_rows=grammar_rows,
        manifest=manifests,
    )
    metadata = {
        "pair_count": len(pair_manifest),
        "chain_state_count": len(manifests),
        "recovered_chain_state_count": sum(str(row.get("recovery_status")) == "recovered_geometry_window" for row in manifests),
        "failed_chain_state_count": sum(str(row.get("recovery_status")) == "failed_geometry_recovery" for row in manifests),
        "residue_window_rows": len(residues),
        "residue_window_shard_count": len(shards),
        "graph_edge_rows": len(graphs),
        "rebuilt_transition_count": len(transitions),
        "pre_switch_shard_count": len(pre_switch_rows),
        "pre_switch_shared_count": len(shared_pre_switch),
        "precursor_generator_count": len(precursor_rows),
        "grammar_rules": len(grammar_rows),
        "graph_k": graph_k,
        "pre_switch_window": pre_switch_window,
        "outputs": {
            "fold_switch_geometry_recovered_manifest": str(out_dir / "fold_switch_geometry_recovered_manifest.csv"),
            "fold_switch_residue_window_shards": str(out_dir / "fold_switch_residue_window_shards.csv"),
            "fold_switch_generator_transitions_rebuilt": str(out_dir / "fold_switch_generator_transitions_rebuilt.csv"),
            "peg_fold_switch_geometry_training_examples": str(out_dir / "peg_fold_switch_geometry_training_examples.csv"),
        },
    }
    write_csv(out_dir / "fold_switch_geometry_recovered_manifest.csv", manifests)
    write_csv(out_dir / "fold_switch_geometry_recovered_windows.csv", residues)
    write_csv(out_dir / "fold_switch_residue_window_shards.csv", shards)
    write_csv(out_dir / "fold_switch_residue_window_graphs.csv", graphs)
    write_csv(out_dir / "fold_switch_generator_manifest_rebuilt.csv", generators)
    write_csv(out_dir / "fold_switch_generator_transitions_rebuilt.csv", transitions)
    write_csv(out_dir / "fold_switch_generator_atlas_rebuilt.csv", atlas_rows)
    write_csv(out_dir / "generator_switch_frequency_rebuilt.csv", frequency_rows)
    write_csv(out_dir / "generator_switch_network_rebuilt.csv", network_rows)
    write_csv(out_dir / "generator_transition_recovery_benchmark_rebuilt.csv", recovery_rows)
    write_csv(out_dir / "generator_transition_recovery_summary_rebuilt.csv", recovery_summary)
    write_csv(out_dir / "generator_to_basin_shift_rebuilt.csv", basin_rows)
    write_csv(out_dir / "context_generator_transition_rebuilt.csv", context_rows)
    write_csv(out_dir / "fold_switch_grammar_rebuilt.csv", grammar_rows)
    write_csv(out_dir / "pre_switch_shared_shards.csv", shared_pre_switch)
    write_csv(out_dir / "switch_precursor_generators.csv", precursor_rows)
    write_csv(out_dir / "fold_switch_geometry_benchmark.csv", benchmark)
    write_csv(out_dir / "peg_fold_switch_geometry_training_examples.csv", supervision_rows)
    write_grammar_report(
        out_dir / "fold_switch_grammar_report_rebuilt.md",
        grammar_rows,
        frequency_rows,
        recovery_summary,
        {
            "pair_count": len(pair_manifest),
            "transition_count": len(transitions),
            "projection_status_counts": {"recovered_geometry_window": len(shards)},
        },
    )
    write_benchmark_report(out_dir / "fold_switch_geometry_benchmark_report.md", metadata, benchmark, precursor_rows)
    write_pair_reports(out_dir, atlas_rows, shared_pre_switch)
    (out_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")
    return metadata


def build_frequency_rows_local(transitions: list[dict[str, object]]) -> list[dict[str, object]]:
    by_family: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in transitions:
        by_family[str(row.get("source_generator", ""))].append(row)
        by_family[str(row.get("target_generator", ""))].append(row)
    rows: list[dict[str, object]] = []
    for family, items in sorted(by_family.items()):
        partners = Counter(
            str(item.get("target_generator" if item.get("source_generator") == family else "source_generator", ""))
            for item in items
        )
        rows.append(
            {
                "generator_family": family,
                "switch_frequency": len(items),
                "switch_partner_frequency": len(partners),
                "top_switch_partners": ";".join(f"{partner}:{count}" for partner, count in partners.most_common(8)),
                "average_tm_delta": float(np.mean([row_float(item.get("tm_delta")) for item in items])) if items else 0.0,
                "average_rmsd_delta": float(np.mean([row_float(item.get("rmsd_delta")) for item in items])) if items else 0.0,
            }
        )
    return rows


def build_network_rows_local(transitions: list[dict[str, object]]) -> list[dict[str, object]]:
    grouped: dict[tuple[str, str], list[dict[str, object]]] = defaultdict(list)
    for row in transitions:
        grouped[(str(row.get("source_generator", "")), str(row.get("target_generator", "")))].append(row)
    rows: list[dict[str, object]] = []
    for (source, target), items in sorted(grouped.items()):
        contexts = Counter(str(item.get("context", "")) for item in items)
        basin_shift_rate = float(np.mean([float(boolish(item.get("basin_shift"))) for item in items])) if items else 0.0
        rows.append(
            {
                "source_generator_family": source,
                "target_generator_family": target,
                "transition_edge": f"{source}->{target}",
                "frequency": len(items),
                "context": ";".join(f"{context}:{count}" for context, count in contexts.most_common()),
                "occupancy_change": basin_shift_rate,
                "basin_shift_rate": basin_shift_rate,
                "average_tm_delta": float(np.mean([row_float(item.get("tm_delta")) for item in items])) if items else 0.0,
                "average_rmsd_delta": float(np.mean([row_float(item.get("rmsd_delta")) for item in items])) if items else 0.0,
                "example_pairs": ";".join(str(item.get("pair_id", "")) for item in items[:10]),
            }
        )
    return rows


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Recover fold-switch residue-window geometry and rebuild PEG generator transitions.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--mmcif-dir", type=Path, default=DEFAULT_MMCIF_DIR)
    parser.add_argument("--pair-metrics", type=Path, default=DEFAULT_PAIR_METRICS)
    parser.add_argument("--range-file", type=Path, default=DEFAULT_RANGE_FILE)
    parser.add_argument("--generator-taxonomy", type=Path, default=DEFAULT_GENERATOR_TAXONOMY)
    parser.add_argument("--generator-prototypes", type=Path, default=DEFAULT_GENERATOR_PROTOTYPES)
    parser.add_argument("--basin-space", type=Path, default=DEFAULT_BASIN_SPACE)
    parser.add_argument("--context-features", type=Path, default=DEFAULT_CONTEXT_FEATURES)
    parser.add_argument("--transition-recovery-candidates", type=Path, default=DEFAULT_TRANSITION_RECOVERY_CANDIDATES)
    parser.add_argument("--range-atlas-dir", type=Path, default=DEFAULT_RANGE_ATLAS_DIR)
    parser.add_argument("--graph-k", type=int, default=DEFAULT_GRAPH_K)
    parser.add_argument("--pre-switch-window", type=int, default=DEFAULT_PRE_SWITCH_WINDOW)
    parser.add_argument("--download-missing", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    metadata = build_fold_switch_geometry_recovery(
        out_dir=args.out_dir,
        mmcif_dir=args.mmcif_dir,
        pair_metrics_path=args.pair_metrics,
        range_file_path=args.range_file,
        generator_taxonomy_path=args.generator_taxonomy,
        generator_prototypes_path=args.generator_prototypes,
        basin_space_path=args.basin_space,
        context_features_path=args.context_features,
        transition_recovery_candidates_path=args.transition_recovery_candidates,
        range_atlas_dir=args.range_atlas_dir,
        graph_k=args.graph_k,
        pre_switch_window=args.pre_switch_window,
        download_missing=args.download_missing,
    )
    print(json.dumps(metadata, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
