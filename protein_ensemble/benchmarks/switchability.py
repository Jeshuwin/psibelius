from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


@dataclass(frozen=True)
class SpectralState:
    protein_id: str
    pdb_chain: str
    graph_path: Path
    node_count: int
    target_node_count: int
    context_node_count: int
    edge_count: int
    context_edge_count: int
    fiedler_value: float
    spectral_gap: float
    spectral_entropy: float
    eigenvalues: tuple[float, ...]
    embedding: np.ndarray
    node_type: np.ndarray


def safe_float(value: object, default: float = 0.0) -> float:
    if value is None or value == "":
        return default
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    if math.isnan(result) or math.isinf(result):
        return default
    return result


def safe_int(value: object, default: int = 0) -> int:
    return int(round(safe_float(value, float(default))))


def clamp01(value: float) -> float:
    return max(0.0, min(1.0, value))


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists() or path.stat().st_size == 0:
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def normalize_metric(value: float, scale: float) -> float:
    if scale <= 0:
        return 0.0
    return clamp01(value / scale)


def geometry_separation_score(row: dict[str, str]) -> float:
    tm_separation = 1.0 - clamp01(safe_float(row.get("aligned_tm_score_approx"), 1.0))
    rmsd_score = normalize_metric(safe_float(row.get("ca_rmsd_aligned")), 15.0)
    torsion_score = normalize_metric(safe_float(row.get("mean_torsion_displacement_deg")), 120.0)
    return clamp01(0.45 * tm_separation + 0.25 * rmsd_score + 0.30 * torsion_score)


def torsion_manifold_score(row: dict[str, str], boundary_fraction: float) -> float:
    mean_torsion = normalize_metric(safe_float(row.get("mean_torsion_displacement_deg")), 120.0)
    fraction_large = clamp01(safe_float(row.get("fraction_displacement_gt_60deg")))
    rama_shift = clamp01(safe_float(row.get("rama_region_shift_fraction")))
    return clamp01(0.30 * mean_torsion + 0.30 * fraction_large + 0.25 * rama_shift + 0.15 * boundary_fraction)


def split_semicolon(value: object) -> set[str]:
    if value is None:
        return set()
    return {part for part in str(value).split(";") if part}


def unique_join(values: set[str] | list[str]) -> str:
    return ";".join(sorted(set(values)))


def transition_boundary_features(fold_switcher_dir: Path, row: dict[str, str]) -> dict[str, object]:
    sequence_id = row["sequence_id"]
    state_a = row["state_a"]
    state_b = row["state_b"]
    transition_path = fold_switcher_dir / "tables" / "transitions" / f"{sequence_id}_{state_a}_vs_{state_b}.csv"
    if not transition_path.exists():
        reverse_path = fold_switcher_dir / "tables" / "transitions" / f"{sequence_id}_{state_b}_vs_{state_a}.csv"
        transition_path = reverse_path if reverse_path.exists() else transition_path

    rows = read_csv_rows(transition_path)
    if not rows:
        return {
            "ramachandran_boundary_residue_count": 0,
            "ramachandran_boundary_fraction": 0.0,
            "rare_region_residue_count": 0,
            "transition_table": str(transition_path),
        }

    boundary_count = 0
    rare_count = 0
    valid_count = 0
    for item in rows:
        disp = safe_float(item.get("torsion_displacement_deg"))
        region_a = item.get("rama_region_a", "")
        region_b = item.get("rama_region_b", "")
        if disp <= 0:
            continue
        valid_count += 1
        rare = region_a == "other" or region_b == "other"
        changed = str(item.get("region_changed", "")).lower() == "true"
        if rare:
            rare_count += 1
        if changed or (rare and disp >= 30.0):
            boundary_count += 1

    denominator = max(valid_count, 1)
    return {
        "ramachandran_boundary_residue_count": boundary_count,
        "ramachandran_boundary_fraction": boundary_count / denominator,
        "rare_region_residue_count": rare_count,
        "transition_table": str(transition_path),
    }


def residue_context_by_protein(context_dir: Path) -> dict[str, dict[str, list[dict[str, str]]]]:
    rows = read_csv_rows(context_dir / "residue_context_features.csv")
    grouped: dict[str, dict[str, list[dict[str, str]]]] = {}
    for row in rows:
        protein_id = row["protein_id"]
        pdb_chain = row["pdb_chain"]
        grouped.setdefault(protein_id, {}).setdefault(pdb_chain, []).append(row)
    for state_rows in grouped.values():
        for rows_for_state in state_rows.values():
            rows_for_state.sort(key=lambda item: safe_int(item.get("residue_index")))
    return grouped


def pair_chemical_context_features(
    context_rows: dict[str, dict[str, list[dict[str, str]]]],
    protein_id: str,
    state_a: str,
    state_b: str,
) -> dict[str, float]:
    rows_a = context_rows.get(protein_id, {}).get(state_a, [])
    rows_b = context_rows.get(protein_id, {}).get(state_b, [])
    if not rows_a or not rows_b or len(rows_a) != len(rows_b):
        return {
            "mean_abs_water_delta_6A": 0.0,
            "mean_abs_ion_delta_6A": 0.0,
            "mean_abs_ligand_delta_6A": 0.0,
            "mean_abs_metal_coordination_delta": 0.0,
            "mean_abs_electrostatic_delta_8A": 0.0,
            "mean_abs_hydrophobic_delta_8A": 0.0,
            "mean_abs_interface_packing_delta": 0.0,
            "water_network_change_score": 0.0,
            "chemical_change_score": 0.0,
        }

    deltas: dict[str, list[float]] = {
        "water": [],
        "ion": [],
        "ligand": [],
        "metal": [],
        "charge": [],
        "hydrophobic": [],
        "packing": [],
    }
    for row_a, row_b in zip(rows_a, rows_b):
        deltas["water"].append(
            abs(
                safe_float(row_b.get("nearby_water_atom_count_6A"))
                - safe_float(row_a.get("nearby_water_atom_count_6A"))
            )
        )
        deltas["ion"].append(
            abs(safe_float(row_b.get("nearby_ion_count_6A")) - safe_float(row_a.get("nearby_ion_count_6A")))
        )
        deltas["ligand"].append(
            abs(
                safe_float(row_b.get("nearby_ligand_atom_count_6A"))
                - safe_float(row_a.get("nearby_ligand_atom_count_6A"))
            )
        )
        deltas["metal"].append(
            abs(
                safe_float(row_b.get("metal_coordination_count_3A"))
                - safe_float(row_a.get("metal_coordination_count_3A"))
            )
        )
        deltas["charge"].append(
            abs(
                safe_float(row_b.get("charge_environment_score_8A"))
                - safe_float(row_a.get("charge_environment_score_8A"))
            )
        )
        deltas["hydrophobic"].append(
            abs(
                safe_float(row_b.get("hydrophobic_neighbor_residue_count_8A"))
                - safe_float(row_a.get("hydrophobic_neighbor_residue_count_8A"))
            )
        )
        deltas["packing"].append(
            abs(safe_float(row_b.get("interface_contact_count")) - safe_float(row_a.get("interface_contact_count")))
        )

    means = {key: float(np.mean(value)) if value else 0.0 for key, value in deltas.items()}
    water_score = normalize_metric(means["water"], 8.0)
    chemical_score = clamp01(
        0.18 * water_score
        + 0.18 * normalize_metric(means["ion"], 2.0)
        + 0.18 * normalize_metric(means["ligand"], 8.0)
        + 0.12 * normalize_metric(means["metal"], 1.0)
        + 0.17 * normalize_metric(means["charge"], 4.0)
        + 0.17 * normalize_metric(means["hydrophobic"], 6.0)
    )
    return {
        "mean_abs_water_delta_6A": means["water"],
        "mean_abs_ion_delta_6A": means["ion"],
        "mean_abs_ligand_delta_6A": means["ligand"],
        "mean_abs_metal_coordination_delta": means["metal"],
        "mean_abs_electrostatic_delta_8A": means["charge"],
        "mean_abs_hydrophobic_delta_8A": means["hydrophobic"],
        "mean_abs_interface_packing_delta": means["packing"],
        "water_network_change_score": water_score,
        "chemical_change_score": chemical_score,
    }


def load_graph_spectral_state(graph_path: Path, protein_id: str, pdb_chain: str) -> SpectralState:
    with np.load(graph_path) as data:
        node_type = np.asarray(data["node_type"]).astype(str)
        edge_index = np.asarray(data["edge_index"], dtype=np.int64)
        edge_distance = np.asarray(data["edge_distance"], dtype=np.float32)
        edge_kind = np.asarray(data["edge_kind"], dtype=np.uint8)

    node_count = len(node_type)
    if node_count == 0:
        eigenvalues = np.zeros((0,), dtype=np.float32)
        embedding = np.zeros((0, 2), dtype=np.float32)
        return SpectralState(
            protein_id=protein_id,
            pdb_chain=pdb_chain,
            graph_path=graph_path,
            node_count=0,
            target_node_count=0,
            context_node_count=0,
            edge_count=0,
            context_edge_count=0,
            fiedler_value=0.0,
            spectral_gap=0.0,
            spectral_entropy=0.0,
            eigenvalues=tuple(),
            embedding=embedding,
            node_type=node_type,
        )

    adjacency = np.zeros((node_count, node_count), dtype=np.float64)
    if edge_index.size:
        for (src, dst), distance, kind in zip(edge_index.T, edge_distance, edge_kind):
            if src == dst:
                continue
            weight = 1.0 if kind & 1 else math.exp(-float(distance) / 8.0)
            adjacency[src, dst] = max(adjacency[src, dst], weight)
            adjacency[dst, src] = max(adjacency[dst, src], weight)

    degree = adjacency.sum(axis=1)
    inv_sqrt = np.zeros_like(degree)
    positive = degree > 1e-8
    inv_sqrt[positive] = 1.0 / np.sqrt(degree[positive])
    normalized_laplacian = np.eye(node_count) - (inv_sqrt[:, None] * adjacency * inv_sqrt[None, :])
    normalized_laplacian[~positive, ~positive] = 0.0

    eigenvalues, eigenvectors = np.linalg.eigh(normalized_laplacian)
    eigenvalues = np.clip(eigenvalues, 0.0, None)
    eigenvalues.sort()
    if eigenvectors.shape[1] >= 3:
        embedding = eigenvectors[:, 1:3].astype(np.float32)
    elif eigenvectors.shape[1] == 2:
        embedding = np.column_stack([eigenvectors[:, 1], np.zeros(node_count)]).astype(np.float32)
    else:
        embedding = np.zeros((node_count, 2), dtype=np.float32)

    positive_eigs = eigenvalues[eigenvalues > 1e-8]
    if len(positive_eigs):
        probs = positive_eigs / positive_eigs.sum()
        entropy = float(-(probs * np.log(probs)).sum() / math.log(max(len(probs), 2)))
    else:
        entropy = 0.0

    target_mask = node_type == "target_residue"
    context_edge_count = 0
    if edge_index.size:
        src_target = target_mask[edge_index[0]]
        dst_target = target_mask[edge_index[1]]
        context_edge_count = int(np.sum(src_target != dst_target))

    return SpectralState(
        protein_id=protein_id,
        pdb_chain=pdb_chain,
        graph_path=graph_path,
        node_count=node_count,
        target_node_count=int(np.sum(target_mask)),
        context_node_count=int(np.sum(~target_mask)),
        edge_count=int(edge_index.shape[1] if edge_index.size else 0),
        context_edge_count=context_edge_count,
        fiedler_value=float(eigenvalues[1]) if len(eigenvalues) > 1 else 0.0,
        spectral_gap=float(eigenvalues[2] - eigenvalues[1]) if len(eigenvalues) > 2 else 0.0,
        spectral_entropy=entropy,
        eigenvalues=tuple(float(value) for value in eigenvalues[:8]),
        embedding=embedding,
        node_type=node_type,
    )


def load_spectral_features(context_dir: Path) -> tuple[dict[tuple[str, str], SpectralState], list[dict[str, object]]]:
    states: dict[tuple[str, str], SpectralState] = {}
    rows: list[dict[str, object]] = []
    graph_root = context_dir / "context_graphs"
    if not graph_root.exists():
        return states, rows

    for graph_path in sorted(graph_root.glob("*/*.npz")):
        protein_id = graph_path.parent.name
        pdb_chain = graph_path.stem
        state = load_graph_spectral_state(graph_path, protein_id, pdb_chain)
        states[(protein_id, pdb_chain)] = state
        rows.append(
            {
                "row_type": "state",
                "protein_id": protein_id,
                "pdb_chain": pdb_chain,
                "state_a": "",
                "state_b": "",
                "node_count": state.node_count,
                "target_node_count": state.target_node_count,
                "context_node_count": state.context_node_count,
                "edge_count": state.edge_count,
                "context_edge_count": state.context_edge_count,
                "context_node_fraction": state.context_node_count / max(state.node_count, 1),
                "context_edge_fraction": state.context_edge_count / max(state.edge_count, 1),
                "fiedler_value": state.fiedler_value,
                "spectral_gap": state.spectral_gap,
                "spectral_entropy": state.spectral_entropy,
                "eigenvalues": ";".join(f"{value:.6f}" for value in state.eigenvalues),
                "spectral_distance": "",
            }
        )
    return states, rows


def pair_spectral_features(
    spectral_states: dict[tuple[str, str], SpectralState],
    protein_id: str,
    state_a: str,
    state_b: str,
) -> dict[str, float]:
    a = spectral_states.get((protein_id, state_a))
    b = spectral_states.get((protein_id, state_b))
    if a is None or b is None:
        return {
            "spectral_distance": 0.0,
            "spectral_separation_score": 0.0,
            "fiedler_delta": 0.0,
            "spectral_entropy_delta": 0.0,
            "context_node_fraction_delta": 0.0,
            "context_edge_fraction_delta": 0.0,
        }

    eig_a = np.asarray(a.eigenvalues[:6], dtype=np.float32)
    eig_b = np.asarray(b.eigenvalues[:6], dtype=np.float32)
    max_len = max(len(eig_a), len(eig_b), 1)
    eig_a = np.pad(eig_a, (0, max_len - len(eig_a)))
    eig_b = np.pad(eig_b, (0, max_len - len(eig_b)))
    distance = float(np.linalg.norm(eig_a - eig_b))
    context_node_delta = (b.context_node_count / max(b.node_count, 1)) - (
        a.context_node_count / max(a.node_count, 1)
    )
    context_edge_delta = (b.context_edge_count / max(b.edge_count, 1)) - (
        a.context_edge_count / max(a.edge_count, 1)
    )
    return {
        "spectral_distance": distance,
        "spectral_separation_score": normalize_metric(distance, 1.5),
        "fiedler_delta": b.fiedler_value - a.fiedler_value,
        "spectral_entropy_delta": b.spectral_entropy - a.spectral_entropy,
        "context_node_fraction_delta": context_node_delta,
        "context_edge_fraction_delta": context_edge_delta,
    }


def classify_switchability(
    score: float,
    context_trigger_score: float,
    intrinsic_score: float,
    misfold_like_score: float,
) -> str:
    if misfold_like_score >= 0.55 and score < 0.70:
        return "possible_misfold_or_fragment_artifact"
    if score >= 0.72 and context_trigger_score >= 0.58:
        return "context_dependent_dual_fold"
    if score >= 0.72 and intrinsic_score >= 0.45:
        return "likely_intrinsic_dual_fold"
    if score >= 0.50:
        return "moderate_switcher"
    return "weak_switcher"


def score_switcher_rows(
    fold_switcher_dir: Path,
    context_dir: Path,
    spectral_states: dict[tuple[str, str], SpectralState],
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    fold_rows = read_csv_rows(fold_switcher_dir / "summary" / "fold_switcher_summary.csv")
    context_rows = {
        (row["protein_id"], row["state_a"], row["state_b"]): row
        for row in read_csv_rows(context_dir / "summary" / "environment_dependence_summary.csv")
    }
    context_by_protein = residue_context_by_protein(context_dir)
    score_rows: list[dict[str, object]] = []

    for fold_row in fold_rows:
        protein_id = fold_row["sequence_id"]
        state_a = fold_row["state_a"]
        state_b = fold_row["state_b"]
        context_row = context_rows.get((protein_id, state_a, state_b)) or context_rows.get(
            (protein_id, state_b, state_a),
            {},
        )
        boundary = transition_boundary_features(fold_switcher_dir, fold_row)
        chemical = pair_chemical_context_features(context_by_protein, protein_id, state_a, state_b)
        spectral = pair_spectral_features(spectral_states, protein_id, state_a, state_b)

        geom_score = geometry_separation_score(fold_row)
        torsion_score = torsion_manifold_score(
            fold_row,
            safe_float(boundary["ramachandran_boundary_fraction"]),
        )
        context_score = normalize_metric(safe_float(context_row.get("context_dependence_score")), 10.0)
        interface_delta_fraction = (
            safe_float(context_row.get("interface_gain_residue_count"))
            + safe_float(context_row.get("interface_loss_residue_count"))
        ) / max(safe_float(fold_row.get("length"), 1.0), 1.0)
        interface_delta_score = clamp01(interface_delta_fraction * 2.0)
        chemical_score = chemical["chemical_change_score"]
        spectral_score = spectral["spectral_separation_score"]
        high_torsion_interface = clamp01(safe_float(context_row.get("high_torsion_interface_fraction")))

        switchability_score = clamp01(
            0.34 * geom_score
            + 0.24 * torsion_score
            + 0.17 * context_score
            + 0.12 * spectral_score
            + 0.08 * interface_delta_score
            + 0.05 * chemical_score
        )
        context_trigger_score = clamp01(
            0.35 * context_score
            + 0.25 * interface_delta_score
            + 0.18 * chemical_score
            + 0.17 * high_torsion_interface
            + 0.05 * chemical["water_network_change_score"]
        )
        intrinsic_dual_fold_score = clamp01(
            0.45 * geom_score
            + 0.30 * torsion_score
            + 0.20 * spectral_score
            + 0.05 * (1.0 - context_score)
        )
        length = safe_float(fold_row.get("length"))
        length_penalty = 1.0 if length < 25 else (0.5 if length < 40 else 0.0)
        context_support = clamp01(0.5 * context_score + 0.3 * interface_delta_score + 0.2 * chemical_score)
        misfold_like_score = clamp01(
            0.45 * geom_score * (1.0 - context_support)
            + 0.35 * length_penalty
            + 0.20 * (1.0 - spectral_score) * geom_score
        )
        classification = classify_switchability(
            switchability_score,
            context_trigger_score,
            intrinsic_dual_fold_score,
            misfold_like_score,
        )

        score_rows.append(
            {
                "protein_id": protein_id,
                "label": fold_row.get("label", "known_fold_switcher"),
                "state_a": state_a,
                "state_b": state_b,
                "length": safe_int(fold_row.get("length")),
                "switchability_score": switchability_score,
                "geometry_separation_score": geom_score,
                "torsion_manifold_score": torsion_score,
                "context_dependence_score_norm": context_score,
                "interface_delta_score": interface_delta_score,
                "chemical_change_score": chemical_score,
                "spectral_separation_score": spectral_score,
                "context_trigger_score": context_trigger_score,
                "intrinsic_dual_fold_score": intrinsic_dual_fold_score,
                "misfold_like_score": misfold_like_score,
                "classification": classification,
                "aligned_tm_score_approx": safe_float(fold_row.get("aligned_tm_score_approx")),
                "ca_rmsd_aligned": safe_float(fold_row.get("ca_rmsd_aligned")),
                "mean_torsion_displacement_deg": safe_float(fold_row.get("mean_torsion_displacement_deg")),
                "fraction_displacement_gt_60deg": safe_float(fold_row.get("fraction_displacement_gt_60deg")),
                "rama_region_shift_fraction": safe_float(fold_row.get("rama_region_shift_fraction")),
                "ramachandran_boundary_residue_count": boundary["ramachandran_boundary_residue_count"],
                "ramachandran_boundary_fraction": boundary["ramachandran_boundary_fraction"],
                "rare_region_residue_count": boundary["rare_region_residue_count"],
                "mean_context_change_score": safe_float(context_row.get("mean_context_change_score")),
                "max_context_change_score": safe_float(context_row.get("max_context_change_score")),
                "interface_gain_residue_count": safe_int(context_row.get("interface_gain_residue_count")),
                "interface_loss_residue_count": safe_int(context_row.get("interface_loss_residue_count")),
                "ligand_gain_residue_count": safe_int(context_row.get("ligand_gain_residue_count")),
                "ligand_loss_residue_count": safe_int(context_row.get("ligand_loss_residue_count")),
                "high_torsion_interface_fraction": high_torsion_interface,
                "mean_abs_water_delta_6A": chemical["mean_abs_water_delta_6A"],
                "mean_abs_ion_delta_6A": chemical["mean_abs_ion_delta_6A"],
                "mean_abs_ligand_delta_6A": chemical["mean_abs_ligand_delta_6A"],
                "mean_abs_metal_coordination_delta": chemical["mean_abs_metal_coordination_delta"],
                "mean_abs_electrostatic_delta_8A": chemical["mean_abs_electrostatic_delta_8A"],
                "mean_abs_hydrophobic_delta_8A": chemical["mean_abs_hydrophobic_delta_8A"],
                "mean_abs_interface_packing_delta": chemical["mean_abs_interface_packing_delta"],
                "water_network_change_score": chemical["water_network_change_score"],
                "spectral_distance": spectral["spectral_distance"],
                "fiedler_delta": spectral["fiedler_delta"],
                "spectral_entropy_delta": spectral["spectral_entropy_delta"],
                "context_node_fraction_delta": spectral["context_node_fraction_delta"],
                "context_edge_fraction_delta": spectral["context_edge_fraction_delta"],
                "top_switching_residues": fold_row.get("top_switching_residues", ""),
                "top_context_changed_residues": context_row.get("top_context_changed_residues", ""),
            }
        )

    score_rows.sort(key=lambda item: safe_float(item["switchability_score"]), reverse=True)
    summary_rows: list[dict[str, object]] = []
    for rank, row in enumerate(score_rows, start=1):
        summary = dict(row)
        summary["rank"] = rank
        summary_rows.append(summary)
    return score_rows, summary_rows


def control_static_features(control_context_dir: Path) -> list[dict[str, object]]:
    manifest_rows = read_csv_rows(control_context_dir / "context_manifest.csv")
    if not manifest_rows:
        return []
    residue_rows = residue_context_by_protein(control_context_dir)
    spectral_states, _ = load_spectral_features(control_context_dir)
    controls: list[dict[str, object]] = []

    for row in manifest_rows:
        protein_id = row["protein_id"]
        pdb_chain = row["pdb_chain"]
        residues = residue_rows.get(protein_id, {}).get(pdb_chain, [])
        mean_water = float(
            np.mean([safe_float(item.get("nearby_water_atom_count_6A")) for item in residues])
        ) if residues else 0.0
        mean_interface = float(
            np.mean([safe_float(item.get("interface_contact_count")) for item in residues])
        ) if residues else 0.0
        mean_ligand = float(
            np.mean([safe_float(item.get("nearby_ligand_atom_count_6A")) for item in residues])
        ) if residues else 0.0
        mean_ion = float(
            np.mean([safe_float(item.get("nearby_ion_count_6A")) for item in residues])
        ) if residues else 0.0
        spectral = spectral_states.get((protein_id, pdb_chain))
        controls.append(
            {
                "control_id": protein_id,
                "control_pdb_chain": pdb_chain,
                "control_length": safe_int(row.get("length")),
                "control_pair_type": "single_state_control",
                "control_assembly_class": row.get("assembly_class", ""),
                "control_mean_interface_contact_count": mean_interface,
                "control_mean_water_count_6A": mean_water,
                "control_mean_ligand_atom_count_6A": mean_ligand,
                "control_mean_ion_count_6A": mean_ion,
                "control_spectral_entropy": 0.0 if spectral is None else spectral.spectral_entropy,
                "control_fiedler_value": 0.0 if spectral is None else spectral.fiedler_value,
                "control_context_node_fraction": 0.0
                if spectral is None
                else spectral.context_node_count / max(spectral.node_count, 1),
            }
        )
    return controls


def match_controls(score_rows: list[dict[str, object]], controls: list[dict[str, object]]) -> list[dict[str, object]]:
    if not controls:
        return []
    comparison_rows: list[dict[str, object]] = []
    for row in score_rows:
        length = safe_int(row.get("length"))
        control = min(controls, key=lambda item: abs(safe_int(item["control_length"]) - length))
        comparison_rows.append(
            {
                "protein_id": row["protein_id"],
                "state_a": row["state_a"],
                "state_b": row["state_b"],
                "length": length,
                "switchability_score": row["switchability_score"],
                "classification": row["classification"],
                "matched_control_id": control["control_id"],
                "matched_control_pdb_chain": control["control_pdb_chain"],
                "matched_control_length": control["control_length"],
                "length_delta": length - safe_int(control["control_length"]),
                "control_pair_type": control["control_pair_type"],
                "control_assembly_class": control["control_assembly_class"],
                "switcher_mean_interface_packing_delta": row["mean_abs_interface_packing_delta"],
                "control_mean_interface_contact_count": control["control_mean_interface_contact_count"],
                "switcher_mean_water_delta_6A": row["mean_abs_water_delta_6A"],
                "control_mean_water_count_6A": control["control_mean_water_count_6A"],
                "switcher_spectral_entropy_delta": row["spectral_entropy_delta"],
                "control_spectral_entropy": control["control_spectral_entropy"],
                "switcher_context_node_fraction_delta": row["context_node_fraction_delta"],
                "control_context_node_fraction": control["control_context_node_fraction"],
            }
        )
    return comparison_rows


def novel_candidate_rows(score_rows: list[dict[str, object]], limit: int) -> list[dict[str, object]]:
    candidates: list[dict[str, object]] = []
    for row in score_rows:
        if str(row["protein_id"]).startswith("RfaH_"):
            continue
        score = safe_float(row["switchability_score"])
        misfold = safe_float(row["misfold_like_score"])
        if score < 0.50 or misfold >= 0.55:
            continue
        rationale_bits = []
        if safe_float(row["geometry_separation_score"]) >= 0.65:
            rationale_bits.append("large structural separation")
        if safe_float(row["torsion_manifold_score"]) >= 0.55:
            rationale_bits.append("strong torsion/Ramachandran displacement")
        if safe_float(row["context_trigger_score"]) >= 0.55:
            rationale_bits.append("context-coupled switch")
        if safe_float(row["intrinsic_dual_fold_score"]) >= 0.55:
            rationale_bits.append("intrinsic dual-fold signal")
        if safe_float(row["chemical_change_score"]) >= 0.30:
            rationale_bits.append("chemical environment changes")
        if misfold < 0.40:
            rationale_bits.append("low misfold-like penalty")
        candidate = {
            "rank": len(candidates) + 1,
            "protein_id": row["protein_id"],
            "state_a": row["state_a"],
            "state_b": row["state_b"],
            "length": row["length"],
            "switchability_score": row["switchability_score"],
            "classification": row["classification"],
            "context_trigger_score": row["context_trigger_score"],
            "intrinsic_dual_fold_score": row["intrinsic_dual_fold_score"],
            "misfold_like_score": row["misfold_like_score"],
            "candidate_rationale": "; ".join(rationale_bits) or "balanced multi-feature support",
            "top_switching_residues": row["top_switching_residues"],
            "top_context_changed_residues": row["top_context_changed_residues"],
        }
        candidates.append(candidate)
        if len(candidates) >= limit:
            break
    return candidates


def add_pair_spectral_rows(
    spectral_rows: list[dict[str, object]],
    score_rows: list[dict[str, object]],
) -> list[dict[str, object]]:
    rows = list(spectral_rows)
    for row in score_rows:
        rows.append(
            {
                "row_type": "pair",
                "protein_id": row["protein_id"],
                "pdb_chain": "",
                "state_a": row["state_a"],
                "state_b": row["state_b"],
                "node_count": "",
                "target_node_count": "",
                "context_node_count": "",
                "edge_count": "",
                "context_edge_count": "",
                "context_node_fraction": "",
                "context_edge_fraction": "",
                "fiedler_value": "",
                "spectral_gap": "",
                "spectral_entropy": "",
                "eigenvalues": "",
                "spectral_distance": row["spectral_distance"],
            }
        )
    return rows


def plot_rank(score_rows: list[dict[str, object]], out_path: Path) -> None:
    if not score_rows:
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)
    scores = [safe_float(row["switchability_score"]) for row in score_rows]
    labels = [row["protein_id"] for row in score_rows[:25]]
    fig, ax = plt.subplots(figsize=(9.5, 5.2), dpi=160)
    ax.plot(range(1, len(scores) + 1), scores, color="#2f5d7c", lw=2.0)
    ax.scatter(range(1, len(scores) + 1), scores, s=18, color="#2f5d7c")
    ax.set_xlabel("rank")
    ax.set_ylabel("switchability score")
    ax.set_title("Fold-switcher switchability ranking")
    ax.grid(color="#eeeeee")
    for index, label in enumerate(labels[:10], start=1):
        ax.text(index, scores[index - 1] + 0.012, label, rotation=35, fontsize=7)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_component_scatter(score_rows: list[dict[str, object]], out_path: Path) -> None:
    if not score_rows:
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)
    x = [safe_float(row["geometry_separation_score"]) for row in score_rows]
    y = [safe_float(row["context_trigger_score"]) for row in score_rows]
    c = [safe_float(row["switchability_score"]) for row in score_rows]
    fig, ax = plt.subplots(figsize=(6.4, 5.5), dpi=160)
    sc = ax.scatter(x, y, c=c, cmap="viridis", s=42, edgecolors="white", linewidths=0.4)
    ax.set_xlabel("geometry separation score")
    ax.set_ylabel("context trigger score")
    ax.set_title("Intrinsic geometry vs context dependence")
    fig.colorbar(sc, ax=ax, label="switchability score")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_interface_heatmap(score_rows: list[dict[str, object]], out_path: Path, limit: int = 35) -> None:
    if not score_rows:
        return
    rows = score_rows[:limit]
    features = [
        "interface_delta_score",
        "mean_abs_interface_packing_delta",
        "mean_abs_water_delta_6A",
        "mean_abs_ligand_delta_6A",
        "mean_abs_ion_delta_6A",
        "mean_abs_electrostatic_delta_8A",
        "mean_abs_hydrophobic_delta_8A",
    ]
    matrix = np.asarray([[safe_float(row[feature]) for feature in features] for row in rows], dtype=np.float32)
    for col in range(matrix.shape[1]):
        max_value = float(np.max(np.abs(matrix[:, col])))
        if max_value > 0:
            matrix[:, col] = matrix[:, col] / max_value

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8.8, max(5.5, len(rows) * 0.22)), dpi=160)
    im = ax.imshow(matrix, aspect="auto", cmap="magma", vmin=0.0, vmax=1.0)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([row["protein_id"] for row in rows], fontsize=7)
    ax.set_xticks(range(len(features)))
    ax.set_xticklabels(features, rotation=45, ha="right", fontsize=7)
    ax.set_title("Interface and chemical context change signatures")
    fig.colorbar(im, ax=ax, label="column-normalized value")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_switcher_control_comparison(comparison_rows: list[dict[str, object]], out_path: Path) -> None:
    if not comparison_rows:
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)
    x = [safe_float(row["control_mean_interface_contact_count"]) for row in comparison_rows]
    y = [safe_float(row["switcher_mean_interface_packing_delta"]) for row in comparison_rows]
    c = [safe_float(row["switchability_score"]) for row in comparison_rows]
    fig, ax = plt.subplots(figsize=(6.4, 5.4), dpi=160)
    sc = ax.scatter(x, y, c=c, cmap="plasma", s=40, edgecolors="white", linewidths=0.4)
    ax.set_xlabel("matched control mean interface contacts")
    ax.set_ylabel("switcher mean interface contact change")
    ax.set_title("Switcher vs matched non-switcher context baseline")
    fig.colorbar(sc, ax=ax, label="switchability score")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_context_stability(score_rows: list[dict[str, object]], out_path: Path) -> None:
    if not score_rows:
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)
    x = [safe_float(row["context_trigger_score"]) for row in score_rows]
    y = [safe_float(row["intrinsic_dual_fold_score"]) for row in score_rows]
    s = [30 + 90 * safe_float(row["misfold_like_score"]) for row in score_rows]
    fig, ax = plt.subplots(figsize=(6.4, 5.4), dpi=160)
    ax.scatter(x, y, s=s, c="#4778a8", alpha=0.78, edgecolors="white", linewidths=0.4)
    ax.set_xlabel("context trigger score")
    ax.set_ylabel("intrinsic dual-fold score")
    ax.set_title("Context-stabilized vs intrinsic switching")
    ax.grid(color="#eeeeee")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_spectral_embeddings(
    spectral_states: dict[tuple[str, str], SpectralState],
    score_rows: list[dict[str, object]],
    out_dir: Path,
    limit: int,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    selected: set[tuple[str, str]] = set()
    for row in score_rows[:limit]:
        selected.add((str(row["protein_id"]), str(row["state_a"])))
        selected.add((str(row["protein_id"]), str(row["state_b"])))

    for protein_id, pdb_chain in sorted(selected):
        state = spectral_states.get((protein_id, pdb_chain))
        if state is None or len(state.embedding) == 0:
            continue
        target_mask = state.node_type == "target_residue"
        fig, ax = plt.subplots(figsize=(5.5, 5.0), dpi=160)
        ax.scatter(
            state.embedding[~target_mask, 0],
            state.embedding[~target_mask, 1],
            s=18,
            c="#c7a35d",
            alpha=0.55,
            label="context",
        )
        ax.scatter(
            state.embedding[target_mask, 0],
            state.embedding[target_mask, 1],
            s=24,
            c="#2f5d7c",
            alpha=0.85,
            label="target",
        )
        ax.set_title(f"{protein_id} {pdb_chain} spectral embedding")
        ax.set_xlabel("eigenvector 2")
        ax.set_ylabel("eigenvector 3")
        ax.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        fig.savefig(out_dir / f"{protein_id}_{pdb_chain}.png")
        plt.close(fig)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Rank fold-switchers using geometry, context, chemistry, and graph spectra."
    )
    parser.add_argument("--fold-switcher-dir", type=Path, default=Path("data/fold_switchers"))
    parser.add_argument("--context-dir", type=Path, default=Path("data/fold_switcher_context"))
    parser.add_argument("--control-fold-dir", type=Path, default=None)
    parser.add_argument("--control-context-dir", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("data/switchability"))
    parser.add_argument("--candidate-limit", type=int, default=25)
    parser.add_argument("--embedding-limit", type=int, default=20)
    parser.add_argument("--no-plots", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    spectral_states, spectral_rows = load_spectral_features(args.context_dir)
    score_rows, summary_rows = score_switcher_rows(args.fold_switcher_dir, args.context_dir, spectral_states)
    controls = control_static_features(args.control_context_dir) if args.control_context_dir else []
    comparison_rows = match_controls(score_rows, controls)
    candidates = novel_candidate_rows(score_rows, args.candidate_limit)
    spectral_rows_all = add_pair_spectral_rows(spectral_rows, score_rows)

    write_csv(args.out_dir / "switchability_scores.csv", score_rows)
    write_csv(args.out_dir / "switchability_summary.csv", summary_rows)
    write_csv(args.out_dir / "comparison_with_non_switchers.csv", comparison_rows)
    write_csv(args.out_dir / "spectral_features.csv", spectral_rows_all)
    write_csv(args.out_dir / "novel_switcher_candidates.csv", candidates)
    (args.out_dir / "run_metadata.json").write_text(
        json.dumps(
            {
                "fold_switcher_dir": str(args.fold_switcher_dir),
                "context_dir": str(args.context_dir),
                "control_context_dir": "" if args.control_context_dir is None else str(args.control_context_dir),
                "switcher_count": len(score_rows),
                "control_count": len(controls),
                "candidate_count": len(candidates),
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )

    if not args.no_plots:
        figures = args.out_dir / "figures"
        plot_rank(score_rows, figures / "rank_plot.png")
        plot_component_scatter(score_rows, figures / "switchability_components.png")
        plot_interface_heatmap(score_rows, figures / "interface_change_heatmap.png")
        plot_context_stability(score_rows, figures / "context_stability_diagram.png")
        plot_switcher_control_comparison(comparison_rows, figures / "switcher_vs_non_switcher.png")
        plot_spectral_embeddings(
            spectral_states,
            score_rows,
            figures / "spectral_embeddings",
            limit=args.embedding_limit,
        )

    print(
        "Done: "
        f"{len(score_rows)} switcher scores, "
        f"{len(controls)} controls, "
        f"{len(candidates)} candidates. "
        f"Output: {args.out_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
