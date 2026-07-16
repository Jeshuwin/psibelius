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

from protein_ensemble.preprocessing.geometry import (
    C_IDX,
    CA_IDX,
    N_IDX,
    O_IDX,
    compute_backbone_torsions,
    compute_residue_frames,
)


AA1_TO_AA3 = {
    "A": "ALA",
    "R": "ARG",
    "N": "ASN",
    "D": "ASP",
    "C": "CYS",
    "Q": "GLN",
    "E": "GLU",
    "G": "GLY",
    "H": "HIS",
    "I": "ILE",
    "L": "LEU",
    "K": "LYS",
    "M": "MET",
    "F": "PHE",
    "P": "PRO",
    "S": "SER",
    "T": "THR",
    "W": "TRP",
    "Y": "TYR",
    "V": "VAL",
}

# Idealized backbone geometry in Angstrom/radians. These are deliberately
# standard peptide values, not force-field minimization targets.
L_N_CA = 1.458
L_CA_C = 1.525
L_C_N = 1.329
L_C_O = 1.229
ANG_N_CA_C = math.radians(111.2)
ANG_CA_C_N = math.radians(116.2)
ANG_C_N_CA = math.radians(121.7)
ANG_CA_C_O = math.radians(120.8)
DEFAULT_OMEGA = math.pi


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


def row_float(value: object, default: float = 0.0) -> float:
    if value is None or value == "":
        return default
    try:
        parsed = float(str(value))
    except (TypeError, ValueError):
        return default
    if math.isnan(parsed):
        return default
    return parsed


def row_int(value: object, default: int = 0) -> int:
    try:
        return int(float(str(value)))
    except (TypeError, ValueError):
        return default


def safe_id(value: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in value)


def normalize(v: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    norm = np.linalg.norm(v)
    return v / max(norm, eps)


def place_atom(
    atom_a: np.ndarray,
    atom_b: np.ndarray,
    atom_c: np.ndarray,
    *,
    length: float,
    angle: float,
    dihedral: float,
) -> np.ndarray:
    """Place atom D from A-B-C-D internal coordinates."""

    bc = normalize(atom_b - atom_c)
    normal = normalize(np.cross(atom_a - atom_b, atom_c - atom_b))
    m_axis = np.cross(normal, bc)
    dihedral = -dihedral
    direction = (
        math.cos(angle) * bc
        + math.sin(angle) * (math.cos(dihedral) * m_axis + math.sin(dihedral) * normal)
    )
    return atom_c + length * direction


def angle_degrees(atom_a: np.ndarray, atom_b: np.ndarray, atom_c: np.ndarray) -> float:
    left = atom_a - atom_b
    right = atom_c - atom_b
    denom = max(np.linalg.norm(left) * np.linalg.norm(right), 1e-8)
    cosine = float(np.clip(np.dot(left, right) / denom, -1.0, 1.0))
    return math.degrees(math.acos(cosine))


def angle_delta(source: float, target: float) -> float:
    return math.atan2(math.sin(target - source), math.cos(target - source))


def circular_interpolate(source: float, target: float, fraction: float) -> float:
    if np.isnan(source) and np.isnan(target):
        return np.nan
    if np.isnan(source):
        return target
    if np.isnan(target):
        return source
    return source + fraction * angle_delta(source, target)


def default_torsions_for_sequence(sequence: str) -> tuple[np.ndarray, np.ndarray]:
    angles = np.zeros((len(sequence), 3), dtype=np.float32)
    mask = np.ones((len(sequence), 3), dtype=bool)
    for index, aa in enumerate(sequence):
        if aa == "G":
            phi, psi = math.radians(-80.0), math.radians(0.0)
        elif aa == "P":
            phi, psi = math.radians(-65.0), math.radians(145.0)
        else:
            phi, psi = math.radians(-60.0), math.radians(-45.0)
        angles[index] = [phi, psi, DEFAULT_OMEGA]
    if len(sequence):
        mask[0, 0] = False
        mask[-1, 1:] = False
    return angles, mask


@dataclass(frozen=True)
class ContextAnchor:
    context_id: str
    chunk_id: str
    sequence: str
    geometry_npz: Path
    chunk_start: int
    chunk_end: int
    resolved_start: int
    resolved_end: int
    torsion_angles: np.ndarray
    torsion_mask: np.ndarray


def load_context_anchors(context_manifest: str | Path) -> dict[str, ContextAnchor]:
    anchors: dict[str, ContextAnchor] = {}
    for row in read_csv(context_manifest):
        context_id = row.get("context_id", "")
        geometry_path = Path(row.get("geometry_npz", ""))
        if not context_id or not geometry_path.exists():
            continue
        data = np.load(geometry_path, allow_pickle=True)
        anchors[context_id] = ContextAnchor(
            context_id=context_id,
            chunk_id=row.get("chunk_id", ""),
            sequence=str(np.asarray(data["sequence"]).item()),
            geometry_npz=geometry_path,
            chunk_start=row_int(row.get("chunk_start_1based"), default=1),
            chunk_end=row_int(row.get("chunk_end_1based"), default=0),
            resolved_start=row_int(row.get("resolved_uniprot_start"), default=row_int(row.get("chunk_start_1based"), default=1)),
            resolved_end=row_int(row.get("resolved_uniprot_end"), default=0),
            torsion_angles=np.asarray(data["torsion_angles"], dtype=np.float32),
            torsion_mask=np.asarray(data["torsion_mask"], dtype=bool),
        )
    return anchors


def project_anchor_to_full_sequence(
    anchor: ContextAnchor | None,
    sequence: str,
    *,
    fallback_angles: np.ndarray | None = None,
    fallback_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    angles, mask = default_torsions_for_sequence(sequence)
    if fallback_angles is not None:
        fallback_mask = np.ones_like(fallback_angles, dtype=bool) if fallback_mask is None else fallback_mask
        copy_mask = fallback_mask & ~np.isnan(fallback_angles)
        angles[copy_mask] = fallback_angles[copy_mask]
        mask[copy_mask] = True

    if anchor is None:
        if len(sequence):
            mask[0, 0] = False
            mask[-1, 1:] = False
        return angles, mask

    offset = max(0, anchor.resolved_start - anchor.chunk_start)
    for source_index in range(min(anchor.torsion_angles.shape[0], len(anchor.sequence))):
        target_index = offset + source_index
        if target_index < 0 or target_index >= len(sequence):
            continue
        for torsion_index in range(3):
            if anchor.torsion_mask[source_index, torsion_index] and not np.isnan(anchor.torsion_angles[source_index, torsion_index]):
                angles[target_index, torsion_index] = anchor.torsion_angles[source_index, torsion_index]
                mask[target_index, torsion_index] = True

    if len(sequence):
        mask[0, 0] = False
        mask[-1, 1:] = False
        angles[0, 0] = np.nan
        angles[-1, 1:] = np.nan
    return angles, mask


def state_pair_contexts(state_pair: str) -> tuple[str, str]:
    left, sep, right = state_pair.partition("->")
    if not sep:
        return state_pair, state_pair
    return left, right


def interpolation_fraction(candidate: dict[str, str]) -> float:
    basin = candidate.get("basin_id", "")
    if basin == "A":
        return 0.0
    if basin == "B":
        return 1.0
    if basin == "C":
        return 0.5
    if basin == "D":
        return 0.85
    return min(1.0, max(0.0, row_float(candidate.get("diversity_score"), default=0.5)))


def expand_candidate_torsions(
    candidate: dict[str, str],
    anchors: dict[str, ContextAnchor],
) -> tuple[str, np.ndarray, np.ndarray, str]:
    sequence = candidate.get("input_sequence", "")
    context_a, context_b = state_pair_contexts(candidate.get("state_pair", ""))
    anchor_a = anchors.get(context_a)
    anchor_b = anchors.get(context_b)
    if not sequence:
        sequence = anchor_a.sequence if anchor_a is not None else anchor_b.sequence if anchor_b is not None else ""
    if not sequence:
        raise ValueError(f"No sequence found for ensemble candidate {candidate.get('ensemble_id', '')}")

    angles_a, mask_a = project_anchor_to_full_sequence(anchor_a, sequence)
    angles_b, mask_b = project_anchor_to_full_sequence(anchor_b, sequence, fallback_angles=angles_a, fallback_mask=mask_a)
    angles_a, mask_a = project_anchor_to_full_sequence(anchor_a, sequence, fallback_angles=angles_b, fallback_mask=mask_b)

    fraction = interpolation_fraction(candidate)
    angles = np.zeros_like(angles_a)
    mask = mask_a | mask_b
    for index in range(len(sequence)):
        for torsion_index in range(3):
            angles[index, torsion_index] = circular_interpolate(angles_a[index, torsion_index], angles_b[index, torsion_index], fraction)

    if len(sequence):
        angles[0, 0] = np.nan
        angles[-1, 1:] = np.nan
        mask[0, 0] = False
        mask[-1, 1:] = False
    source = "experimental_state_pair_torsions" if anchor_a or anchor_b else "default_residue_torsions"
    return sequence, angles, mask, source


def reconstruct_backbone_from_torsions(angles: np.ndarray) -> np.ndarray:
    length = angles.shape[0]
    if length < 1:
        raise ValueError("Cannot reconstruct an empty backbone")

    build_angles = np.asarray(angles, dtype=np.float64).copy()
    defaults, _ = default_torsions_for_sequence("A" * length)
    build_angles[np.isnan(build_angles)] = defaults[np.isnan(build_angles)]

    coords = np.zeros((length, 4, 3), dtype=np.float64)
    coords[0, N_IDX] = np.asarray([0.0, 0.0, 0.0])
    coords[0, CA_IDX] = np.asarray([L_N_CA, 0.0, 0.0])
    coords[0, C_IDX] = coords[0, CA_IDX] + np.asarray(
        [-L_CA_C * math.cos(ANG_N_CA_C), L_CA_C * math.sin(ANG_N_CA_C), 0.0]
    )

    for index in range(length - 1):
        n_next = place_atom(
            coords[index, N_IDX],
            coords[index, CA_IDX],
            coords[index, C_IDX],
            length=L_C_N,
            angle=ANG_CA_C_N,
            dihedral=float(build_angles[index, 1]),
        )
        ca_next = place_atom(
            coords[index, CA_IDX],
            coords[index, C_IDX],
            n_next,
            length=L_N_CA,
            angle=ANG_C_N_CA,
            dihedral=float(build_angles[index, 2]),
        )
        c_next = place_atom(
            coords[index, C_IDX],
            n_next,
            ca_next,
            length=L_CA_C,
            angle=ANG_N_CA_C,
            dihedral=float(build_angles[index + 1, 0]),
        )
        coords[index, O_IDX] = place_atom(
            coords[index, N_IDX],
            coords[index, CA_IDX],
            coords[index, C_IDX],
            length=L_C_O,
            angle=ANG_CA_C_O,
            dihedral=float(build_angles[index, 1] + math.pi),
        )
        coords[index + 1, N_IDX] = n_next
        coords[index + 1, CA_IDX] = ca_next
        coords[index + 1, C_IDX] = c_next

    coords[-1, O_IDX] = place_atom(
        coords[-1, N_IDX],
        coords[-1, CA_IDX],
        coords[-1, C_IDX],
        length=L_C_O,
        angle=ANG_CA_C_O,
        dihedral=math.radians(135.0),
    )
    return coords.astype(np.float32)


def ramachandran_class(phi: float, psi: float, aa: str) -> str:
    if np.isnan(phi) or np.isnan(psi):
        return "terminal"
    phi_deg = math.degrees(float(phi))
    psi_deg = math.degrees(float(psi))
    if -95 <= phi_deg <= -35 and -80 <= psi_deg <= -5:
        return "allowed_alpha"
    if -180 <= phi_deg <= -40 and (45 <= psi_deg <= 180 or -180 <= psi_deg <= -130):
        return "allowed_beta"
    if aa == "G" and -180 <= phi_deg <= 180 and -180 <= psi_deg <= 180:
        return "glycine_allowed"
    if 20 <= phi_deg <= 100 and -20 <= psi_deg <= 120:
        return "allowed_left_alpha"
    if -110 <= phi_deg <= -35 and -5 < psi_deg < 45:
        return "boundary_turn"
    return "rare_or_boundary"


def validate_geometry(sequence: str, coords: np.ndarray, angles: np.ndarray) -> dict[str, object]:
    distances: dict[str, list[float]] = {
        "N_CA": [],
        "CA_C": [],
        "C_N": [],
        "C_O": [],
    }
    angle_values: dict[str, list[float]] = {
        "N_CA_C": [],
        "CA_C_N": [],
        "C_N_CA": [],
        "CA_C_O": [],
    }
    for index in range(len(sequence)):
        distances["N_CA"].append(float(np.linalg.norm(coords[index, N_IDX] - coords[index, CA_IDX])))
        distances["CA_C"].append(float(np.linalg.norm(coords[index, CA_IDX] - coords[index, C_IDX])))
        distances["C_O"].append(float(np.linalg.norm(coords[index, C_IDX] - coords[index, O_IDX])))
        angle_values["N_CA_C"].append(angle_degrees(coords[index, N_IDX], coords[index, CA_IDX], coords[index, C_IDX]))
        angle_values["CA_C_O"].append(angle_degrees(coords[index, CA_IDX], coords[index, C_IDX], coords[index, O_IDX]))
        if index < len(sequence) - 1:
            distances["C_N"].append(float(np.linalg.norm(coords[index, C_IDX] - coords[index + 1, N_IDX])))
            angle_values["CA_C_N"].append(angle_degrees(coords[index, CA_IDX], coords[index, C_IDX], coords[index + 1, N_IDX]))
            angle_values["C_N_CA"].append(angle_degrees(coords[index, C_IDX], coords[index + 1, N_IDX], coords[index + 1, CA_IDX]))

    targets = {
        "N_CA": L_N_CA,
        "CA_C": L_CA_C,
        "C_N": L_C_N,
        "C_O": L_C_O,
        "N_CA_C": math.degrees(ANG_N_CA_C),
        "CA_C_N": math.degrees(ANG_CA_C_N),
        "C_N_CA": math.degrees(ANG_C_N_CA),
        "CA_C_O": math.degrees(ANG_CA_C_O),
    }
    max_bond_error = max(
        abs(value - targets[name]) for name, values in distances.items() for value in values
    )
    max_angle_error = max(
        abs(value - targets[name]) for name, values in angle_values.items() for value in values
    )

    ca_clashes = 0
    atom_clashes = 0
    ca = coords[:, CA_IDX]
    for i in range(len(sequence)):
        for j in range(i + 2, len(sequence)):
            if np.linalg.norm(ca[i] - ca[j]) < 3.0:
                ca_clashes += 1
    flat_atoms = coords.reshape((-1, 3))
    flat_meta = [(residue_index, atom_index) for residue_index in range(len(sequence)) for atom_index in range(4)]
    for i in range(flat_atoms.shape[0]):
        res_i, atom_i = flat_meta[i]
        for j in range(i + 1, flat_atoms.shape[0]):
            res_j, atom_j = flat_meta[j]
            if abs(res_i - res_j) <= 1:
                continue
            if np.linalg.norm(flat_atoms[i] - flat_atoms[j]) < 2.0:
                atom_clashes += 1

    rama_counts = {"allowed": 0, "boundary": 0, "rare": 0}
    for index, aa in enumerate(sequence):
        label = ramachandran_class(angles[index, 0], angles[index, 1], aa)
        if label.startswith("allowed") or label == "glycine_allowed":
            rama_counts["allowed"] += 1
        elif label == "boundary_turn" or label == "terminal":
            rama_counts["boundary"] += 1
        else:
            rama_counts["rare"] += 1

    length = max(1, len(sequence))
    return {
        "length": len(sequence),
        "max_bond_length_error_A": max_bond_error,
        "max_bond_angle_error_deg": max_angle_error,
        "ca_clash_count": ca_clashes,
        "backbone_atom_clash_count": atom_clashes,
        "ramachandran_allowed_count": rama_counts["allowed"],
        "ramachandran_boundary_count": rama_counts["boundary"],
        "ramachandran_rare_count": rama_counts["rare"],
        "ramachandran_allowed_fraction": rama_counts["allowed"] / length,
        "geometry_pass": max_bond_error < 0.03 and max_angle_error < 1.0,
        "steric_pass": ca_clashes == 0 and atom_clashes == 0,
    }


def write_pdb(sequence: str, coords: np.ndarray, out_path: str | Path, *, model_name: str) -> None:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    atom_names = ("N", "CA", "C", "O")
    lines = [f"REMARK PSIBELIUS GANESHA TORSION PATH MODEL {model_name}\n"]
    serial = 1
    for index, aa in enumerate(sequence, start=1):
        resname = AA1_TO_AA3.get(aa, "UNK")
        for atom_index, atom_name in enumerate(atom_names):
            element = atom_name[0]
            atom_label = f" {atom_name:<3}" if len(atom_name) < 4 and len(element) == 1 else f"{atom_name:<4}"[:4]
            x, y, z = coords[index - 1, atom_index]
            lines.append(
                f"ATOM  {serial:5d} {atom_label} {resname:>3} A{index:4d}    "
                f"{x:8.3f}{y:8.3f}{z:8.3f}{1.00:6.2f}{0.00:6.2f}          {element:>2s}\n"
            )
            serial += 1
    lines.append("TER\nEND\n")
    out_path.write_text("".join(lines), encoding="ascii")


def write_npz_record(
    sequence: str,
    coords: np.ndarray,
    torsions: np.ndarray,
    torsion_mask: np.ndarray,
    out_path: str | Path,
    metadata: dict[str, object],
) -> None:
    frames, frame_origins = compute_residue_frames(coords)
    sincos = np.zeros((len(sequence), 3, 2), dtype=np.float32)
    sincos[..., 0] = np.where(torsion_mask, np.sin(torsions), 0.0)
    sincos[..., 1] = np.where(torsion_mask, np.cos(torsions), 0.0)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        sequence=np.asarray(sequence),
        coords=coords.astype(np.float32),
        mask=np.ones((len(sequence),), dtype=bool),
        torsion_angles=torsions.astype(np.float32),
        torsion_sincos=sincos.astype(np.float32),
        torsion_mask=torsion_mask,
        frames=frames.astype(np.float32),
        frame_origins=frame_origins.astype(np.float32),
        metadata_json=np.asarray(json.dumps(metadata, sort_keys=True)),
    )


def ca_rmsd(coords_a: np.ndarray, coords_b: np.ndarray) -> float:
    length = min(coords_a.shape[0], coords_b.shape[0])
    if length == 0:
        return 0.0
    a = coords_a[:length, CA_IDX]
    b = coords_b[:length, CA_IDX]
    a_centered = a - np.mean(a, axis=0, keepdims=True)
    b_centered = b - np.mean(b, axis=0, keepdims=True)
    covariance = a_centered.T @ b_centered
    u, _, vt = np.linalg.svd(covariance)
    rotation = vt.T @ u.T
    if np.linalg.det(rotation) < 0:
        vt[-1] *= -1
        rotation = vt.T @ u.T
    aligned = a_centered @ rotation
    return float(np.sqrt(np.mean(np.sum((aligned - b_centered) ** 2, axis=1))))


def contact_similarity(coords_a: np.ndarray, coords_b: np.ndarray, threshold: float = 8.0) -> float:
    length = min(coords_a.shape[0], coords_b.shape[0])
    if length < 3:
        return 1.0
    ca_a = coords_a[:length, CA_IDX]
    ca_b = coords_b[:length, CA_IDX]
    da = np.linalg.norm(ca_a[:, None, :] - ca_a[None, :, :], axis=-1) < threshold
    db = np.linalg.norm(ca_b[:, None, :] - ca_b[None, :, :] - 0.0, axis=-1) < threshold
    mask = np.triu(np.ones((length, length), dtype=bool), k=3)
    set_a = da & mask
    set_b = db & mask
    union = np.logical_or(set_a, set_b).sum()
    if union == 0:
        return 1.0
    return float(np.logical_and(set_a, set_b).sum() / union)


def plot_backbone_overlay(group_rows: list[dict[str, object]], coords_by_ensemble: dict[str, np.ndarray], out_path: Path) -> None:
    fig = plt.figure(figsize=(7, 5))
    ax = fig.add_subplot(111, projection="3d")
    for row in group_rows[:6]:
        coords = coords_by_ensemble[str(row["ensemble_id"])]
        ca = coords[:, CA_IDX]
        ax.plot(ca[:, 0], ca[:, 1], ca[:, 2], label=f"{row['basin_id']}:{row['basin_role']}")
    ax.set_title(str(group_rows[0]["protein"]))
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")
    ax.legend(fontsize=7)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_ramapath_overlay(group_rows: list[dict[str, object]], torsions_by_ensemble: dict[str, np.ndarray], out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5, 5))
    for row in group_rows[:6]:
        torsions = torsions_by_ensemble[str(row["ensemble_id"])]
        valid = ~np.isnan(torsions[:, 0]) & ~np.isnan(torsions[:, 1])
        ax.scatter(
            np.degrees(torsions[valid, 0]),
            np.degrees(torsions[valid, 1]),
            s=12,
            alpha=0.65,
            label=f"{row['basin_id']}",
        )
    ax.set_xlim(-180, 180)
    ax.set_ylim(-180, 180)
    ax.set_xlabel("phi")
    ax.set_ylabel("psi")
    ax.set_title("Ramapath Basin Overlay")
    ax.legend(fontsize=7)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_diversity(group_rows: list[dict[str, object]], diversity_rows: list[dict[str, object]], out_path: Path) -> None:
    labels = [str(row["basin_id"]) for row in group_rows]
    n = len(labels)
    matrix = np.zeros((n, n), dtype=np.float32)
    index = {str(row["ensemble_id"]): i for i, row in enumerate(group_rows)}
    for row in diversity_rows:
        i = index.get(str(row["ensemble_id_a"]))
        j = index.get(str(row["ensemble_id_b"]))
        if i is None or j is None:
            continue
        matrix[i, j] = matrix[j, i] = row_float(row["ca_rmsd"])
    fig, ax = plt.subplots(figsize=(4.5, 4))
    image = ax.imshow(matrix, cmap="viridis")
    ax.set_xticks(range(n), labels=labels)
    ax.set_yticks(range(n), labels=labels)
    ax.set_title("CA RMSD")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def group_candidate_rows(rows: list[dict[str, object]]) -> dict[tuple[str, str], list[dict[str, object]]]:
    grouped: dict[tuple[str, str], list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        grouped[(str(row["chunk_id"]), str(row["state_pair"]))].append(row)
    return dict(grouped)


def build_torsion_path_samples(
    *,
    ensemble_candidates_path: Path,
    context_manifest_path: Path,
    out_dir: Path,
    max_ensembles: int | None = None,
    max_plot_groups: int = 24,
) -> dict[str, object]:
    candidates = read_csv(ensemble_candidates_path)
    if max_ensembles is not None:
        candidates = candidates[:max_ensembles]
    anchors = load_context_anchors(context_manifest_path)
    out_dir.mkdir(parents=True, exist_ok=True)

    torsion_rows: list[dict[str, object]] = []
    validation_rows: list[dict[str, object]] = []
    structure_rows: list[dict[str, object]] = []
    coords_by_ensemble: dict[str, np.ndarray] = {}
    torsions_by_ensemble: dict[str, np.ndarray] = {}

    for candidate in candidates:
        sequence, torsions, torsion_mask, torsion_source = expand_candidate_torsions(candidate, anchors)
        coords = reconstruct_backbone_from_torsions(torsions)
        computed_torsions, _, computed_mask = compute_backbone_torsions(coords)
        validation = validate_geometry(sequence, coords, torsions)

        protein_dir = out_dir / "ensemble_structures" / safe_id(candidate.get("chunk_id") or candidate.get("protein", "protein"))
        state_dir = protein_dir / safe_id(candidate.get("state_pair", "state_pair"))
        pdb_path = state_dir / f"basin_{candidate.get('ensemble_rank', '0')}_{safe_id(candidate.get('basin_id', 'X'))}.pdb"
        npz_path = state_dir / f"basin_{candidate.get('ensemble_rank', '0')}_{safe_id(candidate.get('basin_id', 'X'))}.npz"
        write_pdb(sequence, coords, pdb_path, model_name=candidate.get("ensemble_id", "ensemble"))
        metadata = {
            "ensemble_candidate": candidate,
            "torsion_source": torsion_source,
            "note": "Idealized Ganesha-mode torsion-path reconstruction; no MD/OpenMM minimization.",
        }
        write_npz_record(sequence, coords, torsions, torsion_mask, npz_path, metadata)

        ensemble_id = candidate.get("ensemble_id", "")
        coords_by_ensemble[ensemble_id] = coords
        torsions_by_ensemble[ensemble_id] = torsions
        structure_rows.append(
            {
                **candidate,
                "pdb_path": str(pdb_path),
                "geometry_npz": str(npz_path),
                "torsion_source": torsion_source,
                "reconstruction_mode": "ideal_internal_coordinates",
            }
        )
        validation_rows.append(
            {
                "ensemble_id": ensemble_id,
                "protein": candidate.get("protein", ""),
                "chunk_id": candidate.get("chunk_id", ""),
                "state_pair": candidate.get("state_pair", ""),
                "basin_id": candidate.get("basin_id", ""),
                **validation,
            }
        )
        for index, aa in enumerate(sequence, start=1):
            phi, psi, omega = torsions[index - 1]
            torsion_rows.append(
                {
                    "ensemble_id": ensemble_id,
                    "protein": candidate.get("protein", ""),
                    "chunk_id": candidate.get("chunk_id", ""),
                    "state_pair": candidate.get("state_pair", ""),
                    "basin_id": candidate.get("basin_id", ""),
                    "residue_index": index,
                    "aa": aa,
                    "phi_rad": "" if np.isnan(phi) else float(phi),
                    "psi_rad": "" if np.isnan(psi) else float(psi),
                    "omega_rad": "" if np.isnan(omega) else float(omega),
                    "phi_deg": "" if np.isnan(phi) else math.degrees(float(phi)),
                    "psi_deg": "" if np.isnan(psi) else math.degrees(float(psi)),
                    "omega_deg": "" if np.isnan(omega) else math.degrees(float(omega)),
                    "rama_class": ramachandran_class(phi, psi, aa),
                    "torsion_mask_phi": bool(torsion_mask[index - 1, 0]),
                    "torsion_mask_psi": bool(torsion_mask[index - 1, 1]),
                    "torsion_mask_omega": bool(torsion_mask[index - 1, 2]),
                    "recomputed_phi_deg": "" if np.isnan(computed_torsions[index - 1, 0]) else math.degrees(float(computed_torsions[index - 1, 0])),
                    "recomputed_psi_deg": "" if np.isnan(computed_torsions[index - 1, 1]) else math.degrees(float(computed_torsions[index - 1, 1])),
                    "recomputed_omega_deg": "" if np.isnan(computed_torsions[index - 1, 2]) else math.degrees(float(computed_torsions[index - 1, 2])),
                    "recomputed_mask_phi": bool(computed_mask[index - 1, 0]),
                    "recomputed_mask_psi": bool(computed_mask[index - 1, 1]),
                    "recomputed_mask_omega": bool(computed_mask[index - 1, 2]),
                }
            )

    diversity_rows: list[dict[str, object]] = []
    grouped = group_candidate_rows(structure_rows)
    for (_, _), group in grouped.items():
        group = sorted(group, key=lambda row: row_int(row.get("ensemble_rank"), default=999))
        for i, left in enumerate(group):
            for right in group[i + 1 :]:
                coords_left = coords_by_ensemble[str(left["ensemble_id"])]
                coords_right = coords_by_ensemble[str(right["ensemble_id"])]
                rmsd = ca_rmsd(coords_left, coords_right)
                contact = contact_similarity(coords_left, coords_right)
                length = min(coords_left.shape[0], coords_right.shape[0])
                tm_like = 1.0 / (1.0 + rmsd / max(1.0, 1.24 * (length - 15) ** (1.0 / 3.0) - 1.8 if length > 15 else 1.0))
                diversity_rows.append(
                    {
                        "protein": left.get("protein", ""),
                        "chunk_id": left.get("chunk_id", ""),
                        "state_pair": left.get("state_pair", ""),
                        "ensemble_id_a": left.get("ensemble_id", ""),
                        "ensemble_id_b": right.get("ensemble_id", ""),
                        "basin_a": left.get("basin_id", ""),
                        "basin_b": right.get("basin_id", ""),
                        "ca_rmsd": rmsd,
                        "contact_map_similarity": contact,
                        "tm_score_approx": tm_like,
                    }
                )

    write_csv(out_dir / "torsion_paths.csv", torsion_rows)
    write_csv(out_dir / "generated_structures.csv", structure_rows)
    write_csv(out_dir / "geometry_validation.csv", validation_rows)
    write_csv(out_dir / "ensemble_diversity.csv", diversity_rows)

    figure_count = 0
    for index, ((chunk_id, state_pair), group) in enumerate(sorted(grouped.items())):
        if index >= max_plot_groups:
            break
        group = sorted(group, key=lambda row: row_int(row.get("ensemble_rank"), default=999))
        group_diversity = [row for row in diversity_rows if row["chunk_id"] == chunk_id and row["state_pair"] == state_pair]
        stem = safe_id(f"{chunk_id}__{state_pair}")
        plot_backbone_overlay(group, coords_by_ensemble, out_dir / "figures" / f"{stem}_backbone_overlay.png")
        plot_ramapath_overlay(group, torsions_by_ensemble, out_dir / "figures" / f"{stem}_ramapath_overlay.png")
        plot_diversity(group, group_diversity, out_dir / "figures" / f"{stem}_diversity.png")
        figure_count += 3

    metadata = {
        "ensemble_candidate_count": len(candidates),
        "generated_structure_count": len(structure_rows),
        "torsion_path_row_count": len(torsion_rows),
        "validation_row_count": len(validation_rows),
        "diversity_row_count": len(diversity_rows),
        "figure_count": figure_count,
        "ensemble_candidates": str(ensemble_candidates_path),
        "context_manifest": str(context_manifest_path),
        "note": "Idealized torsion-path backbone sampler; no MD, OpenMM, MSA, AlphaFold, ESMFold, or sidechain reconstruction.",
    }
    (out_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")
    return metadata


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Reconstruct coordinate-bearing backbones from Psibelius ensemble torsion-basin candidates.")
    parser.add_argument("--ensemble-candidates", type=Path, default=Path("data/psibelius_ensemble_demo/ensemble_candidates.csv"))
    parser.add_argument("--context-manifest", type=Path, default=Path("data/human_candidate_context_experimental_expanded/candidate_context_manifest.csv"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/psibelius_torsion_sampler"))
    parser.add_argument("--max-ensembles", type=int, default=None)
    parser.add_argument("--max-plot-groups", type=int, default=24)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    metadata = build_torsion_path_samples(
        ensemble_candidates_path=args.ensemble_candidates,
        context_manifest_path=args.context_manifest,
        out_dir=args.out_dir,
        max_ensembles=args.max_ensembles,
        max_plot_groups=args.max_plot_groups,
    )
    print(
        f"Done: {metadata['generated_structure_count']} structures, "
        f"{metadata['diversity_row_count']} diversity rows. Output: {args.out_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
