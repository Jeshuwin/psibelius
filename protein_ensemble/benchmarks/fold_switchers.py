from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import tarfile
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from protein_ensemble.preprocessing.download import download_mmcif, mmcif_path
from protein_ensemble.preprocessing.geometry import (
    ATOM_NAMES,
    CA_IDX,
    TORSION_NAMES,
    build_backbone_graph,
    compute_backbone_torsions,
    compute_residue_frames,
)
from protein_ensemble.preprocessing.structure import BackboneChain, extract_backbone_chain


EXTANT_SOURCE_URL = "https://github.com/porterll/extant_fold_switchers"
RFAH_SOURCE_URL = (
    "https://github.com/ncbi/CF-random_software/tree/main/"
    "examples/1_FS_mode-RfaH/input_files"
)


@dataclass(frozen=True)
class StateSpec:
    state_id: str
    pdb_chain: str
    pdb_id: str
    chain_id: str
    residue_range: tuple[int, int] | None = None
    source_file: str | None = None


@dataclass(frozen=True)
class ProteinSpec:
    sequence_id: str
    fasta_filename: str | None
    reference_sequence: str | None
    label: str
    source_reference: str
    states: tuple[StateSpec, ...]
    is_known_fold_switcher: bool


@dataclass(frozen=True)
class PreparedState:
    spec: StateSpec
    sequence: str
    coords: np.ndarray
    residue_names: list[str]
    residue_numbers: list[int | None]
    insertion_codes: list[str]
    warnings: list[str]


def clean_sequence(sequence: str | None) -> str | None:
    if sequence is None:
        return None
    cleaned = "".join(ch for ch in sequence.upper() if ch.isalpha())
    return cleaned or None


def parse_pdb_chain_token(token: str) -> tuple[str, str, str]:
    clean = token.strip().replace(".fasta", "")
    if "_" in clean:
        pdb_id, chain_id = clean.split("_", 1)
    else:
        pdb_id, chain_id = clean[:4], clean[4:]
    if len(pdb_id) != 4 or not chain_id:
        raise ValueError(f"Cannot parse PDB chain token {token!r}")
    pdb_id = pdb_id.upper()
    return f"{pdb_id}{chain_id}", pdb_id, chain_id


def read_fasta_text(text: str) -> tuple[str | None, str]:
    header: str | None = None
    seq_lines: list[str] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith(">"):
            header = line[1:].split()[0]
        else:
            seq_lines.append(line)
    return header, clean_sequence("".join(seq_lines)) or ""


def load_fastas_from_tgz(path: Path) -> dict[str, tuple[str, str]]:
    fastas: dict[str, tuple[str, str]] = {}
    if not path.exists():
        return fastas
    with tarfile.open(path, "r:gz") as tar:
        for member in tar.getmembers():
            if not member.isfile() or not member.name.endswith(".fasta"):
                continue
            extracted = tar.extractfile(member)
            if extracted is None:
                continue
            text = extracted.read().decode("utf-8", errors="replace")
            header, sequence = read_fasta_text(text)
            seq_id = header or Path(member.name).stem
            fastas[seq_id.lower()] = (member.name, sequence)
    return fastas


def load_extant_fold_switchers(extant_dir: Path) -> list[ProteinSpec]:
    fastas: dict[str, tuple[str, str]] = {}
    for archive_name in ("new_seqs.tgz", "seqs_together.tgz"):
        fastas.update(load_fastas_from_tgz(extant_dir / archive_name))

    table_path = extant_dir / "TableS1.csv"
    specs: list[ProteinSpec] = []
    with table_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for raw_row in reader:
            row = {key.strip(): value.strip() for key, value in raw_row.items() if key}
            p1 = row["PDB1"]
            p2 = row["PDB2"]
            if not p1 or not p2:
                continue
            fragment = clean_sequence(row.get("Frag_seq"))
            fasta_filename, fasta_sequence = fastas.get(
                p1.lower(),
                (f"{p1}.fasta", fragment or ""),
            )
            ref_sequence = fragment or fasta_sequence or None
            states = []
            for index, token in enumerate((p1, p2), start=1):
                try:
                    pdb_chain, pdb_id, chain_id = parse_pdb_chain_token(token)
                except ValueError:
                    states = []
                    break
                states.append(
                    StateSpec(
                        state_id=f"state_{index}_{token}",
                        pdb_chain=pdb_chain,
                        pdb_id=pdb_id,
                        chain_id=chain_id,
                        source_file="TableS1.csv",
                    )
                )
            if len(states) < 2:
                continue
            specs.append(
                ProteinSpec(
                    sequence_id=p1,
                    fasta_filename=fasta_filename,
                    reference_sequence=ref_sequence,
                    label="known_fold_switcher",
                    source_reference=f"{EXTANT_SOURCE_URL}/blob/main/TableS1.csv",
                    states=tuple(states),
                    is_known_fold_switcher=True,
                )
            )
    return specs


def load_contrast_non_switchers(extant_dir: Path, limit: int | None = None) -> list[ProteinSpec]:
    fastas = load_fastas_from_tgz(extant_dir / "JPRED_Random_frag_final.tgz")
    specs: list[ProteinSpec] = []
    for seq_id, (fasta_filename, sequence) in sorted(fastas.items()):
        token = Path(fasta_filename).stem
        try:
            pdb_chain, pdb_id, chain_id = parse_pdb_chain_token(token)
        except ValueError:
            continue
        specs.append(
            ProteinSpec(
                sequence_id=token,
                fasta_filename=fasta_filename,
                reference_sequence=sequence,
                label="contrast_non_switcher",
                source_reference=f"{EXTANT_SOURCE_URL}/blob/main/JPRED_Random_frag_final.tgz",
                states=(
                    StateSpec(
                        state_id=f"state_1_{token}",
                        pdb_chain=pdb_chain,
                        pdb_id=pdb_id,
                        chain_id=chain_id,
                        source_file="JPRED_Random_frag_final.tgz",
                    ),
                ),
                is_known_fold_switcher=False,
            )
        )
        if limit is not None and len(specs) >= limit:
            break
    return specs


def load_rfah_example() -> ProteinSpec:
    states = []
    for token, residue_range in (("6c6s_D", (112, 162)), ("2oug_C", (115, 162))):
        pdb_chain, pdb_id, chain_id = parse_pdb_chain_token(token)
        states.append(
            StateSpec(
                state_id=f"state_{len(states) + 1}_{token}",
                pdb_chain=pdb_chain,
                pdb_id=pdb_id,
                chain_id=chain_id,
                residue_range=residue_range,
                source_file="range_fs_pairs_all.txt",
            )
        )
    return ProteinSpec(
        sequence_id="RfaH_6c6s_D_2oug_C",
        fasta_filename=None,
        reference_sequence=None,
        label="known_fold_switcher_rfah",
        source_reference=RFAH_SOURCE_URL,
        states=tuple(states),
        is_known_fold_switcher=True,
    )


def find_subsequence_with_wildcards(sequence: str, query: str) -> tuple[int, int] | None:
    if len(query) > len(sequence):
        return None
    for start in range(len(sequence) - len(query) + 1):
        window = sequence[start : start + len(query)]
        if all(q == "X" or q == aa for q, aa in zip(query, window)):
            return start, start + len(query)
    return None


def longest_common_substring(sequences: list[str], min_length: int = 20) -> tuple[str, list[tuple[int, int]]] | None:
    if not sequences:
        return None
    shortest = min(sequences, key=len)
    for length in range(len(shortest), min_length - 1, -1):
        seen: set[str] = set()
        for start in range(0, len(shortest) - length + 1):
            candidate = shortest[start : start + length]
            if candidate in seen:
                continue
            seen.add(candidate)
            positions: list[tuple[int, int]] = []
            for sequence in sequences:
                found = sequence.find(candidate)
                if found < 0:
                    break
                positions.append((found, found + length))
            else:
                return candidate, positions
    return None


def crop_prepared_state(state: PreparedState, start: int, end: int, warning: str | None = None) -> PreparedState:
    warnings = list(state.warnings)
    if warning:
        warnings.append(warning)
    return PreparedState(
        spec=state.spec,
        sequence=state.sequence[start:end],
        coords=state.coords[start:end],
        residue_names=state.residue_names[start:end],
        residue_numbers=state.residue_numbers[start:end],
        insertion_codes=state.insertion_codes[start:end],
        warnings=warnings,
    )


def crop_backbone_by_range(backbone: BackboneChain, residue_range: tuple[int, int]) -> tuple[int, int]:
    low, high = residue_range
    indices = [
        index
        for index, residue_number in enumerate(backbone.residue_numbers)
        if residue_number is not None and low <= residue_number <= high
    ]
    if not indices:
        raise ValueError(f"No residues found in requested range {low}-{high}")
    return indices[0], indices[-1] + 1


def prepare_state(
    spec: StateSpec,
    mmcif_dir: Path,
    *,
    download: bool,
    reference_sequence: str | None,
) -> PreparedState:
    if download:
        cif_path = download_mmcif(spec.pdb_id, mmcif_dir)
    else:
        cif_path = mmcif_path(mmcif_dir, spec.pdb_id)
        if not cif_path.exists():
            raise FileNotFoundError(f"Missing {cif_path}; rerun with --download.")

    backbone = extract_backbone_chain(cif_path, spec.pdb_id, spec.chain_id)
    state = PreparedState(
        spec=spec,
        sequence=backbone.sequence,
        coords=backbone.coords,
        residue_names=backbone.residue_names,
        residue_numbers=backbone.residue_numbers,
        insertion_codes=backbone.insertion_codes,
        warnings=list(backbone.warnings),
    )

    if spec.residue_range is not None:
        start, end = crop_backbone_by_range(backbone, spec.residue_range)
        state = crop_prepared_state(
            state,
            start,
            end,
            f"Cropped to residue range {spec.residue_range[0]}-{spec.residue_range[1]}",
        )

    if reference_sequence:
        found = find_subsequence_with_wildcards(state.sequence, reference_sequence)
        if found is not None:
            start, end = found
            state = crop_prepared_state(
                state,
                start,
                end,
                "Cropped to source fragment sequence",
            )
        else:
            state.warnings.append(
                "Source fragment was not fully present in this state; "
                "will crop later to the exact common segment shared by all states."
            )

    return state


def enforce_same_sequence(
    states: list[PreparedState],
    *,
    min_common_length: int,
    reference_sequence: str | None = None,
) -> tuple[list[PreparedState], bool, list[str]]:
    sequences = [state.sequence for state in states]
    if len(set(sequences)) == 1:
        return states, True, []

    search_sequences = list(sequences)
    if reference_sequence and "X" not in reference_sequence:
        search_sequences.append(reference_sequence)

    common = longest_common_substring(search_sequences, min_length=min_common_length)
    if common is None:
        return states, False, ["States do not share a sufficiently long exact sequence segment."]

    common_sequence, positions = common
    cropped: list[PreparedState] = []
    warnings = [
        "States differed after initial extraction; cropped every state to "
        f"their longest exact common segment of length {len(common_sequence)}."
    ]
    for state, (start, end) in zip(states, positions[: len(states)]):
        cropped.append(crop_prepared_state(state, start, end, warnings[0]))
    return cropped, True, warnings


def rama_region(phi_deg: float, psi_deg: float) -> str:
    if -100 <= phi_deg <= -30 and -80 <= psi_deg <= 0:
        return "alpha"
    if -180 <= phi_deg <= -45 and 45 <= psi_deg <= 180:
        return "beta"
    if 30 <= phi_deg <= 100 and -20 <= psi_deg <= 80:
        return "left_alpha"
    return "other"


def circular_delta(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.arctan2(np.sin(b - a), np.cos(b - a))


def kabsch_ca_metrics(coords_a: np.ndarray, coords_b: np.ndarray) -> tuple[float, float]:
    ca_a = coords_a[:, CA_IDX].astype(np.float64)
    ca_b = coords_b[:, CA_IDX].astype(np.float64)
    mask = np.isfinite(ca_a).all(axis=1) & np.isfinite(ca_b).all(axis=1)
    ca_a = ca_a[mask]
    ca_b = ca_b[mask]
    length = len(ca_a)
    if length == 0:
        return math.nan, math.nan

    pa = ca_a - ca_a.mean(axis=0, keepdims=True)
    pb = ca_b - ca_b.mean(axis=0, keepdims=True)
    cov = pa.T @ pb
    u, _, vt = np.linalg.svd(cov)
    sign = np.sign(np.linalg.det(vt.T @ u.T))
    rotation = vt.T @ np.diag([1.0, 1.0, sign]) @ u.T
    aligned = pa @ rotation
    distances = np.linalg.norm(aligned - pb, axis=1)
    rmsd = float(np.sqrt(np.mean(distances**2)))

    d0 = 0.5
    if length > 15:
        d0 = max(0.5, 1.24 * ((length - 15) ** (1.0 / 3.0)) - 1.8)
    tm_approx = float(np.mean(1.0 / (1.0 + (distances / d0) ** 2)))
    return rmsd, tm_approx


def build_state_arrays(state: PreparedState, k_neighbors: int) -> dict[str, np.ndarray]:
    angles, torsion_sincos, torsion_mask = compute_backbone_torsions(state.coords)
    frames, frame_origins = compute_residue_frames(state.coords)
    graph = build_backbone_graph(state.coords, k_neighbors=k_neighbors)
    return {
        "torsion_angles": angles,
        "torsion_sincos": torsion_sincos,
        "torsion_mask": torsion_mask,
        "frames": frames,
        "frame_origins": frame_origins,
        "edge_index": graph.edge_index,
        "edge_kind": graph.edge_kind,
        "edge_distance": graph.edge_distance,
    }


def write_state_record(
    protein: ProteinSpec,
    state: PreparedState,
    arrays: dict[str, np.ndarray],
    out_path: Path,
    *,
    same_exact_sequence: bool,
    k_neighbors: int,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        "sequence_id": protein.sequence_id,
        "label": protein.label,
        "is_known_fold_switcher": protein.is_known_fold_switcher,
        "source_reference": protein.source_reference,
        "fasta_filename": protein.fasta_filename,
        "reference_sequence": protein.reference_sequence,
        "state_id": state.spec.state_id,
        "pdb_chain": state.spec.pdb_chain,
        "pdb_id": state.spec.pdb_id,
        "chain_id": state.spec.chain_id,
        "residue_range": state.spec.residue_range,
        "same_exact_sequence_across_states": same_exact_sequence,
        "atom_names": ATOM_NAMES,
        "torsion_names": TORSION_NAMES,
        "k_neighbors": k_neighbors,
        "warnings": state.warnings,
    }
    np.savez_compressed(
        out_path,
        sequence=np.asarray(state.sequence),
        residue_names=np.asarray(state.residue_names),
        residue_numbers=np.asarray(
            [-1 if value is None else value for value in state.residue_numbers],
            dtype=np.int32,
        ),
        insertion_codes=np.asarray(state.insertion_codes),
        coords=state.coords.astype(np.float32),
        mask=np.ones((len(state.sequence),), dtype=bool),
        secondary_structure=np.full((len(state.sequence),), "X"),
        metadata_json=np.asarray(json.dumps(metadata, sort_keys=True)),
        **arrays,
    )


def write_torsion_table(
    protein: ProteinSpec,
    state: PreparedState,
    arrays: dict[str, np.ndarray],
    out_path: Path,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    angles = arrays["torsion_angles"]
    sincos = arrays["torsion_sincos"]
    mask = arrays["torsion_mask"]
    with out_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "sequence_id",
                "state_id",
                "pdb_chain",
                "residue_index",
                "residue_number",
                "insertion_code",
                "residue_name",
                "aa",
                "phi_deg",
                "psi_deg",
                "omega_deg",
                "phi_sin",
                "phi_cos",
                "psi_sin",
                "psi_cos",
                "omega_sin",
                "omega_cos",
                "phi_valid",
                "psi_valid",
                "omega_valid",
            ]
        )
        for index, aa in enumerate(state.sequence):
            deg = np.degrees(angles[index])
            row = [
                protein.sequence_id,
                state.spec.state_id,
                state.spec.pdb_chain,
                index + 1,
                state.residue_numbers[index],
                state.insertion_codes[index],
                state.residue_names[index],
                aa,
            ]
            for torsion_index in range(3):
                row.append("" if not mask[index, torsion_index] else f"{deg[torsion_index]:.3f}")
            for torsion_index in range(3):
                row.extend(
                    [
                        f"{sincos[index, torsion_index, 0]:.6f}",
                        f"{sincos[index, torsion_index, 1]:.6f}",
                    ]
                )
            row.extend([bool(mask[index, torsion_index]) for torsion_index in range(3)])
            writer.writerow(row)


def _plot_rama_regions(ax) -> None:
    ax.axvspan(-100, -30, ymin=(100 / 360), ymax=(180 / 360), color="#d7efe4", alpha=0.35, lw=0)
    ax.axvspan(-180, -45, ymin=(225 / 360), ymax=1.0, color="#dbe7ff", alpha=0.28, lw=0)
    ax.axvline(0, color="#cccccc", lw=0.8)
    ax.axhline(0, color="#cccccc", lw=0.8)
    ax.set_xlim(-180, 180)
    ax.set_ylim(-180, 180)
    ax.set_xlabel("phi (deg)")
    ax.set_ylabel("psi (deg)")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(color="#eeeeee", linewidth=0.6)


def plot_state_ramachandran(
    protein: ProteinSpec,
    state: PreparedState,
    arrays: dict[str, np.ndarray],
    out_path: Path,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    angles = arrays["torsion_angles"]
    mask = arrays["torsion_mask"][:, 0] & arrays["torsion_mask"][:, 1]
    phi = np.degrees(angles[:, 0])
    psi = np.degrees(angles[:, 1])
    aas = np.asarray(list(state.sequence))

    fig, ax = plt.subplots(figsize=(6.5, 6.2), dpi=160)
    _plot_rama_regions(ax)
    for aa, color, label, size in (
        ("other", "#4269a8", "other", 18),
        ("G", "#df8f2d", "glycine", 26),
        ("P", "#7b4ba0", "proline", 26),
    ):
        if aa == "other":
            sel = mask & (aas != "G") & (aas != "P")
        else:
            sel = mask & (aas == aa)
        ax.scatter(phi[sel], psi[sel], s=size, c=color, alpha=0.82, label=label, edgecolors="none")
    ax.set_title(f"{protein.sequence_id} | {state.spec.pdb_chain}")
    ax.legend(frameon=False, loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_pair_ramapath(
    protein: ProteinSpec,
    state_a: PreparedState,
    arrays_a: dict[str, np.ndarray],
    state_b: PreparedState,
    arrays_b: dict[str, np.ndarray],
    out_path: Path,
    *,
    annotate_top: int = 8,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    angles_a = arrays_a["torsion_angles"]
    angles_b = arrays_b["torsion_angles"]
    mask = (
        arrays_a["torsion_mask"][:, 0]
        & arrays_a["torsion_mask"][:, 1]
        & arrays_b["torsion_mask"][:, 0]
        & arrays_b["torsion_mask"][:, 1]
    )
    phi_a = np.degrees(angles_a[:, 0])
    psi_a = np.degrees(angles_a[:, 1])
    phi_b = np.degrees(angles_b[:, 0])
    psi_b = np.degrees(angles_b[:, 1])
    dphi = np.degrees(circular_delta(angles_a[:, 0], angles_b[:, 0]))
    dpsi = np.degrees(circular_delta(angles_a[:, 1], angles_b[:, 1]))
    displacement = np.sqrt(dphi**2 + dpsi**2)

    fig, ax = plt.subplots(figsize=(7.2, 6.5), dpi=160)
    _plot_rama_regions(ax)
    ax.scatter(phi_a[mask], psi_a[mask], s=18, c="#4269a8", alpha=0.68, label=state_a.spec.pdb_chain)
    ax.scatter(phi_b[mask], psi_b[mask], s=18, c="#c84b3a", alpha=0.68, label=state_b.spec.pdb_chain)

    valid_indices = np.where(mask)[0]
    for index in valid_indices:
        color = "#c84b3a" if displacement[index] >= 60 else "#777777"
        alpha = 0.55 if displacement[index] >= 60 else 0.22
        ax.arrow(
            phi_a[index],
            psi_a[index],
            dphi[index],
            dpsi[index],
            length_includes_head=True,
            head_width=3.6,
            head_length=5.2,
            linewidth=0.5,
            color=color,
            alpha=alpha,
        )

    top_indices = valid_indices[np.argsort(displacement[valid_indices])[-annotate_top:]]
    for index in top_indices:
        ax.text(
            phi_a[index] + dphi[index],
            psi_a[index] + dpsi[index],
            f"{state_a.sequence[index]}{index + 1}",
            fontsize=7,
            color="#7a1f19",
        )

    ax.set_title(f"{protein.sequence_id} ramapath: {state_a.spec.pdb_chain} -> {state_b.spec.pdb_chain}")
    ax.legend(frameon=False, loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def compare_state_pair(
    protein: ProteinSpec,
    state_a: PreparedState,
    arrays_a: dict[str, np.ndarray],
    state_b: PreparedState,
    arrays_b: dict[str, np.ndarray],
    residue_out_path: Path,
) -> dict[str, object]:
    angles_a = arrays_a["torsion_angles"]
    angles_b = arrays_b["torsion_angles"]
    mask = (
        arrays_a["torsion_mask"][:, 0]
        & arrays_a["torsion_mask"][:, 1]
        & arrays_b["torsion_mask"][:, 0]
        & arrays_b["torsion_mask"][:, 1]
    )
    dphi = np.degrees(circular_delta(angles_a[:, 0], angles_b[:, 0]))
    dpsi = np.degrees(circular_delta(angles_a[:, 1], angles_b[:, 1]))
    displacement = np.sqrt(dphi**2 + dpsi**2)
    rmsd, tm_approx = kabsch_ca_metrics(state_a.coords, state_b.coords)

    residue_out_path.parent.mkdir(parents=True, exist_ok=True)
    region_shift_count = 0
    top_residues: list[tuple[int, str, float]] = []
    with residue_out_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "sequence_id",
                "state_a",
                "state_b",
                "residue_index",
                "aa",
                "phi_a_deg",
                "psi_a_deg",
                "phi_b_deg",
                "psi_b_deg",
                "delta_phi_deg",
                "delta_psi_deg",
                "torsion_displacement_deg",
                "rama_region_a",
                "rama_region_b",
                "region_changed",
                "switching_signature",
            ]
        )
        for index, aa in enumerate(state_a.sequence):
            if not mask[index]:
                continue
            phi_a = float(np.degrees(angles_a[index, 0]))
            psi_a = float(np.degrees(angles_a[index, 1]))
            phi_b = float(np.degrees(angles_b[index, 0]))
            psi_b = float(np.degrees(angles_b[index, 1]))
            region_a = rama_region(phi_a, psi_a)
            region_b = rama_region(phi_b, psi_b)
            region_changed = region_a != region_b
            if region_changed:
                region_shift_count += 1
            signature = bool(displacement[index] >= 60 or region_changed)
            top_residues.append((index + 1, aa, float(displacement[index])))
            writer.writerow(
                [
                    protein.sequence_id,
                    state_a.spec.pdb_chain,
                    state_b.spec.pdb_chain,
                    index + 1,
                    aa,
                    f"{phi_a:.3f}",
                    f"{psi_a:.3f}",
                    f"{phi_b:.3f}",
                    f"{psi_b:.3f}",
                    f"{dphi[index]:.3f}",
                    f"{dpsi[index]:.3f}",
                    f"{displacement[index]:.3f}",
                    region_a,
                    region_b,
                    region_changed,
                    signature,
                ]
            )

    valid_displacement = displacement[mask]
    if len(valid_displacement) == 0:
        mean_disp = median_disp = max_disp = math.nan
        fraction_gt_30 = fraction_gt_60 = math.nan
    else:
        mean_disp = float(np.mean(valid_displacement))
        median_disp = float(np.median(valid_displacement))
        max_disp = float(np.max(valid_displacement))
        fraction_gt_30 = float(np.mean(valid_displacement >= 30.0))
        fraction_gt_60 = float(np.mean(valid_displacement >= 60.0))

    top_residues = sorted(top_residues, key=lambda item: item[2], reverse=True)[:10]
    top_label = ";".join(f"{aa}{index}:{disp:.1f}" for index, aa, disp in top_residues)
    valid_count = int(np.sum(mask))
    region_shift_fraction = float(region_shift_count / valid_count) if valid_count else math.nan
    switch_strength = "weak"
    if (not math.isnan(tm_approx) and tm_approx < 0.55) or mean_disp >= 55 or region_shift_fraction >= 0.25:
        switch_strength = "strong"
    elif mean_disp >= 25 or region_shift_fraction >= 0.10:
        switch_strength = "moderate"

    return {
        "sequence_id": protein.sequence_id,
        "label": protein.label,
        "state_a": state_a.spec.pdb_chain,
        "state_b": state_b.spec.pdb_chain,
        "same_exact_sequence": state_a.sequence == state_b.sequence,
        "length": len(state_a.sequence),
        "valid_phi_psi_residues": valid_count,
        "mean_torsion_displacement_deg": mean_disp,
        "median_torsion_displacement_deg": median_disp,
        "max_torsion_displacement_deg": max_disp,
        "fraction_displacement_gt_30deg": fraction_gt_30,
        "fraction_displacement_gt_60deg": fraction_gt_60,
        "rama_region_shift_count": region_shift_count,
        "rama_region_shift_fraction": region_shift_fraction,
        "ca_rmsd_aligned": rmsd,
        "aligned_tm_score_approx": tm_approx,
        "switch_strength": switch_strength,
        "top_switching_residues": top_label,
    }


def write_csv_rows(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    keys = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def unique_warnings(warnings: list[str]) -> list[str]:
    return list(dict.fromkeys(warnings))


def write_manifest_rows(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")


def process_protein(
    protein: ProteinSpec,
    out_dir: Path,
    mmcif_dir: Path,
    *,
    download: bool,
    k_neighbors: int,
    min_common_length: int,
    make_plots: bool,
) -> tuple[list[dict[str, object]], list[dict[str, object]], list[dict[str, object]]]:
    protein_dir = out_dir / "geometry" / protein.sequence_id
    prepared = [
        prepare_state(
            state,
            mmcif_dir,
            download=download,
            reference_sequence=protein.reference_sequence,
        )
        for state in protein.states
    ]
    prepared, same_exact_sequence, sequence_warnings = enforce_same_sequence(
        prepared,
        min_common_length=min_common_length,
        reference_sequence=protein.reference_sequence,
    )
    if not same_exact_sequence:
        raise ValueError("; ".join(sequence_warnings))

    arrays_by_state: dict[str, dict[str, np.ndarray]] = {}
    state_manifest_rows: list[dict[str, object]] = []
    for state in prepared:
        arrays = build_state_arrays(state, k_neighbors)
        arrays_by_state[state.spec.state_id] = arrays
        write_state_record(
            protein,
            state,
            arrays,
            protein_dir / f"{state.spec.pdb_chain}.npz",
            same_exact_sequence=same_exact_sequence,
            k_neighbors=k_neighbors,
        )
        write_torsion_table(
            protein,
            state,
            arrays,
            out_dir / "tables" / "torsions" / f"{protein.sequence_id}_{state.spec.pdb_chain}.csv",
        )
        if make_plots:
            plot_state_ramachandran(
                protein,
                state,
                arrays,
                out_dir / "figures" / "ramachandran" / f"{protein.sequence_id}_{state.spec.pdb_chain}.png",
            )

        warnings = unique_warnings(list(state.warnings) + sequence_warnings)
        state_manifest_rows.append(
            {
                "sequence_id": protein.sequence_id,
                "fasta_filename": protein.fasta_filename,
                "label": protein.label,
                "is_known_fold_switcher": protein.is_known_fold_switcher,
                "source_reference": protein.source_reference,
                "num_states_available": len(protein.states),
                "state_id": state.spec.state_id,
                "pdb_chain": state.spec.pdb_chain,
                "pdb_id": state.spec.pdb_id,
                "chain_id": state.spec.chain_id,
                "length": len(state.sequence),
                "processed_sequence": state.sequence,
                "same_exact_sequence_across_states": same_exact_sequence,
                "geometry_path": str(protein_dir / f"{state.spec.pdb_chain}.npz"),
                "warnings": warnings,
            }
        )

    comparison_rows: list[dict[str, object]] = []
    for state_a, state_b in itertools.combinations(prepared, 2):
        arrays_a = arrays_by_state[state_a.spec.state_id]
        arrays_b = arrays_by_state[state_b.spec.state_id]
        comparison = compare_state_pair(
            protein,
            state_a,
            arrays_a,
            state_b,
            arrays_b,
            out_dir
            / "tables"
            / "transitions"
            / f"{protein.sequence_id}_{state_a.spec.pdb_chain}_vs_{state_b.spec.pdb_chain}.csv",
        )
        comparison_rows.append(comparison)
        if make_plots:
            plot_pair_ramapath(
                protein,
                state_a,
                arrays_a,
                state_b,
                arrays_b,
                out_dir
                / "figures"
                / "overlays"
                / f"{protein.sequence_id}_{state_a.spec.pdb_chain}_vs_{state_b.spec.pdb_chain}.png",
            )
            plot_pair_ramapath(
                protein,
                state_a,
                arrays_a,
                state_b,
                arrays_b,
                out_dir / "figures" / "ramapaths" / f"{protein.sequence_id}.png",
            )

    protein_rows = [
        {
            "sequence_id": protein.sequence_id,
            "fasta_filename": protein.fasta_filename,
            "label": protein.label,
            "is_known_fold_switcher": protein.is_known_fold_switcher,
            "source_reference": protein.source_reference,
            "num_states_available": len(protein.states),
            "state_pdb_chains": ";".join(state.pdb_chain for state in protein.states),
            "processed_length": len(prepared[0].sequence) if prepared else 0,
            "processed_sequence": prepared[0].sequence if prepared else "",
            "reference_sequence_length": len(protein.reference_sequence or ""),
            "same_exact_sequence_across_states": same_exact_sequence,
        }
    ]
    return protein_rows, state_manifest_rows, comparison_rows


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build fold-switcher geometry records and Ramachandran transition plots."
    )
    parser.add_argument(
        "--extant-dir",
        type=Path,
        default=Path("external/extant_fold_switchers"),
        help="Local clone of porterll/extant_fold_switchers.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/fold_switchers"),
        help="Output directory for benchmark artifacts.",
    )
    parser.add_argument(
        "--mmcif-dir",
        type=Path,
        default=Path("data/mmcif"),
        help="Directory containing or receiving mmCIF files.",
    )
    parser.add_argument("--download", action="store_true", help="Download missing mmCIF files.")
    parser.add_argument(
        "--source",
        action="append",
        choices=("extant", "rfah", "contrast"),
        default=None,
        help="Source subset to process. May be repeated. Defaults to extant.",
    )
    parser.add_argument("--limit", type=int, default=None, help="Process only the first N specs.")
    parser.add_argument("--protein", action="append", default=None, help="Process selected sequence ID(s).")
    parser.add_argument("--include-rfah", action="store_true", help="Include the NCBI CF-random RfaH example.")
    parser.add_argument(
        "--include-contrast",
        action="store_true",
        help="Include single-state non-switcher contrast fragments from JPRED_Random_frag_final.tgz.",
    )
    parser.add_argument("--contrast-limit", type=int, default=25, help="Maximum contrast records.")
    parser.add_argument("--k-neighbors", type=int, default=16, help="CA nearest neighbors per residue.")
    parser.add_argument(
        "--min-common-length",
        type=int,
        default=20,
        help="Minimum exact common segment length when unresolved residues require recropping.",
    )
    parser.add_argument("--no-plots", action="store_true", help="Skip PNG plot generation.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    sources = set(args.source or ["extant"])
    if args.include_rfah:
        sources.add("rfah")
    if args.include_contrast:
        sources.add("contrast")

    specs: list[ProteinSpec] = []
    if "extant" in sources:
        specs.extend(load_extant_fold_switchers(args.extant_dir))
    if "rfah" in sources:
        specs.append(load_rfah_example())
    if "contrast" in sources:
        specs.extend(load_contrast_non_switchers(args.extant_dir, limit=args.contrast_limit))

    if args.protein:
        wanted = {value.lower() for value in args.protein}
        specs = [spec for spec in specs if spec.sequence_id.lower() in wanted]
    if args.limit is not None:
        specs = specs[: args.limit]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.mmcif_dir.mkdir(parents=True, exist_ok=True)

    protein_manifest_rows: list[dict[str, object]] = []
    state_manifest_rows: list[dict[str, object]] = []
    comparison_rows: list[dict[str, object]] = []
    run_rows: list[dict[str, object]] = []
    counts = {"success": 0, "failed": 0}

    for index, protein in enumerate(specs, start=1):
        try:
            protein_rows, state_rows, pair_rows = process_protein(
                protein,
                args.out_dir,
                args.mmcif_dir,
                download=args.download,
                k_neighbors=args.k_neighbors,
                min_common_length=args.min_common_length,
                make_plots=not args.no_plots,
            )
            protein_manifest_rows.extend(protein_rows)
            state_manifest_rows.extend(state_rows)
            comparison_rows.extend(pair_rows)
            run_rows.append(
                {
                    "sequence_id": protein.sequence_id,
                    "label": protein.label,
                    "status": "success",
                    "num_states_available": len(protein.states),
                }
            )
            counts["success"] += 1
            print(f"[{index}/{len(specs)}] {protein.sequence_id} success")
        except Exception as exc:  # noqa: BLE001 - benchmark batches should keep going.
            run_rows.append(
                {
                    "sequence_id": protein.sequence_id,
                    "label": protein.label,
                    "status": "failed",
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                    "num_states_available": len(protein.states),
                }
            )
            counts["failed"] += 1
            print(f"[{index}/{len(specs)}] {protein.sequence_id} failed: {exc}")

    write_csv_rows(args.out_dir / "manifest" / "fold_switcher_manifest.csv", protein_manifest_rows)
    write_manifest_rows(args.out_dir / "manifest" / "state_manifest.jsonl", state_manifest_rows)
    write_csv_rows(args.out_dir / "tables" / "state_pair_comparisons.csv", comparison_rows)
    write_csv_rows(args.out_dir / "summary" / "fold_switcher_summary.csv", comparison_rows)
    write_manifest_rows(args.out_dir / "manifest" / "run_manifest.jsonl", run_rows)

    print(
        "Done: "
        f"{counts['success']} success, {counts['failed']} failed. "
        f"Output: {args.out_dir}"
    )
    return 0 if counts["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
