from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from protein_ensemble.ensemble.torsion_path_sampler import (
    angle_delta,
    ca_rmsd,
    contact_similarity,
    read_csv,
    reconstruct_backbone_from_torsions,
    row_float,
    row_int,
    safe_id,
    validate_geometry,
    write_csv,
    write_npz_record,
    write_pdb,
)
from protein_ensemble.preprocessing.geometry import CA_IDX, compute_backbone_torsions


ACCEPTED_STATUSES = {"accepted_clean", "accepted_but_needs_refinement"}


@dataclass
class ClashReport:
    ca_clash_count: int
    backbone_atom_clash_count: int
    severe_clash_count: int
    clash_severity: float
    clean_fraction: float
    max_local_clash_count: int
    residue_clash_counts: np.ndarray
    ca_clash_pairs: list[tuple[int, int, float]]
    atom_clash_pairs: list[tuple[int, int, float]]


@dataclass
class RefinementResult:
    coords: np.ndarray
    torsions: np.ndarray
    torsion_mask: np.ndarray
    attempted: bool
    accepted_moves: int
    objective_before: float
    objective_after: float


def load_npz_structure(path: str | Path) -> tuple[str, np.ndarray, np.ndarray, np.ndarray]:
    data = np.load(path, allow_pickle=True)
    sequence = str(np.asarray(data["sequence"]).item())
    coords = np.asarray(data["coords"], dtype=np.float32)
    torsions = np.asarray(data["torsion_angles"], dtype=np.float32)
    torsion_mask = np.asarray(data["torsion_mask"], dtype=bool)
    return sequence, coords, torsions, torsion_mask


def torsion_displacement_deg(reference: np.ndarray, moved: np.ndarray, mask: np.ndarray | None = None) -> float:
    valid = ~np.isnan(reference) & ~np.isnan(moved)
    if mask is not None:
        valid &= mask
    if not np.any(valid):
        return 0.0
    deltas = np.vectorize(angle_delta)(reference[valid], moved[valid])
    return float(np.mean(np.abs(np.degrees(deltas))))


def broad_rama_region(label: str) -> str:
    if label.startswith("allowed_alpha"):
        return "alpha"
    if label.startswith("allowed_beta"):
        return "beta"
    if label == "glycine_allowed":
        return "glycine"
    if label == "boundary_turn" or label == "terminal":
        return "boundary"
    return "rare"


def rama_stability_fraction(sequence: str, before: np.ndarray, after: np.ndarray) -> float:
    from protein_ensemble.ensemble.torsion_path_sampler import ramachandran_class

    comparable = 0
    stable = 0
    for index, aa in enumerate(sequence):
        if np.isnan(before[index, 0]) or np.isnan(before[index, 1]):
            continue
        if np.isnan(after[index, 0]) or np.isnan(after[index, 1]):
            continue
        comparable += 1
        before_region = broad_rama_region(ramachandran_class(before[index, 0], before[index, 1], aa))
        after_region = broad_rama_region(ramachandran_class(after[index, 0], after[index, 1], aa))
        stable += int(before_region == after_region)
    if comparable == 0:
        return 1.0
    return stable / comparable


def find_backbone_clashes(
    coords: np.ndarray,
    *,
    ca_threshold: float = 3.0,
    atom_threshold: float = 2.0,
) -> ClashReport:
    length = coords.shape[0]
    residue_counts = np.zeros((length,), dtype=np.int32)

    ca_pairs: list[tuple[int, int, float]] = []
    ca = coords[:, CA_IDX]
    if length >= 3:
        ca_distances = np.linalg.norm(ca[:, None, :] - ca[None, :, :], axis=-1)
        ca_mask = np.triu(np.ones((length, length), dtype=bool), k=2) & (ca_distances < ca_threshold)
        for i, j in np.argwhere(ca_mask):
            distance = float(ca_distances[i, j])
            ca_pairs.append((int(i), int(j), distance))
            residue_counts[i] += 1
            residue_counts[j] += 1

    atom_pairs: list[tuple[int, int, float]] = []
    flat_atoms = coords.reshape((-1, 3))
    flat_residues = np.repeat(np.arange(length), coords.shape[1])
    if flat_atoms.shape[0] >= 2:
        atom_distances = np.linalg.norm(flat_atoms[:, None, :] - flat_atoms[None, :, :], axis=-1)
        residue_gap = np.abs(flat_residues[:, None] - flat_residues[None, :])
        atom_mask = (
            np.triu(np.ones_like(atom_distances, dtype=bool), k=1)
            & (residue_gap > 1)
            & (atom_distances < atom_threshold)
        )
        for atom_i, atom_j in np.argwhere(atom_mask):
            res_i = int(flat_residues[atom_i])
            res_j = int(flat_residues[atom_j])
            distance = float(atom_distances[atom_i, atom_j])
            atom_pairs.append((res_i, res_j, distance))
            residue_counts[res_i] += 1
            residue_counts[res_j] += 1

    ca_severity = sum((ca_threshold - distance) ** 2 for _, _, distance in ca_pairs)
    atom_severity = sum((atom_threshold - distance) ** 2 for _, _, distance in atom_pairs)
    severe = sum(1 for _, _, distance in ca_pairs if distance < 2.4)
    severe += sum(1 for _, _, distance in atom_pairs if distance < 1.55)
    clean_fraction = float(np.mean(residue_counts == 0)) if length else 1.0
    max_local = int(residue_counts.max()) if length else 0
    return ClashReport(
        ca_clash_count=len(ca_pairs),
        backbone_atom_clash_count=len(atom_pairs),
        severe_clash_count=severe,
        clash_severity=float(ca_severity + atom_severity),
        clean_fraction=clean_fraction,
        max_local_clash_count=max_local,
        residue_clash_counts=residue_counts,
        ca_clash_pairs=ca_pairs,
        atom_clash_pairs=atom_pairs,
    )


def clash_objective(report: ClashReport) -> float:
    return (
        5.0 * report.ca_clash_count
        + 1.5 * report.backbone_atom_clash_count
        + 10.0 * report.severe_clash_count
        + 8.0 * report.clash_severity
        + 10.0 * (1.0 - report.clean_fraction)
        + 0.5 * report.max_local_clash_count
    )


def classify_candidate(
    validation: dict[str, object],
    report: ClashReport,
    *,
    mild_ca_clashes: int = 2,
    mild_atom_clashes: int = 12,
    mild_clash_severity: float = 6.0,
    mild_clean_fraction: float = 0.86,
    mild_max_local_clashes: int = 8,
) -> tuple[str, list[str]]:
    geometry_pass = bool(validation.get("geometry_pass", False))
    if not geometry_pass:
        return "rejected_geometry_issue", ["geometry_issue"]

    reason_codes: list[str] = []
    if report.ca_clash_count:
        reason_codes.append("ca_clashes")
    if report.backbone_atom_clash_count:
        reason_codes.append("backbone_atom_clashes")
    if report.severe_clash_count:
        reason_codes.append("severe_clashes")
    if report.clean_fraction < mild_clean_fraction:
        reason_codes.append("low_clean_fraction")
    if report.max_local_clash_count > mild_max_local_clashes:
        reason_codes.append("local_clash_cluster")

    if report.ca_clash_count == 0 and report.backbone_atom_clash_count == 0:
        return "accepted_clean", ["no_clashes"]

    mild = (
        report.ca_clash_count <= mild_ca_clashes
        and report.backbone_atom_clash_count <= mild_atom_clashes
        and report.severe_clash_count == 0
        and report.clash_severity <= mild_clash_severity
        and report.clean_fraction >= mild_clean_fraction
        and report.max_local_clash_count <= mild_max_local_clashes
    )
    if mild:
        return "accepted_but_needs_refinement", reason_codes or ["mild_clashes"]
    return "rejected_clashing", reason_codes or ["clashing"]


def wrap_angle(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


def torsion_trial_indices(report: ClashReport, length: int, max_residue_trials: int) -> list[int]:
    if length <= 2:
        return []
    ranked = np.argsort(-report.residue_clash_counts)
    candidates: list[int] = []
    seen: set[int] = set()
    for residue_index in ranked:
        if report.residue_clash_counts[residue_index] == 0:
            break
        for neighbor in range(int(residue_index) - 2, int(residue_index) + 3):
            if 0 < neighbor < length - 1 and neighbor not in seen:
                seen.add(neighbor)
                candidates.append(neighbor)
                if len(candidates) >= max_residue_trials:
                    return candidates
    return candidates


def local_torsion_refine(
    sequence: str,
    coords: np.ndarray,
    torsions: np.ndarray,
    torsion_mask: np.ndarray,
    *,
    max_passes: int = 2,
    max_residue_trials: int = 18,
    max_total_shift_deg: float = 24.0,
) -> RefinementResult:
    original_torsions = np.asarray(torsions, dtype=np.float32)
    best_torsions = original_torsions.copy()
    best_coords = np.asarray(coords, dtype=np.float32)
    best_report = find_backbone_clashes(best_coords)
    best_objective = clash_objective(best_report)
    start_objective = best_objective
    accepted_moves = 0

    if best_report.ca_clash_count == 0 and best_report.backbone_atom_clash_count == 0:
        return RefinementResult(best_coords, best_torsions, torsion_mask, False, 0, start_objective, best_objective)

    deltas = [math.radians(value) for value in (-15.0, 15.0, -7.5, 7.5)]
    max_total_shift = math.radians(max_total_shift_deg)

    for _ in range(max_passes):
        improved_this_pass = False
        trial_indices = torsion_trial_indices(best_report, len(sequence), max_residue_trials)
        if not trial_indices:
            break
        for residue_index in trial_indices:
            for torsion_index in (0, 1):
                if not torsion_mask[residue_index, torsion_index] or np.isnan(best_torsions[residue_index, torsion_index]):
                    continue
                if torsion_index == 0 and residue_index == 0:
                    continue
                if torsion_index == 1 and residue_index == len(sequence) - 1:
                    continue
                for delta in deltas:
                    proposed_torsions = best_torsions.copy()
                    proposed_angle = wrap_angle(float(proposed_torsions[residue_index, torsion_index]) + delta)
                    total_shift = abs(angle_delta(float(original_torsions[residue_index, torsion_index]), proposed_angle))
                    if total_shift > max_total_shift:
                        continue
                    proposed_torsions[residue_index, torsion_index] = proposed_angle
                    proposed_coords = reconstruct_backbone_from_torsions(proposed_torsions)
                    proposed_report = find_backbone_clashes(proposed_coords)
                    torsion_penalty = 0.015 * torsion_displacement_deg(original_torsions, proposed_torsions, torsion_mask)
                    rmsd_penalty = 0.03 * ca_rmsd(coords, proposed_coords)
                    proposed_objective = clash_objective(proposed_report) + torsion_penalty + rmsd_penalty
                    if proposed_objective < best_objective - 0.10:
                        best_torsions = proposed_torsions
                        best_coords = proposed_coords
                        best_report = proposed_report
                        best_objective = proposed_objective
                        accepted_moves += 1
                        improved_this_pass = True
                        break
                if improved_this_pass:
                    break
            if improved_this_pass:
                break
        if not improved_this_pass:
            break

    return RefinementResult(best_coords, best_torsions, torsion_mask, True, accepted_moves, start_objective, best_objective)


def basin_retention_score(
    *,
    sequence: str,
    pre_coords: np.ndarray,
    post_coords: np.ndarray,
    pre_torsions: np.ndarray,
    post_torsions: np.ndarray,
    torsion_mask: np.ndarray,
) -> tuple[float, float, float, float]:
    rmsd = ca_rmsd(pre_coords, post_coords)
    torsion_shift = torsion_displacement_deg(pre_torsions, post_torsions, torsion_mask)
    rama_stability = rama_stability_fraction(sequence, pre_torsions, post_torsions)
    contact_stability = contact_similarity(pre_coords, post_coords)
    rmsd_component = max(0.0, 1.0 - rmsd / 5.0)
    torsion_component = max(0.0, 1.0 - torsion_shift / 35.0)
    # A local internal-coordinate nudge can pivot downstream coordinates enough
    # to raise global CA RMSD even when the torsion basin and contact pattern are
    # preserved. Keep RMSD in the score, but let torsion/Rama/contact stability
    # dominate the basin-preservation decision.
    score = 0.15 * rmsd_component + 0.35 * torsion_component + 0.30 * rama_stability + 0.20 * contact_stability
    return float(score), float(rmsd), float(torsion_shift), float(rama_stability)


def group_rows(rows: list[dict[str, object]]) -> dict[tuple[str, str], list[dict[str, object]]]:
    grouped: dict[tuple[str, str], list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        grouped[(str(row.get("chunk_id", "")), str(row.get("state_pair", "")))].append(row)
    return dict(grouped)


def relative_output_path(path: str | Path, root: str | Path) -> Path:
    path = Path(path)
    try:
        return path.relative_to(root)
    except ValueError:
        return Path(*path.parts[-3:])


def accepted_diversity_rows(rows: list[dict[str, object]], coords_by_id: dict[str, np.ndarray]) -> list[dict[str, object]]:
    diversity: list[dict[str, object]] = []
    for (_, _), group in group_rows(rows).items():
        group = sorted(group, key=lambda row: row_int(row.get("ensemble_rank"), default=999))
        for i, left in enumerate(group):
            for right in group[i + 1 :]:
                left_id = str(left["ensemble_id"])
                right_id = str(right["ensemble_id"])
                coords_left = coords_by_id[left_id]
                coords_right = coords_by_id[right_id]
                rmsd = ca_rmsd(coords_left, coords_right)
                contact = contact_similarity(coords_left, coords_right)
                length = min(coords_left.shape[0], coords_right.shape[0])
                denominator = max(1.0, 1.24 * (length - 15) ** (1.0 / 3.0) - 1.8 if length > 15 else 1.0)
                diversity.append(
                    {
                        "protein": left.get("protein", ""),
                        "chunk_id": left.get("chunk_id", ""),
                        "state_pair": left.get("state_pair", ""),
                        "ensemble_id_a": left_id,
                        "ensemble_id_b": right_id,
                        "basin_a": left.get("basin_id", ""),
                        "basin_b": right.get("basin_id", ""),
                        "ca_rmsd": rmsd,
                        "contact_map_similarity": contact,
                        "tm_score_approx": 1.0 / (1.0 + rmsd / denominator),
                    }
                )
    return diversity


def nearest_raw_basin(
    row: dict[str, object],
    refined_coords: np.ndarray,
    raw_by_group: dict[tuple[str, str], list[tuple[str, str, np.ndarray]]],
) -> tuple[str, str, float]:
    key = (str(row.get("chunk_id", "")), str(row.get("state_pair", "")))
    best_id = ""
    best_basin = ""
    best_rmsd = float("inf")
    for ensemble_id, basin_id, raw_coords in raw_by_group.get(key, []):
        rmsd = ca_rmsd(refined_coords, raw_coords)
        if rmsd < best_rmsd:
            best_id = ensemble_id
            best_basin = basin_id
            best_rmsd = rmsd
    if not math.isfinite(best_rmsd):
        best_rmsd = 0.0
    return best_id, best_basin, best_rmsd


def plot_status_by_basin(acceptance_rows: list[dict[str, object]], out_path: Path) -> None:
    basins = sorted({str(row.get("basin_id", "")) for row in acceptance_rows})
    statuses = ["accepted_clean", "accepted_but_needs_refinement", "rejected_clashing", "rejected_geometry_issue"]
    matrix = np.zeros((len(statuses), len(basins)), dtype=np.float32)
    for row in acceptance_rows:
        basin = str(row.get("basin_id", ""))
        status = str(row.get("final_acceptance_status", ""))
        if basin in basins and status in statuses:
            matrix[statuses.index(status), basins.index(basin)] += 1
    fig, ax = plt.subplots(figsize=(7, 4))
    bottom = np.zeros((len(basins),), dtype=np.float32)
    colors = ["#2f7d4f", "#8aa23f", "#b85c38", "#7a3b3b"]
    for status, values, color in zip(statuses, matrix, colors):
        ax.bar(basins, values, bottom=bottom, label=status, color=color)
        bottom += values
    ax.set_xlabel("Basin")
    ax.set_ylabel("Structures")
    ax.set_title("Final Acceptance By Basin")
    ax.legend(fontsize=7)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_basin_retention(refinement_rows: list[dict[str, object]], out_path: Path) -> None:
    scores = [row_float(row.get("basin_identity_retention_score")) for row in refinement_rows]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(scores, bins=np.linspace(0.0, 1.0, 21), color="#4d6f8f", edgecolor="white")
    ax.set_xlabel("Basin Identity Retention Score")
    ax.set_ylabel("Structures")
    ax.set_title("Pre/Post Basin Retention")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_clash_heatmap(group: list[dict[str, object]], reports_by_id: dict[str, tuple[ClashReport, ClashReport]], out_path: Path) -> None:
    if not group:
        return
    length = max(len(reports_by_id[str(row["ensemble_id"])][0].residue_clash_counts) for row in group)
    before = np.zeros((len(group), length), dtype=np.float32)
    after = np.zeros_like(before)
    labels: list[str] = []
    for row_index, row in enumerate(group):
        ensemble_id = str(row["ensemble_id"])
        pre_report, post_report = reports_by_id[ensemble_id]
        before[row_index, : len(pre_report.residue_clash_counts)] = pre_report.residue_clash_counts
        after[row_index, : len(post_report.residue_clash_counts)] = post_report.residue_clash_counts
        labels.append(str(row.get("basin_id", "")))
    fig, axes = plt.subplots(1, 2, figsize=(9, max(2.5, 0.55 * len(group) + 1.6)), sharey=True)
    vmax = max(1.0, float(max(before.max(), after.max())))
    for ax, matrix, title in zip(axes, (before, after), ("Raw Clashes", "Post-Refinement Clashes")):
        image = ax.imshow(matrix, aspect="auto", interpolation="nearest", cmap="magma", vmin=0.0, vmax=vmax)
        ax.set_xlabel("Residue")
        ax.set_title(title)
    axes[0].set_yticks(range(len(labels)), labels=labels)
    axes[0].set_ylabel("Basin")
    fig.colorbar(image, ax=axes.ravel().tolist(), fraction=0.025, pad=0.02)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_pre_post_overlay(group: list[dict[str, object]], raw_coords: dict[str, np.ndarray], refined_coords: dict[str, np.ndarray], out_path: Path) -> None:
    fig = plt.figure(figsize=(7, 5))
    ax = fig.add_subplot(111, projection="3d")
    for row in group[:4]:
        ensemble_id = str(row["ensemble_id"])
        basin = row.get("basin_id", "")
        raw_ca = raw_coords[ensemble_id][:, CA_IDX]
        refined_ca = refined_coords[ensemble_id][:, CA_IDX]
        ax.plot(raw_ca[:, 0], raw_ca[:, 1], raw_ca[:, 2], linestyle="--", alpha=0.45, label=f"{basin} raw")
        ax.plot(refined_ca[:, 0], refined_ca[:, 1], refined_ca[:, 2], linewidth=1.5, label=f"{basin} refined")
    ax.set_title(str(group[0].get("protein", "")))
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")
    ax.legend(fontsize=7)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_accepted_diversity(group: list[dict[str, object]], diversity_rows: list[dict[str, object]], out_path: Path) -> None:
    if len(group) < 2:
        return
    labels = [str(row.get("basin_id", "")) for row in group]
    index = {str(row["ensemble_id"]): i for i, row in enumerate(group)}
    matrix = np.zeros((len(group), len(group)), dtype=np.float32)
    for row in diversity_rows:
        i = index.get(str(row.get("ensemble_id_a", "")))
        j = index.get(str(row.get("ensemble_id_b", "")))
        if i is None or j is None:
            continue
        matrix[i, j] = matrix[j, i] = row_float(row.get("ca_rmsd"))
    fig, ax = plt.subplots(figsize=(4.5, 4))
    image = ax.imshow(matrix, cmap="viridis")
    ax.set_xticks(range(len(labels)), labels=labels)
    ax.set_yticks(range(len(labels)), labels=labels)
    ax.set_title("Accepted CA RMSD")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def summarize_acceptance(rows: list[dict[str, object]], group_key: str) -> list[dict[str, object]]:
    grouped: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        grouped[str(row.get(group_key, ""))].append(row)
    summary: list[dict[str, object]] = []
    for key, group in sorted(grouped.items()):
        final_counts = Counter(str(row.get("final_acceptance_status", "")) for row in group)
        accepted = sum(final_counts[status] for status in ACCEPTED_STATUSES)
        attempted = sum(str(row.get("refinement_attempted", "")) == "True" for row in group)
        successful = sum(str(row.get("refinement_success", "")) == "True" for row in group)
        summary.append(
            {
                group_key: key,
                "structure_count": len(group),
                "accepted_count": accepted,
                "accepted_fraction": accepted / max(1, len(group)),
                "accepted_clean_count": final_counts["accepted_clean"],
                "accepted_but_needs_refinement_count": final_counts["accepted_but_needs_refinement"],
                "rejected_clashing_count": final_counts["rejected_clashing"],
                "rejected_geometry_issue_count": final_counts["rejected_geometry_issue"],
                "refinement_attempted_count": attempted,
                "refinement_success_count": successful,
                "refinement_success_fraction": successful / max(1, attempted),
                "mean_pre_clash_severity": float(np.mean([row_float(row.get("pre_clash_severity")) for row in group])),
                "mean_post_clash_severity": float(np.mean([row_float(row.get("post_clash_severity")) for row in group])),
                "mean_basin_retention": float(np.mean([row_float(row.get("basin_identity_retention_score")) for row in group])),
            }
        )
    return summary


def refine_sampler_outputs(
    *,
    sampler_dir: Path,
    out_dir: Path,
    max_structures: int | None = None,
    max_plot_groups: int = 24,
) -> dict[str, object]:
    structure_rows = read_csv(sampler_dir / "generated_structures.csv")
    if max_structures is not None:
        structure_rows = structure_rows[:max_structures]
    if not structure_rows:
        raise ValueError(f"No generated structures found in {sampler_dir}")

    validation_by_id = {row.get("ensemble_id", ""): row for row in read_csv(sampler_dir / "geometry_validation.csv")}
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_coords_by_id: dict[str, np.ndarray] = {}
    refined_coords_by_id: dict[str, np.ndarray] = {}
    accepted_coords_by_id: dict[str, np.ndarray] = {}
    raw_by_group: dict[tuple[str, str], list[tuple[str, str, np.ndarray]]] = defaultdict(list)
    reports_by_id: dict[str, tuple[ClashReport, ClashReport]] = {}
    acceptance_rows: list[dict[str, object]] = []
    refinement_rows: list[dict[str, object]] = []
    accepted_rows: list[dict[str, object]] = []

    for row in structure_rows:
        ensemble_id = str(row.get("ensemble_id", ""))
        sequence, coords, torsions, torsion_mask = load_npz_structure(row.get("geometry_npz", ""))
        raw_validation = validate_geometry(sequence, coords, torsions)
        if ensemble_id in validation_by_id:
            raw_validation.update(
                {
                    "geometry_pass": str(validation_by_id[ensemble_id].get("geometry_pass", raw_validation["geometry_pass"])) == "True",
                    "steric_pass": str(validation_by_id[ensemble_id].get("steric_pass", raw_validation["steric_pass"])) == "True",
                }
            )
        pre_report = find_backbone_clashes(coords)
        initial_status, initial_reasons = classify_candidate(raw_validation, pre_report)
        should_refine = initial_status == "accepted_but_needs_refinement"
        result = (
            local_torsion_refine(sequence, coords, torsions, torsion_mask)
            if should_refine
            else RefinementResult(coords, torsions, torsion_mask, False, 0, clash_objective(pre_report), clash_objective(pre_report))
        )

        post_validation = validate_geometry(sequence, result.coords, result.torsions)
        post_report = find_backbone_clashes(result.coords)
        final_status, final_reasons = classify_candidate(post_validation, post_report)
        retention, pre_post_rmsd, torsion_shift, rama_stability = basin_retention_score(
            sequence=sequence,
            pre_coords=coords,
            post_coords=result.coords,
            pre_torsions=torsions,
            post_torsions=result.torsions,
            torsion_mask=torsion_mask,
        )
        refinement_success = (
            result.attempted
            and clash_objective(post_report) < clash_objective(pre_report)
            and final_status in ACCEPTED_STATUSES
            and retention >= 0.70
        )

        rel = relative_output_path(row.get("geometry_npz", ""), sampler_dir / "ensemble_structures")
        refined_npz = out_dir / "refined_structures" / rel
        refined_pdb = refined_npz.with_suffix(".pdb")
        metadata = {
            "source_ensemble_id": ensemble_id,
            "initial_acceptance_status": initial_status,
            "final_acceptance_status": final_status,
            "refinement_attempted": result.attempted,
            "accepted_moves": result.accepted_moves,
            "note": "Local torsion-nudge Ganesha refinement; no MD/OpenMM minimization.",
        }
        write_npz_record(sequence, result.coords, result.torsions, result.torsion_mask, refined_npz, metadata)
        write_pdb(sequence, result.coords, refined_pdb, model_name=f"{ensemble_id} refined")

        accepted_npz = ""
        accepted_pdb = ""
        if final_status in ACCEPTED_STATUSES and retention >= 0.65:
            accepted_npz_path = out_dir / "accepted_structures" / rel
            accepted_pdb_path = accepted_npz_path.with_suffix(".pdb")
            write_npz_record(sequence, result.coords, result.torsions, result.torsion_mask, accepted_npz_path, metadata)
            write_pdb(sequence, result.coords, accepted_pdb_path, model_name=f"{ensemble_id} accepted")
            accepted_npz = str(accepted_npz_path)
            accepted_pdb = str(accepted_pdb_path)
            accepted_coords_by_id[ensemble_id] = result.coords

        raw_coords_by_id[ensemble_id] = coords
        refined_coords_by_id[ensemble_id] = result.coords
        raw_by_group[(str(row.get("chunk_id", "")), str(row.get("state_pair", "")))].append(
            (ensemble_id, str(row.get("basin_id", "")), coords)
        )
        reports_by_id[ensemble_id] = (pre_report, post_report)

        acceptance = {
            "ensemble_id": ensemble_id,
            "protein": row.get("protein", ""),
            "chunk_id": row.get("chunk_id", ""),
            "accession": row.get("accession", ""),
            "state_pair": row.get("state_pair", ""),
            "ensemble_rank": row.get("ensemble_rank", ""),
            "basin_id": row.get("basin_id", ""),
            "basin_role": row.get("basin_role", ""),
            "initial_acceptance_status": initial_status,
            "final_acceptance_status": final_status,
            "clash_count": post_report.ca_clash_count + post_report.backbone_atom_clash_count,
            "ca_clash_count": post_report.ca_clash_count,
            "backbone_atom_clash_count": post_report.backbone_atom_clash_count,
            "clash_severity": post_report.clash_severity,
            "clean_fraction": post_report.clean_fraction,
            "max_local_clash_count": post_report.max_local_clash_count,
            "reason_codes": ";".join(final_reasons),
            "initial_reason_codes": ";".join(initial_reasons),
            "refinement_attempted": result.attempted,
            "refinement_success": refinement_success,
            "accepted_moves": result.accepted_moves,
            "raw_pdb_path": row.get("pdb_path", ""),
            "raw_geometry_npz": row.get("geometry_npz", ""),
            "refined_pdb_path": str(refined_pdb),
            "refined_geometry_npz": str(refined_npz),
            "accepted_pdb_path": accepted_pdb,
            "accepted_geometry_npz": accepted_npz,
        }
        acceptance_rows.append(acceptance)
        refinement_rows.append(
            {
                "ensemble_id": ensemble_id,
                "protein": row.get("protein", ""),
                "chunk_id": row.get("chunk_id", ""),
                "state_pair": row.get("state_pair", ""),
                "basin_id": row.get("basin_id", ""),
                "refinement_attempted": result.attempted,
                "accepted_moves": result.accepted_moves,
                "objective_before": result.objective_before,
                "objective_after": result.objective_after,
                "pre_ca_clash_count": pre_report.ca_clash_count,
                "post_ca_clash_count": post_report.ca_clash_count,
                "pre_backbone_atom_clash_count": pre_report.backbone_atom_clash_count,
                "post_backbone_atom_clash_count": post_report.backbone_atom_clash_count,
                "pre_clash_severity": pre_report.clash_severity,
                "post_clash_severity": post_report.clash_severity,
                "pre_clean_fraction": pre_report.clean_fraction,
                "post_clean_fraction": post_report.clean_fraction,
                "pre_refinement_vs_post_refinement_ca_rmsd": pre_post_rmsd,
                "pre_post_torsion_displacement_deg": torsion_shift,
                "pre_post_ramachandran_region_stability": rama_stability,
                "pre_post_contact_similarity": contact_similarity(coords, result.coords),
                "basin_identity_retention_score": retention,
                "refinement_success": refinement_success,
                "initial_acceptance_status": initial_status,
                "final_acceptance_status": final_status,
            }
        )

    for refinement in refinement_rows:
        ensemble_id = str(refinement["ensemble_id"])
        row = next(row for row in structure_rows if str(row.get("ensemble_id", "")) == ensemble_id)
        nearest_id, nearest_basin, nearest_rmsd = nearest_raw_basin(row, refined_coords_by_id[ensemble_id], raw_by_group)
        cluster_preserved = nearest_basin == str(row.get("basin_id", ""))
        refinement["nearest_raw_ensemble_after_refinement"] = nearest_id
        refinement["nearest_raw_basin_after_refinement"] = nearest_basin
        refinement["nearest_raw_basin_rmsd"] = nearest_rmsd
        refinement["diversity_cluster_assignment_preserved"] = cluster_preserved
        for acceptance in acceptance_rows:
            if acceptance["ensemble_id"] == ensemble_id:
                acceptance["basin_identity_retention_score"] = refinement["basin_identity_retention_score"]
                acceptance["diversity_cluster_assignment_preserved"] = cluster_preserved
                break

    accepted_lookup = {row["ensemble_id"]: row for row in acceptance_rows if row["final_acceptance_status"] in ACCEPTED_STATUSES and row.get("accepted_pdb_path")}
    for row in structure_rows:
        ensemble_id = str(row.get("ensemble_id", ""))
        if ensemble_id not in accepted_lookup:
            continue
        accepted = accepted_lookup[ensemble_id]
        accepted_rows.append(
            {
                **row,
                "acceptance_status": accepted["final_acceptance_status"],
                "accepted_pdb_path": accepted["accepted_pdb_path"],
                "accepted_geometry_npz": accepted["accepted_geometry_npz"],
                "clash_count": accepted["clash_count"],
                "clash_severity": accepted["clash_severity"],
                "clean_fraction": accepted["clean_fraction"],
                "basin_identity_retention_score": accepted["basin_identity_retention_score"],
                "diversity_cluster_assignment_preserved": accepted["diversity_cluster_assignment_preserved"],
            }
        )

    accepted_diversity = accepted_diversity_rows(accepted_rows, accepted_coords_by_id)

    write_csv(out_dir / "ensemble_acceptance.csv", acceptance_rows)
    write_csv(out_dir / "refinement_metrics.csv", refinement_rows)
    write_csv(out_dir / "accepted_ensemble.csv", accepted_rows)
    write_csv(out_dir / "accepted_diversity.csv", accepted_diversity)
    write_csv(out_dir / "acceptance_summary.csv", summarize_acceptance([{**a, **r} for a, r in zip(acceptance_rows, refinement_rows)], "protein"))
    write_csv(out_dir / "basin_acceptance_summary.csv", summarize_acceptance([{**a, **r} for a, r in zip(acceptance_rows, refinement_rows)], "basin_id"))

    figure_count = 0
    plot_status_by_basin(acceptance_rows, out_dir / "figures" / "accepted_vs_rejected_by_basin.png")
    plot_basin_retention(refinement_rows, out_dir / "figures" / "basin_retention_histogram.png")
    figure_count += 2
    accepted_grouped = group_rows(accepted_rows)
    all_grouped = group_rows(structure_rows)
    diversity_by_group: dict[tuple[str, str], list[dict[str, object]]] = defaultdict(list)
    for row in accepted_diversity:
        diversity_by_group[(str(row.get("chunk_id", "")), str(row.get("state_pair", "")))].append(row)
    for index, (key, group) in enumerate(sorted(all_grouped.items())):
        if index >= max_plot_groups:
            break
        group = sorted(group, key=lambda row: row_int(row.get("ensemble_rank"), default=999))
        stem = safe_id(f"{key[0]}__{key[1]}")
        plot_clash_heatmap(group, reports_by_id, out_dir / "figures" / f"{stem}_clash_heatmap.png")
        plot_pre_post_overlay(group, raw_coords_by_id, refined_coords_by_id, out_dir / "figures" / f"{stem}_pre_post_overlay.png")
        figure_count += 2
        accepted_group = sorted(accepted_grouped.get(key, []), key=lambda row: row_int(row.get("ensemble_rank"), default=999))
        if len(accepted_group) >= 2:
            plot_accepted_diversity(accepted_group, diversity_by_group.get(key, []), out_dir / "figures" / f"{stem}_accepted_diversity.png")
            figure_count += 1

    final_counts = Counter(str(row["final_acceptance_status"]) for row in acceptance_rows)
    initial_counts = Counter(str(row["initial_acceptance_status"]) for row in acceptance_rows)
    metadata = {
        "sampler_dir": str(sampler_dir),
        "structure_count": len(structure_rows),
        "accepted_structure_count": len(accepted_rows),
        "accepted_diversity_row_count": len(accepted_diversity),
        "refinement_attempted_count": sum(str(row.get("refinement_attempted", "")) == "True" for row in acceptance_rows),
        "refinement_success_count": sum(str(row.get("refinement_success", "")) == "True" for row in acceptance_rows),
        "initial_status_counts": dict(initial_counts),
        "final_status_counts": dict(final_counts),
        "figure_count": figure_count,
        "note": "Ganesha-mode steric filter plus local torsion-nudge refinement; no MD, OpenMM, MSA, AlphaFold, ESMFold, or sidechains.",
    }
    (out_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")
    return metadata


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Filter and locally refine Psibelius torsion-path backbone ensembles.")
    parser.add_argument("--sampler-dir", type=Path, default=Path("data/psibelius_torsion_sampler"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/psibelius_physics_refinement"))
    parser.add_argument("--max-structures", type=int, default=None)
    parser.add_argument("--max-plot-groups", type=int, default=24)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    metadata = refine_sampler_outputs(
        sampler_dir=args.sampler_dir,
        out_dir=args.out_dir,
        max_structures=args.max_structures,
        max_plot_groups=args.max_plot_groups,
    )
    print(
        f"Done: {metadata['accepted_structure_count']} accepted of "
        f"{metadata['structure_count']} structures. Output: {args.out_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
