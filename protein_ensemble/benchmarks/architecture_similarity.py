"""Compare protein structures as flexible secondary-structure architectures.

This module intentionally returns a *profile* rather than treating one score as
a universal structural truth.  It is useful when two proteins can retain a
similar ordered secondary-structure architecture while their global coordinate
superposition is poor.
"""

from __future__ import annotations

import csv
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from protein_ensemble.preprocessing.geometry import CA_IDX, compute_backbone_torsions, compute_residue_frames
from protein_ensemble.preprocessing.structure import BackboneChain, extract_backbone_chain
from protein_ensemble.chunking.registry import ramachandran_basin


@dataclass(frozen=True)
class AlignmentColumn:
    reference_index: int | None
    mobile_index: int | None
    reference_aa: str
    mobile_aa: str


@dataclass(frozen=True)
class SseSegment:
    kind: str
    start: int
    end: int

    @property
    def length(self) -> int:
        return self.end - self.start + 1


# Approximate standard side-chain volumes in A^3. They are a composition
# diagnostic, not a substitute for explicitly modelling side-chain atoms.
SIDECHAIN_VOLUME = {
    "A": 88.6, "R": 173.4, "N": 114.1, "D": 111.1, "C": 108.5,
    "Q": 143.8, "E": 138.4, "G": 60.1, "H": 153.2, "I": 166.7,
    "L": 166.7, "K": 168.6, "M": 162.9, "F": 189.9, "P": 112.7,
    "S": 89.0, "T": 116.1, "W": 227.8, "Y": 193.6, "V": 140.0,
}


def needleman_wunsch(reference: str, mobile: str) -> list[AlignmentColumn]:
    """Global sequence alignment with deliberately simple, reproducible scoring."""

    rows, cols = len(reference) + 1, len(mobile) + 1
    score = np.zeros((rows, cols), dtype=np.int32)
    trace = np.zeros((rows, cols), dtype=np.int8)
    score[:, 0] = -2 * np.arange(rows)
    score[0, :] = -2 * np.arange(cols)
    trace[1:, 0] = 1
    trace[0, 1:] = 2
    for i in range(1, rows):
        for j in range(1, cols):
            diagonal = score[i - 1, j - 1] + (2 if reference[i - 1] == mobile[j - 1] else -1)
            up = score[i - 1, j] - 2
            left = score[i, j - 1] - 2
            best = max(diagonal, up, left)
            score[i, j] = best
            trace[i, j] = 0 if best == diagonal else (1 if best == up else 2)

    columns: list[AlignmentColumn] = []
    i, j = len(reference), len(mobile)
    while i or j:
        direction = trace[i, j] if i and j else (1 if i else 2)
        if direction == 0:
            i, j = i - 1, j - 1
            columns.append(AlignmentColumn(i, j, reference[i], mobile[j]))
        elif direction == 1:
            i -= 1
            columns.append(AlignmentColumn(i, None, reference[i], "-"))
        else:
            j -= 1
            columns.append(AlignmentColumn(None, j, "-", mobile[j]))
    return list(reversed(columns))


def matched_pairs(columns: list[AlignmentColumn]) -> list[tuple[int, int]]:
    return [
        (column.reference_index, column.mobile_index)
        for column in columns
        if column.reference_index is not None and column.mobile_index is not None
    ]


def kabsch_distances(reference_ca: np.ndarray, mobile_ca: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Return post-superposition distances, RMSD, and a standard TM-like proxy."""

    if len(reference_ca) < 3:
        return np.full((len(reference_ca),), np.nan), math.nan, math.nan
    ref_centered = reference_ca.astype(np.float64) - reference_ca.mean(axis=0, keepdims=True)
    mob_centered = mobile_ca.astype(np.float64) - mobile_ca.mean(axis=0, keepdims=True)
    covariance = ref_centered.T @ mob_centered
    u, _, vt = np.linalg.svd(covariance)
    determinant = np.sign(np.linalg.det(vt.T @ u.T))
    # Coordinates are row vectors, so the optimal transform is U D Vt.
    # The transposed V U form is for the column-vector convention.
    rotation = u @ np.diag([1.0, 1.0, determinant]) @ vt
    distances = np.linalg.norm(ref_centered @ rotation - mob_centered, axis=1)
    rmsd = float(np.sqrt(np.mean(distances**2)))
    d0 = max(0.5, 1.24 * ((len(distances) - 15) ** (1.0 / 3.0)) - 1.8) if len(distances) > 15 else 0.5
    tm_like = float(np.mean(1.0 / (1.0 + (distances / d0) ** 2)))
    return distances, rmsd, tm_like


def coarse_secondary_structure(coords: np.ndarray) -> np.ndarray:
    """Infer H/E/C labels from backbone torsions without an external DSSP binary."""

    angles, _, valid = compute_backbone_torsions(coords)
    phi, psi = np.degrees(angles[:, 0]), np.degrees(angles[:, 1])
    labels = np.full((len(coords),), "C", dtype="U1")
    helix = valid[:, 0] & valid[:, 1] & (phi >= -105) & (phi <= -25) & (psi >= -90) & (psi <= 45)
    strand = valid[:, 0] & valid[:, 1] & (phi >= -180) & (phi <= -55) & (psi >= 55) & (psi <= 180)
    labels[helix] = "H"
    labels[strand] = "E"
    # Isolated torsion assignments are not a secondary-structure element.
    for kind in ("H", "E"):
        positions = np.flatnonzero(labels == kind)
        if not len(positions):
            continue
        runs = np.split(positions, np.where(np.diff(positions) != 1)[0] + 1)
        for run in runs:
            if len(run) < 3:
                labels[run] = "C"
    return labels


def sse_segments(labels: np.ndarray) -> list[SseSegment]:
    segments: list[SseSegment] = []
    start = 0
    for index in range(1, len(labels) + 1):
        if index == len(labels) or labels[index] != labels[start]:
            if labels[start] != "C":
                segments.append(SseSegment(str(labels[start]), start, index - 1))
            start = index
    return segments


def sse_order_similarity(reference: list[SseSegment], mobile: list[SseSegment]) -> float:
    """Type/order-aware segment alignment, gently penalising length differences."""

    if not reference or not mobile:
        return 0.0
    dp = np.zeros((len(reference) + 1, len(mobile) + 1), dtype=np.float64)
    for i, ref in enumerate(reference, start=1):
        for j, mob in enumerate(mobile, start=1):
            match = 0.0
            if ref.kind == mob.kind:
                match = min(ref.length, mob.length) / max(ref.length, mob.length)
            dp[i, j] = max(dp[i - 1, j], dp[i, j - 1], dp[i - 1, j - 1] + match)
    return float(dp[-1, -1] / max(len(reference), len(mobile)))


def sse_type_order_similarity(reference: list[SseSegment], mobile: list[SseSegment]) -> float:
    """Secondary-structure token order only, deliberately ignoring run length."""

    return _lcs_similarity([segment.kind for segment in reference], [segment.kind for segment in mobile])


def _contact_set(coords: np.ndarray, pairs: list[tuple[int, int]], cutoff: float = 8.0) -> set[tuple[int, int]]:
    ca = coords[:, CA_IDX]
    contacts: set[tuple[int, int]] = set()
    for left, (ref_i, _) in enumerate(pairs):
        for right in range(left + 1, len(pairs)):
            ref_j, _ = pairs[right]
            if abs(ref_i - ref_j) <= 4:
                continue
            if np.linalg.norm(ca[ref_i] - ca[ref_j]) <= cutoff:
                contacts.add((left, right))
    return contacts


def contact_topology_similarity(reference: np.ndarray, mobile: np.ndarray, pairs: list[tuple[int, int]]) -> tuple[float, int, int, int]:
    ref_contacts = _contact_set(reference, pairs)
    swapped = [(mobile_index, reference_index) for reference_index, mobile_index in pairs]
    mobile_contacts = _contact_set(mobile, swapped)
    union = ref_contacts | mobile_contacts
    score = len(ref_contacts & mobile_contacts) / len(union) if union else 1.0
    return float(score), len(ref_contacts), len(mobile_contacts), len(ref_contacts & mobile_contacts)


def circular_difference_degrees(first: float, second: float) -> float:
    return float(abs(np.degrees(np.arctan2(np.sin(first - second), np.cos(first - second)))))


def torsion_similarity(reference: BackboneChain, mobile: BackboneChain, pairs: list[tuple[int, int]]) -> float:
    ref_angles, _, ref_valid = compute_backbone_torsions(reference.coords)
    mob_angles, _, mob_valid = compute_backbone_torsions(mobile.coords)
    scores: list[float] = []
    for ref_i, mob_i in pairs:
        if not (ref_valid[ref_i, :2].all() and mob_valid[mob_i, :2].all()):
            continue
        delta = (circular_difference_degrees(ref_angles[ref_i, 0], mob_angles[mob_i, 0]) + circular_difference_degrees(ref_angles[ref_i, 1], mob_angles[mob_i, 1])) / 2.0
        tolerance = 55.0 if "G" in {reference.sequence[ref_i], mobile.sequence[mob_i]} else 35.0
        scores.append(max(0.0, 1.0 - delta / tolerance))
    return float(np.mean(scores)) if scores else 0.0


def ramapath_shard_labels(chain: BackboneChain) -> list[str]:
    """Return the PEG's coarse local geometry shard at every observed residue."""

    angles, _, valid = compute_backbone_torsions(chain.coords)
    labels: list[str] = []
    for index, aa in enumerate(chain.sequence):
        if not (valid[index, 0] and valid[index, 1]):
            labels.append("unknown")
        else:
            labels.append(ramachandran_basin(angles[index, 0], angles[index, 1], aa))
    return labels


def _compressed_shard_runs(labels: list[str]) -> list[str]:
    return [label for index, label in enumerate(labels) if index == 0 or label != labels[index - 1]]


def _lcs_similarity(reference: list[str], mobile: list[str]) -> float:
    if not reference or not mobile:
        return 0.0
    dp = np.zeros((len(reference) + 1, len(mobile) + 1), dtype=np.int16)
    for i, ref in enumerate(reference, start=1):
        for j, mob in enumerate(mobile, start=1):
            dp[i, j] = max(dp[i - 1, j], dp[i, j - 1], dp[i - 1, j - 1] + int(ref == mob))
    return float(dp[-1, -1] / max(len(reference), len(mobile)))


def shard_similarity_profile(
    reference: BackboneChain,
    mobile: BackboneChain,
    pairs: list[tuple[int, int]],
) -> tuple[dict[str, float], list[dict[str, object]]]:
    """Compare directly observed Ramapath shards and their local grammar."""

    ref_labels = ramapath_shard_labels(reference)
    mob_labels = ramapath_shard_labels(mobile)
    rows: list[dict[str, object]] = []
    residue_matches = 0
    sequential_labels_ref: list[str] = []
    sequential_labels_mob: list[str] = []
    transition_matches = 0
    comparable_transitions = 0
    previous: tuple[int, int] | None = None
    for alignment_rank, (ref_i, mob_i) in enumerate(pairs, start=1):
        ref_label, mob_label = ref_labels[ref_i], mob_labels[mob_i]
        same = ref_label == mob_label
        residue_matches += int(same)
        sequential_labels_ref.append(ref_label)
        sequential_labels_mob.append(mob_label)
        transition_match: bool | None = None
        if previous is not None and ref_i == previous[0] + 1 and mob_i == previous[1] + 1:
            ref_transition = f"{ref_labels[previous[0]]}>{ref_label}"
            mob_transition = f"{mob_labels[previous[1]]}>{mob_label}"
            transition_match = ref_transition == mob_transition
            transition_matches += int(transition_match)
            comparable_transitions += 1
        rows.append(
            {
                "alignment_rank": alignment_rank,
                "reference_index": ref_i + 1,
                "reference_residue_number": reference.residue_numbers[ref_i],
                "reference_aa": reference.sequence[ref_i],
                "reference_shard": ref_label,
                "mobile_index": mob_i + 1,
                "mobile_residue_number": mobile.residue_numbers[mob_i],
                "mobile_aa": mobile.sequence[mob_i],
                "mobile_shard": mob_label,
                "same_shard": same,
                "same_adjacent_transition": transition_match if transition_match is not None else "",
            }
        )
        previous = (ref_i, mob_i)
    profile = {
        "ramapath_shard_similarity": residue_matches / len(pairs) if pairs else 0.0,
        "shard_transition_similarity": transition_matches / comparable_transitions if comparable_transitions else 0.0,
        "shard_run_order_similarity": _lcs_similarity(
            _compressed_shard_runs(sequential_labels_ref),
            _compressed_shard_runs(sequential_labels_mob),
        ),
    }
    return profile, rows


def _local_ca_scale(ca: np.ndarray, index: int) -> float:
    steps = []
    if index:
        steps.append(float(np.linalg.norm(ca[index] - ca[index - 1])))
    if index + 1 < len(ca):
        steps.append(float(np.linalg.norm(ca[index + 1] - ca[index])))
    return float(np.mean(steps)) if steps else 3.8


def continuous_shard_profile(
    reference: BackboneChain,
    mobile: BackboneChain,
    pairs: list[tuple[int, int]],
    distances: np.ndarray,
) -> tuple[dict[str, float], list[dict[str, object]]]:
    """Compare local backbone shards in their own frames and local length scale.

    This is invariant to global translation/rotation and normalises each local
    CA neighborhood by its peptide-step length. It intentionally does *not*
    globally rescale the protein, because global size can encode real topology
    and packing differences.
    """

    ref_angles, _, ref_valid = compute_backbone_torsions(reference.coords)
    mob_angles, _, mob_valid = compute_backbone_torsions(mobile.coords)
    ref_frames, _ = compute_residue_frames(reference.coords)
    mob_frames, _ = compute_residue_frames(mobile.coords)
    ref_ca, mob_ca = reference.coords[:, CA_IDX], mobile.coords[:, CA_IDX]
    mapping = dict(pairs)
    ref_shards = ramapath_shard_labels(reference)
    mob_shards = ramapath_shard_labels(mobile)
    rows: list[dict[str, object]] = []
    combined_scores: list[float] = []
    same_shard_scores: list[float] = []
    scale_ratios: list[float] = []
    sidechain_gaps: list[float] = []
    for (ref_i, mob_i), ca_residual in zip(pairs, distances):
        torsion_score = math.nan
        if ref_valid[ref_i, :2].all() and mob_valid[mob_i, :2].all():
            delta = (circular_difference_degrees(ref_angles[ref_i, 0], mob_angles[mob_i, 0]) + circular_difference_degrees(ref_angles[ref_i, 1], mob_angles[mob_i, 1])) / 2.0
            torsion_score = math.exp(-delta / 45.0)

        ref_scale, mob_scale = _local_ca_scale(ref_ca, ref_i), _local_ca_scale(mob_ca, mob_i)
        scale_ratio = ref_scale / max(mob_scale, 1e-6)
        scale_ratios.append(scale_ratio)
        local_distances: list[float] = []
        # A neighbour contributes only when its sequence correspondence is
        # contiguous in both structures; insertions cannot fake local shape.
        for offset in (-2, -1, 1, 2):
            ref_neighbor = ref_i + offset
            if not (0 <= ref_neighbor < len(ref_ca) and mapping.get(ref_neighbor) == mob_i + offset and 0 <= mob_i + offset < len(mob_ca)):
                continue
            ref_vector = (ref_ca[ref_neighbor] - ref_ca[ref_i]) @ ref_frames[ref_i].T / ref_scale
            mob_vector = (mob_ca[mob_i + offset] - mob_ca[mob_i]) @ mob_frames[mob_i].T / mob_scale
            local_distances.append(float(np.linalg.norm(ref_vector - mob_vector)))
        local_rms = float(np.sqrt(np.mean(np.square(local_distances)))) if local_distances else math.nan
        local_score = math.exp(-local_rms / 0.35) if math.isfinite(local_rms) else math.nan
        usable = [score for score in (torsion_score, local_score) if math.isfinite(score)]
        continuous_score = float(np.mean(usable)) if usable else math.nan
        if math.isfinite(continuous_score):
            combined_scores.append(continuous_score)
            if ref_shards[ref_i] == mob_shards[mob_i]:
                same_shard_scores.append(continuous_score)

        volume_ref = SIDECHAIN_VOLUME.get(reference.sequence[ref_i], 120.0)
        volume_mob = SIDECHAIN_VOLUME.get(mobile.sequence[mob_i], 120.0)
        volume_gap = abs(volume_ref - volume_mob) / ((volume_ref + volume_mob) / 2.0)
        sidechain_gaps.append(volume_gap)
        rows.append(
            {
                "reference_index": ref_i + 1,
                "mobile_index": mob_i + 1,
                "reference_shard": ref_shards[ref_i],
                "mobile_shard": mob_shards[mob_i],
                "torsion_kernel_similarity": torsion_score,
                "local_frame_rms_normalized": local_rms,
                "local_frame_similarity": local_score,
                "continuous_shard_similarity": continuous_score,
                "local_scale_ratio_reference_over_mobile": scale_ratio,
                "sidechain_volume_relative_difference": volume_gap,
                "ca_residual_after_global_superposition": float(ca_residual),
            }
        )
    valid_for_correlation = [
        (row["sidechain_volume_relative_difference"], row["ca_residual_after_global_superposition"])
        for row in rows
        if math.isfinite(float(row["sidechain_volume_relative_difference"]))
    ]
    if len(valid_for_correlation) >= 3:
        volume_values, residual_values = np.asarray(valid_for_correlation).T
        if np.std(volume_values) > 1e-12 and np.std(residual_values) > 1e-12:
            correlation = float(np.corrcoef(volume_values, residual_values)[0, 1])
        else:
            correlation = math.nan
    else:
        correlation = math.nan
    ref_radius = float(np.sqrt(np.mean(np.sum((ref_ca - ref_ca.mean(axis=0)) ** 2, axis=1))))
    mob_radius = float(np.sqrt(np.mean(np.sum((mob_ca - mob_ca.mean(axis=0)) ** 2, axis=1))))
    profile = {
        "continuous_shard_similarity": float(np.mean(combined_scores)) if combined_scores else 0.0,
        "continuous_similarity_within_same_coarse_shard": float(np.mean(same_shard_scores)) if same_shard_scores else 0.0,
        "mean_local_scale_ratio_reference_over_mobile": float(np.mean(scale_ratios)) if scale_ratios else math.nan,
        "global_backbone_radius_gyration_ratio_reference_over_mobile": ref_radius / max(mob_radius, 1e-6),
        "mean_sidechain_volume_relative_difference": float(np.mean(sidechain_gaps)) if sidechain_gaps else math.nan,
        "sidechain_volume_vs_ca_residual_correlation": correlation,
    }
    return profile, rows


def flexible_geometry_similarity(
    reference: BackboneChain,
    mobile: BackboneChain,
    pairs: list[tuple[int, int]],
    distances: np.ndarray,
    reference_ss: np.ndarray,
    mobile_ss: np.ndarray,
) -> tuple[float, float]:
    scores: list[float] = []
    within_tolerance = 0
    for (ref_i, mob_i), distance in zip(pairs, distances):
        flexible = "G" in {reference.sequence[ref_i], mobile.sequence[mob_i]} or "C" in {reference_ss[ref_i], mobile_ss[mob_i]}
        tolerance = 4.0 if "G" in {reference.sequence[ref_i], mobile.sequence[mob_i]} else (3.0 if flexible else 2.0)
        scores.append(max(0.0, 1.0 - float(distance) / tolerance))
        within_tolerance += int(distance <= tolerance)
    return float(np.mean(scores)) if scores else 0.0, within_tolerance / len(scores) if scores else 0.0


def compare_architecture(reference: BackboneChain, mobile: BackboneChain) -> tuple[dict[str, object], list[AlignmentColumn]]:
    columns = needleman_wunsch(reference.sequence, mobile.sequence)
    pairs = matched_pairs(columns)
    if len(pairs) < 3:
        raise ValueError("The sequence alignment has fewer than three matched residues.")
    ref_indices, mob_indices = zip(*pairs)
    distances, rmsd, tm_like = kabsch_distances(reference.coords[list(ref_indices), CA_IDX], mobile.coords[list(mob_indices), CA_IDX])
    ref_ss, mob_ss = coarse_secondary_structure(reference.coords), coarse_secondary_structure(mobile.coords)
    ref_segments, mob_segments = sse_segments(ref_ss), sse_segments(mob_ss)
    sso = sse_order_similarity(ref_segments, mob_segments)
    sse_type_order = sse_type_order_similarity(ref_segments, mob_segments)
    contact, ref_n, mob_n, shared_n = contact_topology_similarity(reference.coords, mobile.coords, pairs)
    torsion = torsion_similarity(reference, mobile, pairs)
    shard_profile, shard_rows = shard_similarity_profile(reference, mobile, pairs)
    continuous_profile, continuous_rows = continuous_shard_profile(reference, mobile, pairs, distances)
    flexible, within = flexible_geometry_similarity(reference, mobile, pairs, distances, ref_ss, mob_ss)
    architecture = 0.35 * sso + 0.30 * contact + 0.20 * torsion + 0.15 * flexible
    matched_identical = sum(reference.sequence[i] == mobile.sequence[j] for i, j in pairs)
    result: dict[str, object] = {
        "reference": f"{reference.pdb_id}_{reference.chain_id}",
        "mobile": f"{mobile.pdb_id}_{mobile.chain_id}",
        "reference_length": len(reference.sequence),
        "mobile_length": len(mobile.sequence),
        "aligned_residues": len(pairs),
        "sequence_identity_over_aligned": matched_identical / len(pairs),
        "rmsd_ca": rmsd,
        "tm_like": tm_like,
        "sse_order_similarity": sso,
        "sse_type_order_similarity": sse_type_order,
        "contact_topology_similarity": contact,
        "torsion_similarity": torsion,
        **shard_profile,
        **continuous_profile,
        "flexible_geometry_similarity": flexible,
        "fraction_within_residue_tolerance": within,
        "structural_architecture_concordance": architecture,
        "reference_sse_segments": [asdict(segment) for segment in ref_segments],
        "mobile_sse_segments": [asdict(segment) for segment in mob_segments],
        "reference_contacts": ref_n,
        "mobile_contacts": mob_n,
        "shared_contacts": shared_n,
        "shard_residue_rows": shard_rows,
        "continuous_shard_rows": continuous_rows,
        "metric_note": "Prototype profile; SAC is an interpretable weighted summary, not a validated replacement for TM-score or RMSD.",
    }
    return result, columns


def compare_mmcif_chains(reference_path: Path, reference_id: str, reference_chain: str, mobile_path: Path, mobile_id: str, mobile_chain: str) -> tuple[dict[str, object], list[AlignmentColumn]]:
    reference = extract_backbone_chain(reference_path, reference_id, reference_chain)
    mobile = extract_backbone_chain(mobile_path, mobile_id, mobile_chain)
    return compare_architecture(reference, mobile)


def write_comparison(output_dir: Path, results: list[dict[str, object]], alignments: dict[str, list[AlignmentColumn]]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    scalar_fields = [key for key, value in results[0].items() if not isinstance(value, (list, dict))]
    with (output_dir / "architecture_comparison.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=scalar_fields)
        writer.writeheader()
        writer.writerows([{field: row[field] for field in scalar_fields} for row in results])
    with (output_dir / "architecture_comparison.json").open("w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2)
    with (output_dir / "alignment_columns.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["comparison", "reference_index", "mobile_index", "reference_aa", "mobile_aa"])
        for comparison, columns in alignments.items():
            for column in columns:
                writer.writerow([comparison, column.reference_index, column.mobile_index, column.reference_aa, column.mobile_aa])
    shard_rows = []
    for result in results:
        comparison = f"{result['reference']}_vs_{result['mobile']}"
        for row in result.get("shard_residue_rows", []):
            shard_rows.append({"comparison": comparison, **row})
    if shard_rows:
        with (output_dir / "shard_similarity.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(shard_rows[0]))
            writer.writeheader()
            writer.writerows(shard_rows)
    continuous_rows = []
    for result in results:
        comparison = f"{result['reference']}_vs_{result['mobile']}"
        for row in result.get("continuous_shard_rows", []):
            continuous_rows.append({"comparison": comparison, **row})
    if continuous_rows:
        with (output_dir / "continuous_shard_similarity.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(continuous_rows[0]))
            writer.writeheader()
            writer.writerows(continuous_rows)


def build_report(results: list[dict[str, object]], output_dir: Path, source_note: str) -> None:
    ordered = sorted(results, key=lambda row: float(row["structural_architecture_concordance"]), reverse=True)
    lines = [
        "# Flexible Structural Architecture Comparison",
        "",
        source_note,
        "",
        "## Interpretation",
        "",
        "Structural Architecture Concordance (SAC) combines SSE order (35%), aligned contact topology (30%), backbone torsions (20%), and residue-flexible local geometry (15%). It is a hypothesis-generating profile, not a replacement for validated structure alignment or a claim of homology.",
        "",
        "A glycine receives a wider local tolerance (4 A); loop residues receive 3 A; regular secondary-structure residues receive 2 A. This prevents mobile residues from dominating the coordinate penalty without declaring arbitrary folds equivalent.",
        "",
        "## Results",
        "",
        "| comparison | RMSD CA | TM-like | SSE tokens | SSE architecture | coarse shards | continuous shards | contacts | torsions | flexible geometry | SAC |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in ordered:
        lines.append(
            "| {reference} vs {mobile} | {rmsd_ca:.2f} | {tm_like:.3f} | {sse_type_order_similarity:.3f} | {sse_order_similarity:.3f} | {ramapath_shard_similarity:.3f} | {continuous_shard_similarity:.3f} | {contact_topology_similarity:.3f} | {torsion_similarity:.3f} | {flexible_geometry_similarity:.3f} | {structural_architecture_concordance:.3f} |".format(**row)
        )
    lines.extend([
        "",
        "## Next Validation Step",
        "",
        "Use this pair only as a motivating case. A publishable metric needs a preregistered benchmark containing same-fold designs, deliberately topology-matched decoys, unrelated structures, alternate-state pairs, and replicate crystal copies. Report the component profile alongside RMSD/TM-score rather than optimising the composite retrospectively on this example.",
    ])
    (output_dir / "architecture_comparison_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
