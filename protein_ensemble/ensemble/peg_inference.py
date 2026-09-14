from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np

from protein_ensemble.ensemble.context_presets import (
    ContextPreset,
    build_context_imprint,
    split_csv,
    write_context_imprint,
)
from protein_ensemble.ensemble.basin_selector import DEFAULT_MODEL_PATH, load_model, score_candidate_rows
from protein_ensemble.ensemble.basin_occupancy import (
    DEFAULT_CONTEXTS as DEFAULT_OCCUPANCY_CONTEXTS,
    DEFAULT_OCCUPANCY_MODEL,
    write_occupancy_report,
)
from protein_ensemble.ensemble.physics_refinement import (
    ACCEPTED_STATUSES,
    load_npz_structure,
    refine_sampler_outputs,
)
from protein_ensemble.ensemble.latent_torsion_ensemble import (
    DEFAULT_MODEL_PATH as DEFAULT_LATENT_TORSION_MODEL,
    context_vector_from_preset,
    sample_latent_torsion_ensemble,
)
from protein_ensemble.ensemble.torsion_path_sampler import (
    ca_rmsd,
    contact_similarity,
    default_torsions_for_sequence,
    reconstruct_backbone_from_torsions,
    row_float,
    row_int,
    safe_id,
    validate_geometry,
    write_csv,
    write_npz_record,
    write_pdb,
)


AA_ALPHABET = set("ACDEFGHIKLMNPQRSTVWYXUOBZ")
KNOWN_ACCEPTED_TABLES = (
    Path("data/psibelius_physics_refinement_xcl1/accepted_ensemble.csv"),
    Path("data/psibelius_physics_refinement/accepted_ensemble.csv"),
)
DEFAULT_LEARNED_CONFIDENCE_THRESHOLD = 0.18


def read_csv(path: str | Path) -> list[dict[str, str]]:
    from protein_ensemble.ensemble.torsion_path_sampler import read_csv as _read_csv

    return _read_csv(path)


def clean_sequence(text: str) -> str:
    sequence_parts: list[str] = []
    for line in str(text or "").splitlines():
        line = line.strip()
        if not line or line.startswith(">"):
            continue
        sequence_parts.append(line)
    sequence = "".join(ch for ch in "".join(sequence_parts).upper() if ch.isalpha())
    sequence = "".join(ch if ch in AA_ALPHABET else "X" for ch in sequence)
    sequence = sequence.replace("U", "C")
    return sequence


def read_sequence(*, sequence: str | None = None, fasta: Path | None = None) -> str:
    if fasta is not None:
        return clean_sequence(fasta.read_text(encoding="utf-8"))
    return clean_sequence(sequence or "")


def query_id_for_sequence(sequence: str, label: str = "query") -> str:
    digest = hashlib.sha1(sequence.encode("ascii", errors="ignore")).hexdigest()[:10]
    return f"{safe_id(label)}_{len(sequence)}_{digest}"


def sequence_features(sequence: str) -> dict[str, float]:
    length = max(1, len(sequence))
    counts = {aa: sequence.count(aa) for aa in sorted(set(sequence))}
    charged = sum(sequence.count(aa) for aa in "DEKRH")
    acidic = sum(sequence.count(aa) for aa in "DE")
    basic = sum(sequence.count(aa) for aa in "KRH")
    hydrophobic = sum(sequence.count(aa) for aa in "AILMFWVY")
    polar = sum(sequence.count(aa) for aa in "STNQCY")
    metal_ligating = sum(sequence.count(aa) for aa in "CHDE")
    return {
        "length": float(len(sequence)),
        "cysteine_count": float(counts.get("C", 0)),
        "cysteine_fraction": counts.get("C", 0) / length,
        "histidine_count": float(counts.get("H", 0)),
        "proline_fraction": counts.get("P", 0) / length,
        "glycine_fraction": counts.get("G", 0) / length,
        "charged_fraction": charged / length,
        "acidic_fraction": acidic / length,
        "basic_fraction": basic / length,
        "hydrophobic_fraction": hydrophobic / length,
        "polar_fraction": polar / length,
        "metal_ligating_fraction": metal_ligating / length,
    }


def infer_chunk_plan(sequence: str, query_id: str) -> list[dict[str, object]]:
    length = len(sequence)
    rows: list[dict[str, object]] = []
    if length <= 96:
        windows = [(1, length)]
    else:
        windows = []
        start = 1
        while start <= length:
            end = min(length, start + 95)
            windows.append((start, end))
            if end == length:
                break
            start += 64
    for index, (start, end) in enumerate(windows, start=1):
        chunk_sequence = sequence[start - 1 : end]
        features = sequence_features(chunk_sequence)
        chunk_type = "full_query_chunk" if len(windows) == 1 else "overlapping_query_chunk"
        if features["cysteine_count"] >= 2:
            chunk_type += ";disulfide_capable"
        if features["metal_ligating_fraction"] >= 0.12:
            chunk_type += ";metal_context_sensitive"
        rows.append(
            {
                "query_id": query_id,
                "chunk_id": f"{query_id}_{start}_{end}",
                "chunk_index": index,
                "chunk_start_1based": start,
                "chunk_end_1based": end,
                "chunk_length": end - start + 1,
                "chunk_sequence": chunk_sequence,
                "chunk_type": chunk_type,
                "selection_rule": "front_door_overlapping_local_explanation",
            }
        )
    return rows


def context_effects(sequence: str, preset: ContextPreset) -> tuple[dict[str, float], str]:
    features = sequence_features(sequence)
    effects: dict[str, float] = {
        "acidic_pressure": max(0.0, (7.0 - preset.pH) / 2.5) * (0.55 + features["charged_fraction"]),
        "high_ph_pressure": max(0.0, (preset.pH - 8.0) / 2.0) * (0.45 + features["basic_fraction"]),
        "disulfide_support": (1.0 if "oxid" in preset.redox_state else 0.25) * min(1.0, features["cysteine_count"] / 2.0),
        "metal_support": min(1.0, len(preset.metals) / 2.0) * min(1.0, features["metal_ligating_fraction"] * 8.0),
        "interface_support": (
            1.0
            if preset.partner_chain_assumption not in {"", "none"}
            else 0.0
        )
        * (0.35 + 0.65 * min(1.0, features["charged_fraction"] + features["hydrophobic_fraction"])),
        "membrane_support": (
            1.0 if preset.membrane_assumption not in {"", "none"} else 0.0
        )
        * min(1.0, features["hydrophobic_fraction"] * 2.5),
        "crowding_support": (
            0.2
            if preset.crowding in {"low"}
            else 0.55
            if preset.crowding in {"moderate"}
            else 0.85
            if preset.crowding in {"high", "protein_rich"}
            else 1.0
        ),
    }
    labels = [key for key, value in effects.items() if value >= 0.35]
    return effects, ";".join(labels) if labels else "baseline_soluble"


def context_compatibility_score(row: dict[str, object], preset: ContextPreset, sequence: str) -> tuple[float, str]:
    base = row_float(row.get("context_plausibility"), default=0.6)
    role = str(row.get("basin_role", "")).lower()
    basin = str(row.get("basin_id", ""))
    summary = str(row.get("representative_basin_summary", "")).lower()
    effects, labels = context_effects(sequence, preset)
    score = 0.52 * base

    if basin == "A":
        score += 0.16
    if basin == "B" or "alternate" in role:
        score += 0.08 + 0.11 * effects["acidic_pressure"] + 0.10 * effects["interface_support"]
    if basin == "C" or "intermediate" in role:
        score += 0.06 + 0.13 * effects["acidic_pressure"] + 0.10 * effects["metal_support"]
    if basin in {"D", "E"} or "tail" in role:
        score += 0.03 + 0.08 * effects["crowding_support"]
    if "beta" in summary:
        score += 0.08 * (effects["interface_support"] + effects["crowding_support"]) / 2.0
    if "alpha" in summary:
        score += 0.05 * (1.0 - min(1.0, effects["acidic_pressure"]))
    if "turn" in summary or "boundary" in summary:
        score += 0.10 * (effects["acidic_pressure"] + effects["metal_support"]) / 2.0

    score += 0.08 * effects["disulfide_support"]
    score += 0.07 * effects["metal_support"]
    score += 0.05 * effects["membrane_support"]
    return min(1.0, max(0.0, score)), labels


def accepted_status_score(status: str) -> float:
    if status == "accepted_clean":
        return 1.0
    if status == "accepted_but_needs_refinement":
        return 0.72
    if status == "rejected_clashing":
        return 0.15
    return 0.0


def peg_rank_score(row: dict[str, object], preset: ContextPreset, sequence: str) -> tuple[float, float, str]:
    context_score, effect_labels = context_compatibility_score(row, preset, sequence)
    basin_support = row_float(row.get("occupancy_estimate"), default=row_float(row.get("rank_score"), default=0.4))
    physical = row_float(row.get("physical_plausibility"), default=0.55)
    refinement = accepted_status_score(str(row.get("acceptance_status", row.get("final_acceptance_status", ""))))
    diversity = row_float(row.get("diversity_score"), default=0.0)
    retention = row_float(row.get("basin_identity_retention_score"), default=0.75)
    score = (
        0.30 * basin_support
        + 0.24 * context_score
        + 0.18 * physical
        + 0.16 * refinement
        + 0.07 * diversity
        + 0.05 * retention
    )
    return min(1.0, max(0.0, score)), context_score, effect_labels


def basin_priority(row: dict[str, object]) -> int:
    basin = str(row.get("basin_id", ""))
    return {"A": 0, "B": 1, "C": 2, "D": 3, "E": 4}.get(basin, 5)


def select_ranked_diverse(rows: list[dict[str, object]], num_candidates: int) -> list[dict[str, object]]:
    ordered = sorted(
        rows,
        key=lambda row: (
            basin_priority(row),
            row_int(row.get("ensemble_rank"), default=999),
            -row_float(row.get("peg_rank_score"), default=0.0),
        ),
    )
    selected: list[dict[str, object]] = []
    selected_ids: set[str] = set()
    by_basin: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in ordered:
        by_basin[str(row.get("basin_id", ""))].append(row)
    for basin in ("A", "B", "C", "D", "E"):
        if by_basin.get(basin) and len(selected) < num_candidates:
            row = by_basin[basin][0]
            selected.append(row)
            selected_ids.add(str(row.get("ensemble_id", "")))
    remaining = sorted(
        [row for row in rows if str(row.get("ensemble_id", "")) not in selected_ids],
        key=lambda row: (
            row_int(row.get("ensemble_rank"), default=999),
            -row_float(row.get("peg_rank_score"), default=0.0),
            basin_priority(row),
        ),
    )
    for row in remaining:
        if len(selected) >= num_candidates:
            break
        selected.append(row)
    return selected[:num_candidates]


def load_known_accepted_rows(paths: tuple[Path, ...], sequence: str) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    seen: set[str] = set()
    for path in paths:
        for row in read_csv(path):
            candidate_sequence = clean_sequence(row.get("input_sequence", ""))
            matched = candidate_sequence == sequence
            segment_start = 1
            segment_end = len(candidate_sequence)
            if not matched and candidate_sequence and candidate_sequence in sequence:
                matched = True
                segment_start = sequence.index(candidate_sequence) + 1
                segment_end = segment_start + len(candidate_sequence) - 1
            elif not matched and sequence and sequence in candidate_sequence:
                matched = True
                segment_start = 1
                segment_end = len(sequence)
            if not matched:
                continue
            ensemble_id = row.get("ensemble_id", "")
            if ensemble_id in seen:
                continue
            if not Path(row.get("accepted_geometry_npz", "")).exists():
                continue
            enriched = dict(row)
            enriched["source_accepted_table"] = str(path)
            enriched["matched_input_scope"] = "exact_sequence" if candidate_sequence == sequence else "matched_subsequence_or_domain"
            enriched["matched_segment_start_1based"] = str(segment_start)
            enriched["matched_segment_end_1based"] = str(segment_end)
            rows.append(enriched)
            seen.add(ensemble_id)
    return rows


def load_known_acceptance_rows(accepted_rows: list[dict[str, str]]) -> list[dict[str, str]]:
    source_tables = sorted({Path(row.get("source_accepted_table", "")).parent for row in accepted_rows if row.get("source_accepted_table")})
    chunk_ids = {row.get("chunk_id", "") for row in accepted_rows}
    rows: list[dict[str, str]] = []
    for source_dir in source_tables:
        for row in read_csv(source_dir / "ensemble_acceptance.csv"):
            if row.get("chunk_id", "") in chunk_ids:
                rows.append(row)
    return rows


def copy_structure_pair(row: dict[str, object], out_dir: Path, rank: int) -> tuple[str, str]:
    source_pdb = Path(str(row.get("accepted_pdb_path") or row.get("pdb_path", "")))
    source_npz = Path(str(row.get("accepted_geometry_npz") or row.get("geometry_npz", "")))
    stem = f"rank_{rank:02d}_basin_{safe_id(str(row.get('basin_id', 'X')))}"
    structure_dir = out_dir / "structures"
    structure_dir.mkdir(parents=True, exist_ok=True)
    target_pdb = structure_dir / f"{stem}.pdb"
    target_npz = structure_dir / f"{stem}.npz"
    if source_pdb.exists():
        shutil.copy2(source_pdb, target_pdb)
    if source_npz.exists():
        shutil.copy2(source_npz, target_npz)
    return str(target_pdb), str(target_npz)


def pairwise_diversity(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    coords: dict[str, np.ndarray] = {}
    for row in rows:
        npz_path = row.get("output_npz_path") or row.get("accepted_geometry_npz") or row.get("geometry_npz")
        if npz_path and Path(str(npz_path)).exists():
            _, row_coords, _, _ = load_npz_structure(npz_path)
            coords[str(row["peg_rank"])] = row_coords
    diversity: list[dict[str, object]] = []
    for i, left in enumerate(rows):
        for right in rows[i + 1 :]:
            left_key = str(left["peg_rank"])
            right_key = str(right["peg_rank"])
            if left_key not in coords or right_key not in coords:
                continue
            rmsd = ca_rmsd(coords[left_key], coords[right_key])
            contact = contact_similarity(coords[left_key], coords[right_key])
            length = min(coords[left_key].shape[0], coords[right_key].shape[0])
            denominator = max(1.0, 1.24 * (length - 15) ** (1.0 / 3.0) - 1.8 if length > 15 else 1.0)
            diversity.append(
                {
                    "rank_a": left["peg_rank"],
                    "rank_b": right["peg_rank"],
                    "basin_a": left.get("basin_id", ""),
                    "basin_b": right.get("basin_id", ""),
                    "ca_rmsd": rmsd,
                    "contact_map_similarity": contact,
                    "tm_score_approx": 1.0 / (1.0 + rmsd / denominator),
                }
            )
    return diversity


def fallback_basin_template_rows(
    *,
    sequence: str,
    query_id: str,
    preset: ContextPreset,
    candidate_count: int,
) -> list[dict[str, object]]:
    basin_specs = [
        ("A", "dominant_or_start_state", "default residue-dependent alpha/turn prior", 0.72, 0.0, 0.86),
        ("B", "alternate_beta_enriched_state", "beta-enriched alternate torsion basin", 0.52, 0.75, 0.72),
        ("C", "partial_shift_intermediate", "mixed alpha/beta context-sensitive intermediate", 0.40, 0.55, 0.66),
        ("D", "weak_or_unstable_tail_state", "loop-boundary and turn-rich tail basin", 0.24, 0.90, 0.48),
        ("E", "chemistry_context_shifted_state", "metal/disulfide/membrane-biased chemistry basin", 0.20, 0.80, 0.45),
    ]
    requested = max(1, min(len(basin_specs), candidate_count))
    rows: list[dict[str, object]] = []
    for rank, (basin_id, role, summary, occupancy, diversity, physical) in enumerate(basin_specs[:requested], start=1):
        context_score, labels = context_compatibility_score(
            {
                "context_plausibility": 0.65,
                "basin_id": basin_id,
                "basin_role": role,
                "representative_basin_summary": summary,
            },
            preset,
            sequence,
        )
        rows.append(
            {
                "protein": query_id,
                "chunk_id": query_id,
                "accession": "",
                "input_sequence": sequence,
                "context_imprint": preset.preset_id,
                "context_effect_labels": labels,
                "ensemble_rank": rank,
                "basin_id": basin_id,
                "basin_role": role,
                "representative_state": f"{preset.preset_id}_{basin_id}",
                "representative_chunk": "",
                "representative_basin_summary": summary,
                "occupancy_estimate": occupancy,
                "diversity_score": diversity,
                "context_plausibility": context_score,
                "physical_plausibility": physical,
                "rank_score": 0.45 * occupancy + 0.30 * context_score + 0.25 * physical,
                "candidate_backbone_status": "front_door_heuristic_torsion_basin",
                "next_sampler": "torsion_path_backbone_sampler",
            }
        )
    return rows


def choose_fallback_basin_rows(
    *,
    sequence: str,
    query_id: str,
    preset: ContextPreset,
    candidate_count: int,
    fallback_mode: str,
    model_path: Path,
    learned_confidence_threshold: float,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    heuristic_rows = fallback_basin_template_rows(sequence=sequence, query_id=query_id, preset=preset, candidate_count=max(5, candidate_count))
    if fallback_mode == "heuristic":
        return heuristic_rows[:candidate_count], {
            "fallback_mode_requested": fallback_mode,
            "fallback_mode_used": "heuristic_fallback",
            "learned_model_path": str(model_path),
            "learned_model_available": model_path.exists(),
            "learned_confidence": "",
        }

    if not model_path.exists():
        return heuristic_rows[:candidate_count], {
            "fallback_mode_requested": fallback_mode,
            "fallback_mode_used": "heuristic_fallback_model_missing",
            "learned_model_path": str(model_path),
            "learned_model_available": False,
            "learned_confidence": "",
        }

    model = load_model(model_path)
    learned_rows, learned_metadata = score_candidate_rows(
        sequence=sequence,
        preset=preset,
        candidate_rows=heuristic_rows,
        model=model,
    )
    confidence = row_float(learned_metadata.get("learned_confidence"), default=0.0)
    confident = confidence >= learned_confidence_threshold
    if confident:
        return learned_rows[:candidate_count], {
            **learned_metadata,
            "fallback_mode_requested": fallback_mode,
            "fallback_mode_used": "learned_fallback",
            "learned_model_path": str(model_path),
            "learned_model_available": True,
            "learned_uncertainty_action": "none",
        }
    if fallback_mode == "learned":
        widened = learned_rows[: max(candidate_count, min(5, len(learned_rows)))]
        return widened, {
            **learned_metadata,
            "fallback_mode_requested": fallback_mode,
            "fallback_mode_used": "learned_fallback_uncertain_widened",
            "learned_model_path": str(model_path),
            "learned_model_available": True,
            "learned_uncertainty_action": "widen_candidate_set",
        }
    return heuristic_rows[:candidate_count], {
        **learned_metadata,
        "fallback_mode_requested": fallback_mode,
        "fallback_mode_used": "heuristic_fallback_low_confidence",
        "learned_model_path": str(model_path),
        "learned_model_available": True,
        "learned_uncertainty_action": "heuristic_fallback",
    }


def make_basin_torsions(sequence: str, basin_id: str, preset: ContextPreset) -> tuple[np.ndarray, np.ndarray]:
    angles, mask = default_torsions_for_sequence(sequence)
    effects, _ = context_effects(sequence, preset)
    length = len(sequence)
    if basin_id == "A":
        return angles, mask

    if basin_id == "B":
        for index, aa in enumerate(sequence):
            if aa == "P":
                phi, psi = math.radians(-65.0), math.radians(145.0)
            elif aa == "G":
                phi, psi = math.radians(-80.0), math.radians(20.0)
            else:
                phi, psi = math.radians(-125.0), math.radians(135.0)
            angles[index] = [phi, psi, math.pi]
    elif basin_id == "C":
        block = 12 if effects["acidic_pressure"] < 0.35 else 8
        for index, aa in enumerate(sequence):
            in_beta_block = (index // block) % 2 == 1
            if in_beta_block:
                angles[index] = [math.radians(-120.0), math.radians(125.0), math.pi]
            elif aa in "GPDESTH" and effects["acidic_pressure"] >= 0.25:
                angles[index] = [math.radians(-75.0), math.radians(25.0), math.pi]
            else:
                angles[index] = [math.radians(-62.0), math.radians(-42.0), math.pi]
    elif basin_id == "D":
        for index, aa in enumerate(sequence):
            if aa in "GPNDSTCH" or index % 9 in {0, 1}:
                angles[index] = [math.radians(-80.0), math.radians(30.0), math.pi]
            elif index % 9 in {5, 6, 7}:
                angles[index] = [math.radians(-130.0), math.radians(140.0), math.pi]
            else:
                angles[index] = [math.radians(-60.0), math.radians(-40.0), math.pi]
    else:
        for index, aa in enumerate(sequence):
            if aa in "CHDE" and effects["metal_support"] >= 0.2:
                angles[index] = [math.radians(-90.0), math.radians(5.0), math.pi]
            elif aa in "AILMFWVY" and effects["membrane_support"] >= 0.2:
                angles[index] = [math.radians(-65.0), math.radians(-35.0), math.pi]
            else:
                angles[index] = [math.radians(-110.0), math.radians(120.0), math.pi]

    if length:
        angles[0, 0] = np.nan
        angles[-1, 1:] = np.nan
        mask = ~np.isnan(angles)
    return angles.astype(np.float32), mask


def build_heuristic_sampler_dir(
    *,
    sequence: str,
    query_id: str,
    preset: ContextPreset,
    out_dir: Path,
    candidate_count: int,
    basin_rows: list[dict[str, object]] | None = None,
) -> Path:
    sampler_dir = out_dir / "raw_sampler"
    state_pair = f"{query_id}_{preset.preset_id}_dominant->context_shifted"
    structure_dir = sampler_dir / "ensemble_structures" / query_id / safe_id(state_pair)
    structure_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, object]] = []
    validations: list[dict[str, object]] = []
    candidate_rows = basin_rows or fallback_basin_template_rows(sequence=sequence, query_id=query_id, preset=preset, candidate_count=candidate_count)
    requested = max(1, min(len(candidate_rows), candidate_count))
    for rank, candidate_row in enumerate(candidate_rows[:requested], start=1):
        basin_id = str(candidate_row.get("basin_id", "A"))
        torsions, mask = make_basin_torsions(sequence, basin_id, preset)
        coords = reconstruct_backbone_from_torsions(torsions)
        validation = validate_geometry(sequence, coords, torsions)
        ensemble_id = f"{query_id}__{safe_id(state_pair)}__basin_{basin_id}"
        pdb_path = structure_dir / f"basin_{rank}_{basin_id}.pdb"
        npz_path = structure_dir / f"basin_{rank}_{basin_id}.npz"
        metadata = {
            "front_door_query_id": query_id,
            "context_imprint": preset.to_imprint(),
            "basin_id": basin_id,
            "note": f"{candidate_row.get('candidate_backbone_status', 'front_door_torsion_basin')} fallback; no MD/OpenMM.",
        }
        write_pdb(sequence, coords, pdb_path, model_name=ensemble_id)
        write_npz_record(sequence, coords, torsions, mask, npz_path, metadata)
        row = {
            **candidate_row,
            "ensemble_id": ensemble_id,
            "protein": query_id,
            "chunk_id": query_id,
            "accession": "",
            "input_sequence": sequence,
            "context_imprint": preset.preset_id,
            "state_pair": state_pair,
            "ensemble_rank": rank,
            "basin_id": basin_id,
            "pdb_path": str(pdb_path),
            "geometry_npz": str(npz_path),
            "torsion_source": "front_door_learned_context_ranker"
            if "learned" in str(candidate_row.get("candidate_backbone_status", ""))
            else "front_door_context_heuristic",
            "reconstruction_mode": "ideal_internal_coordinates",
        }
        rows.append(row)
        validations.append(
            {
                "ensemble_id": ensemble_id,
                "protein": query_id,
                "chunk_id": query_id,
                "state_pair": state_pair,
                "basin_id": basin_id,
                **validation,
            }
        )

    write_csv(sampler_dir / "generated_structures.csv", rows)
    write_csv(sampler_dir / "geometry_validation.csv", validations)
    return sampler_dir


def build_learned_latent_sampler_dir(
    *,
    sequence: str,
    query_id: str,
    preset: ContextPreset,
    out_dir: Path,
    candidate_count: int,
    model_path: Path,
    device: str = "auto",
) -> Path:
    """Materialize sampled learned torsion paths in the existing sampler contract."""

    sampler_dir = out_dir / "raw_sampler"
    state_pair = f"{query_id}_{preset.preset_id}_learned_latent_ensemble"
    structure_dir = sampler_dir / "ensemble_structures" / query_id / safe_id(state_pair)
    structure_dir.mkdir(parents=True, exist_ok=True)
    samples = sample_latent_torsion_ensemble(
        model_path=model_path,
        sequence=sequence,
        context=context_vector_from_preset(preset, sequence),
        num_candidates=max(candidate_count, 1),
        device=device,
    )
    rows: list[dict[str, object]] = []
    validations: list[dict[str, object]] = []
    for sample in samples:
        rank = int(sample["rank"])
        basin_id = str(sample["latent_basin_id"])
        torsions = np.asarray(sample["torsion_angles"], dtype=np.float32)
        mask = np.asarray(sample["torsion_mask"], dtype=bool)
        coords = reconstruct_backbone_from_torsions(torsions)
        validation = validate_geometry(sequence, coords, torsions)
        ensemble_id = f"{query_id}__{safe_id(state_pair)}__{basin_id}__sample_{rank:02d}"
        pdb_path = structure_dir / f"sample_{rank:02d}_{basin_id}.pdb"
        npz_path = structure_dir / f"sample_{rank:02d}_{basin_id}.npz"
        write_pdb(sequence, coords, pdb_path, model_name=ensemble_id)
        write_npz_record(
            sequence,
            coords,
            torsions,
            mask,
            npz_path,
            {
                "front_door_query_id": query_id,
                "context_imprint": preset.to_imprint(),
                "latent_basin_id": basin_id,
                "latent_probability": sample["latent_probability"],
                "uncertainty": sample["uncertainty"],
                "generator": "peg_1_0_learned_latent_torsion",
            },
        )
        rows.append(
            {
                "ensemble_id": ensemble_id,
                "protein": query_id,
                "chunk_id": query_id,
                "accession": "",
                "input_sequence": sequence,
                "context_imprint": preset.preset_id,
                "state_pair": state_pair,
                "ensemble_rank": rank,
                "basin_id": basin_id,
                "basin_role": "learned_latent_basin",
                "occupancy_estimate": sample["latent_probability"],
                "latent_probability": sample["latent_probability"],
                "uncertainty": sample["uncertainty"],
                "diversity_score": 1.0 - float(sample["latent_probability"]),
                "context_plausibility": 0.5,
                "physical_plausibility": 0.5,
                "candidate_backbone_status": "learned_latent_torsion_distribution",
                "torsion_source": "peg_1_0_learned_latent_torsion",
                "reconstruction_mode": "ideal_internal_coordinates",
                "pdb_path": str(pdb_path),
                "geometry_npz": str(npz_path),
            }
        )
        validations.append({"ensemble_id": ensemble_id, "protein": query_id, "chunk_id": query_id, "state_pair": state_pair, "basin_id": basin_id, **validation})
    write_csv(sampler_dir / "generated_structures.csv", rows)
    write_csv(sampler_dir / "geometry_validation.csv", validations)
    return sampler_dir


def rank_and_export(
    *,
    rows: list[dict[str, object]],
    sequence: str,
    preset: ContextPreset,
    out_dir: Path,
    num_candidates: int,
    refinement_strictness: str,
) -> list[dict[str, object]]:
    eligible: list[dict[str, object]] = []
    for row in rows:
        status = str(row.get("acceptance_status", row.get("final_acceptance_status", "")))
        if refinement_strictness == "strict" and status != "accepted_clean":
            continue
        if refinement_strictness in {"standard", "lenient"} and status not in ACCEPTED_STATUSES:
            continue
        ranked = dict(row)
        score, context_score, effect_labels = peg_rank_score(ranked, preset, sequence)
        ranked["peg_rank_score"] = score
        ranked["context_compatibility_score"] = context_score
        ranked["context_effect_labels"] = effect_labels
        eligible.append(ranked)

    selected = select_ranked_diverse(eligible, num_candidates)
    exported: list[dict[str, object]] = []
    for rank, row in enumerate(selected, start=1):
        pdb_path, npz_path = copy_structure_pair(row, out_dir, rank)
        exported_row = {
            **row,
            "peg_rank": rank,
            "output_pdb_path": pdb_path,
            "output_npz_path": npz_path,
        }
        exported.append(exported_row)
    write_csv(out_dir / "ranked_ensemble.csv", exported)
    write_csv(out_dir / "ensemble_diversity.csv", pairwise_diversity(exported))
    return exported


def run_peg_inference(
    *,
    sequence: str,
    out_dir: Path,
    context_preset: ContextPreset,
    num_candidates: int = 6,
    refinement_strictness: str = "standard",
    known_accepted_tables: tuple[Path, ...] = KNOWN_ACCEPTED_TABLES,
    force_heuristic: bool = False,
    fallback_mode: str = "auto",
    model_path: Path = DEFAULT_MODEL_PATH,
    learned_confidence_threshold: float = DEFAULT_LEARNED_CONFIDENCE_THRESHOLD,
    report_occupancy: bool = False,
    occupancy_contexts: tuple[str, ...] = DEFAULT_OCCUPANCY_CONTEXTS,
    occupancy_model_path: Path = DEFAULT_OCCUPANCY_MODEL,
    occupancy_mode: str = "auto",
    max_plot_groups: int = 8,
    generator_mode: str = "auto",
    latent_torsion_model_path: Path = DEFAULT_LATENT_TORSION_MODEL,
    latent_device: str = "auto",
) -> dict[str, object]:
    sequence = clean_sequence(sequence)
    if not sequence:
        raise ValueError("PEG inference requires a non-empty sequence")
    out_dir.mkdir(parents=True, exist_ok=True)
    query_id = query_id_for_sequence(sequence)
    write_context_imprint(out_dir / "context_imprint.json", context_preset)
    chunk_plan = infer_chunk_plan(sequence, query_id)
    write_csv(out_dir / "chunk_plan.csv", chunk_plan)

    if generator_mode not in {"auto", "latent", "template", "reference"}:
        raise ValueError("generator_mode must be one of: auto, latent, template, reference")
    mode = "known_case_match"
    accepted_rows: list[dict[str, object]] = []
    acceptance_rows: list[dict[str, object]] = []
    if force_heuristic:
        fallback_mode = "heuristic"
        generator_mode = "template"
    if fallback_mode not in {"auto", "heuristic", "learned"}:
        raise ValueError("fallback_mode must be one of: auto, heuristic, learned")
    use_latent = generator_mode == "latent" or (generator_mode == "auto" and latent_torsion_model_path.exists())
    if use_latent and not latent_torsion_model_path.exists():
        raise FileNotFoundError(
            f"Requested learned PEG 1.0 generator but no checkpoint exists at {latent_torsion_model_path}. "
            "Build the coordinate corpus and run scripts/train_latent_torsion_ensemble.py --train first."
        )
    if not force_heuristic and not use_latent and generator_mode != "template":
        accepted_rows = [dict(row) for row in load_known_accepted_rows(known_accepted_tables, sequence)]
        acceptance_rows = [dict(row) for row in load_known_acceptance_rows([dict(row) for row in accepted_rows])]

    fallback_metadata: dict[str, object] = {}
    if use_latent:
        mode = "front_door_learned_latent_torsion"
        sampler_dir = build_learned_latent_sampler_dir(
            sequence=sequence,
            query_id=query_id,
            preset=context_preset,
            out_dir=out_dir,
            candidate_count=max(num_candidates + 2, 5),
            model_path=latent_torsion_model_path,
            device=latent_device,
        )
        refinement_dir = out_dir / "physics_refinement"
        refine_sampler_outputs(sampler_dir=sampler_dir, out_dir=refinement_dir, max_plot_groups=max_plot_groups)
        accepted_rows = [dict(row) for row in read_csv(refinement_dir / "accepted_ensemble.csv")]
        acceptance_rows = [dict(row) for row in read_csv(refinement_dir / "ensemble_acceptance.csv")]
        write_csv(out_dir / "basin_candidates.csv", [dict(row) for row in read_csv(sampler_dir / "generated_structures.csv")])
    elif not accepted_rows:
        raw_candidate_count = max(num_candidates + 2, 5)
        basin_rows, fallback_metadata = choose_fallback_basin_rows(
            sequence=sequence,
            query_id=query_id,
            preset=context_preset,
            candidate_count=raw_candidate_count,
            fallback_mode=fallback_mode,
            model_path=model_path,
            learned_confidence_threshold=learned_confidence_threshold,
        )
        mode = f"front_door_{fallback_metadata.get('fallback_mode_used', 'heuristic_fallback')}"
        sampler_dir = build_heuristic_sampler_dir(
            sequence=sequence,
            query_id=query_id,
            preset=context_preset,
            out_dir=out_dir,
            candidate_count=len(basin_rows),
            basin_rows=basin_rows,
        )
        refinement_dir = out_dir / "physics_refinement"
        refine_sampler_outputs(sampler_dir=sampler_dir, out_dir=refinement_dir, max_plot_groups=max_plot_groups)
        accepted_rows = [dict(row) for row in read_csv(refinement_dir / "accepted_ensemble.csv")]
        acceptance_rows = [dict(row) for row in read_csv(refinement_dir / "ensemble_acceptance.csv")]
        if (sampler_dir / "generated_structures.csv").exists():
            write_csv(out_dir / "basin_candidates.csv", [dict(row) for row in read_csv(sampler_dir / "generated_structures.csv")])
    else:
        write_csv(out_dir / "basin_candidates.csv", accepted_rows)

    write_csv(out_dir / "accepted_vs_rejected.csv", acceptance_rows)
    ranked = rank_and_export(
        rows=accepted_rows,
        sequence=sequence,
        preset=context_preset,
        out_dir=out_dir,
        num_candidates=num_candidates,
        refinement_strictness=refinement_strictness,
    )
    occupancy_metadata: dict[str, object] = {}
    if report_occupancy:
        occupancy_metadata = write_occupancy_report(
            sequence=sequence,
            out_dir=out_dir / "occupancy",
            context_ids=occupancy_contexts,
            model_path=occupancy_model_path,
            occupancy_mode=occupancy_mode,
        )

    metadata = {
        "query_id": query_id,
        "sequence_length": len(sequence),
        "context_preset": context_preset.preset_id,
        "context_imprint": context_preset.to_imprint(),
        "mode": mode,
        "requested_candidates": num_candidates,
        "ranked_structure_count": len(ranked),
        "accepted_source_count": len(accepted_rows),
        "acceptance_row_count": len(acceptance_rows),
        "refinement_strictness": refinement_strictness,
        "fallback_mode_requested": fallback_mode,
        "generator_mode_requested": generator_mode,
        "latent_torsion_model_path": str(latent_torsion_model_path),
        "latent_torsion_model_available": latent_torsion_model_path.exists(),
        "fallback_metadata": fallback_metadata,
        "occupancy_report_enabled": report_occupancy,
        "occupancy_report": occupancy_metadata,
        "note": "PEG front-door prototype: sequence/context to ranked accepted backbone ensemble. No MSA, AF/ESMFold, MD, or OpenMM.",
    }
    (out_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")
    return metadata


def run_context_demo(
    *,
    sequence: str,
    contexts: tuple[ContextPreset, ...],
    out_dir: Path,
    num_candidates: int = 6,
    refinement_strictness: str = "standard",
    force_heuristic: bool = False,
    fallback_mode: str = "auto",
    model_path: Path = DEFAULT_MODEL_PATH,
    learned_confidence_threshold: float = DEFAULT_LEARNED_CONFIDENCE_THRESHOLD,
    report_occupancy: bool = False,
    occupancy_contexts: tuple[str, ...] = DEFAULT_OCCUPANCY_CONTEXTS,
    occupancy_model_path: Path = DEFAULT_OCCUPANCY_MODEL,
    occupancy_mode: str = "auto",
    generator_mode: str = "auto",
    latent_torsion_model_path: Path = DEFAULT_LATENT_TORSION_MODEL,
    latent_device: str = "auto",
) -> dict[str, object]:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []
    for preset in contexts:
        context_dir = out_dir / safe_id(preset.preset_id)
        metadata = run_peg_inference(
            sequence=sequence,
            out_dir=context_dir,
            context_preset=preset,
            num_candidates=num_candidates,
            refinement_strictness=refinement_strictness,
            force_heuristic=force_heuristic,
            fallback_mode=fallback_mode,
            model_path=model_path,
            learned_confidence_threshold=learned_confidence_threshold,
            report_occupancy=report_occupancy,
            occupancy_contexts=occupancy_contexts,
            occupancy_model_path=occupancy_model_path,
            occupancy_mode=occupancy_mode,
            generator_mode=generator_mode,
            latent_torsion_model_path=latent_torsion_model_path,
            latent_device=latent_device,
        )
        ranked = read_csv(context_dir / "ranked_ensemble.csv")
        top = ranked[0] if ranked else {}
        rows.append(
            {
                "context_preset": preset.preset_id,
                "mode": metadata["mode"],
                "ranked_structure_count": metadata["ranked_structure_count"],
                "top_basin": top.get("basin_id", ""),
                "top_score": top.get("peg_rank_score", ""),
                "top_context_compatibility": top.get("context_compatibility_score", ""),
                "top_pdb": top.get("output_pdb_path", ""),
            }
        )
    write_csv(out_dir / "demo_summary.csv", rows)
    metadata = {
        "context_count": len(contexts),
        "sequence_length": len(clean_sequence(sequence)),
        "demo_summary": str(out_dir / "demo_summary.csv"),
    }
    (out_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")
    return metadata


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="PEG front-door sequence-to-ranked-ensemble inference prototype.")
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument("--sequence", type=str)
    input_group.add_argument("--fasta", type=Path)
    parser.add_argument("--out-dir", type=Path, default=Path("data/peg_frontdoor_demo"))
    parser.add_argument("--context-preset", type=str, default="default_cellular")
    parser.add_argument("--demo-contexts", type=str, default="")
    parser.add_argument("--num-candidates", type=int, default=6)
    parser.add_argument("--refinement-strictness", choices=("strict", "standard", "lenient"), default="standard")
    parser.add_argument("--pH", type=float, default=None)
    parser.add_argument("--ionic-strength-mM", type=float, default=None)
    parser.add_argument("--redox", type=str, default=None)
    parser.add_argument("--ions", type=str, default=None)
    parser.add_argument("--metals", type=str, default=None)
    parser.add_argument("--ligands", type=str, default=None)
    parser.add_argument("--crowding", type=str, default=None)
    parser.add_argument("--partner-chain-assumption", type=str, default=None)
    parser.add_argument("--membrane-assumption", type=str, default=None)
    parser.add_argument("--fallback-mode", choices=("auto", "heuristic", "learned"), default="auto")
    parser.add_argument("--generator-mode", choices=("auto", "latent", "template", "reference"), default="auto")
    parser.add_argument("--latent-torsion-model", type=Path, default=DEFAULT_LATENT_TORSION_MODEL)
    parser.add_argument("--latent-device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--basin-selector-model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--learned-confidence-threshold", type=float, default=DEFAULT_LEARNED_CONFIDENCE_THRESHOLD)
    parser.add_argument("--report-occupancy", action="store_true")
    parser.add_argument("--occupancy-contexts", type=str, default=",".join(DEFAULT_OCCUPANCY_CONTEXTS))
    parser.add_argument("--occupancy-mode", choices=("auto", "model"), default="auto")
    parser.add_argument("--occupancy-model", type=Path, default=DEFAULT_OCCUPANCY_MODEL)
    parser.add_argument("--force-heuristic", action="store_true")
    parser.add_argument("--max-plot-groups", type=int, default=8)
    return parser


def preset_from_args(args: argparse.Namespace, preset_id: str) -> ContextPreset:
    return build_context_imprint(
        preset_id,
        pH=args.pH,
        ionic_strength_mM=args.ionic_strength_mM,
        redox_state=args.redox,
        ions=None if args.ions is None else split_csv(args.ions),
        metals=None if args.metals is None else split_csv(args.metals),
        ligands=None if args.ligands is None else split_csv(args.ligands),
        crowding=args.crowding,
        partner_chain_assumption=args.partner_chain_assumption,
        membrane_assumption=args.membrane_assumption,
    )


def parse_context_ids(value: str) -> tuple[str, ...]:
    return tuple(part.strip() for part in str(value or "").split(",") if part.strip()) or DEFAULT_OCCUPANCY_CONTEXTS


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    sequence = read_sequence(sequence=args.sequence, fasta=args.fasta)
    if args.demo_contexts:
        contexts = tuple(preset_from_args(args, preset_id.strip()) for preset_id in args.demo_contexts.split(",") if preset_id.strip())
        metadata = run_context_demo(
            sequence=sequence,
            contexts=contexts,
            out_dir=args.out_dir,
            num_candidates=args.num_candidates,
            refinement_strictness=args.refinement_strictness,
            force_heuristic=args.force_heuristic,
            fallback_mode=args.fallback_mode,
            model_path=args.basin_selector_model,
            learned_confidence_threshold=args.learned_confidence_threshold,
            report_occupancy=args.report_occupancy,
            occupancy_contexts=parse_context_ids(args.occupancy_contexts),
            occupancy_model_path=args.occupancy_model,
            occupancy_mode=args.occupancy_mode,
            generator_mode=args.generator_mode,
            latent_torsion_model_path=args.latent_torsion_model,
            latent_device=args.latent_device,
        )
        print(f"Done: {metadata['context_count']} context demo runs. Output: {args.out_dir}")
        return 0

    preset = preset_from_args(args, args.context_preset)
    metadata = run_peg_inference(
        sequence=sequence,
        out_dir=args.out_dir,
        context_preset=preset,
        num_candidates=args.num_candidates,
        refinement_strictness=args.refinement_strictness,
        force_heuristic=args.force_heuristic,
        fallback_mode=args.fallback_mode,
        model_path=args.basin_selector_model,
        learned_confidence_threshold=args.learned_confidence_threshold,
        report_occupancy=args.report_occupancy,
        occupancy_contexts=parse_context_ids(args.occupancy_contexts),
        occupancy_model_path=args.occupancy_model,
        occupancy_mode=args.occupancy_mode,
        generator_mode=args.generator_mode,
        latent_torsion_model_path=args.latent_torsion_model,
        latent_device=args.latent_device,
        max_plot_groups=args.max_plot_groups,
    )
    print(
        f"Done: {metadata['ranked_structure_count']} ranked structures "
        f"for {metadata['context_preset']}. Output: {args.out_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
