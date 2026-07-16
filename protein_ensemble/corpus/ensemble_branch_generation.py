from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


DEFAULT_PREDICTOR_DIR = Path("data/peg_sequence_shard_state_predictor_residue_exact")
DEFAULT_LANGUAGE_ATLAS_DIR = Path("data/peg_protein_language_atlas")
DEFAULT_TRANSITION_ANCHOR_DIR = Path("data/peg_transition_anchor_atlas")
DEFAULT_OUT_DIR = Path("data/peg_ensemble_branch_generation")

BASIN_LABELS = ("A", "B", "C", "D", "E")
TOPOLOGY_LABELS = ("basin-like", "bridge-like", "branch-like", "ambiguous")
TARGET_PROTEINS = ("XCL1", "XRCC1", "SNCA", "BAX", "SNAP25")


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = []
        for row in rows:
            for key in row:
                if key not in fieldnames:
                    fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fieldnames})


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def read_jsonl(path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
            if limit and len(rows) >= limit:
                break
    return rows


def row_float(row: dict[str, Any], key: str, default: float = 0.0) -> float:
    try:
        value = float(row.get(key, default))
    except (TypeError, ValueError):
        return default
    if math.isnan(value) or math.isinf(value):
        return default
    return value


def row_int(row: dict[str, Any], key: str, default: int = 0) -> int:
    try:
        return int(float(row.get(key, default)))
    except (TypeError, ValueError):
        return default


def normalize(values: list[float]) -> list[float]:
    total = sum(max(0.0, value) for value in values)
    if total <= 0.0:
        if not values:
            return []
        return [1.0 / len(values)] * len(values)
    return [max(0.0, value) / total for value in values]


def entropy(values: list[float]) -> float:
    probs = normalize(values)
    if not probs:
        return 0.0
    return -sum(value * math.log(value + 1e-12) for value in probs)


def normalized_entropy(values: list[float]) -> float:
    if len(values) <= 1:
        return 0.0
    return entropy(values) / math.log(len(values))


def clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def fmt(value: float, digits: int = 6) -> str:
    return f"{value:.{digits}f}"


def split_tokens(text: object) -> list[str]:
    return [token for token in str(text or "").replace(";", " ").split() if token]


def token_probability_map(items: list[dict[str, Any]]) -> dict[str, float]:
    out: dict[str, float] = {}
    for item in items:
        label = str(item.get("label", ""))
        if label:
            out[label] = max(out.get(label, 0.0), row_float(item, "probability"))
    return out


def load_token_topology(path: Path) -> dict[str, dict[str, str]]:
    rows = read_csv(path)
    return {row.get("token", ""): row for row in rows if row.get("token")}


def load_benchmark_rows(path: Path) -> dict[str, dict[str, str]]:
    rows = read_csv(path)
    return {row.get("example_id", ""): row for row in rows if row.get("example_id")}


def load_anchor_rows(path: Path) -> dict[str, list[dict[str, str]]]:
    rows = read_csv(path)
    by_protein: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        protein = row.get("protein_id") or row.get("protein") or row.get("benchmark_protein")
        if protein:
            by_protein[protein].append(row)
    return by_protein


def state_occupancy(prediction: dict[str, Any]) -> dict[str, float]:
    raw = prediction.get("state_occupancy", {})
    if isinstance(raw, dict):
        values = [float(raw.get(label, 0.0) or 0.0) for label in BASIN_LABELS]
    else:
        values = [0.0] * len(BASIN_LABELS)
    probs = normalize(values)
    return {label: probs[index] for index, label in enumerate(BASIN_LABELS)}


def topology_probs(prediction: dict[str, Any]) -> dict[str, float]:
    raw = prediction.get("grammar_fused_topology_class_probabilities") or prediction.get("topology_class_probabilities") or {}
    if not isinstance(raw, dict):
        raw = {}
    values = normalize([float(raw.get(label, 0.0) or 0.0) for label in TOPOLOGY_LABELS])
    return {label: values[index] for index, label in enumerate(TOPOLOGY_LABELS)}


def top_label(probabilities: dict[str, float]) -> str:
    if not probabilities:
        return ""
    return max(probabilities.items(), key=lambda item: item[1])[0]


def token_state_class(token: str, token_topology: dict[str, dict[str, str]]) -> str:
    row = token_topology.get(token, {})
    state_role = str(row.get("state_role", "")).lower()
    topology = str(row.get("topology_class", "")).lower()
    if "branch" in state_role or "branch" in topology or "branched" in topology:
        return "branch_state"
    if "bridge" in state_role or "bridge" in topology:
        return "bridge_state"
    if "transient" in state_role or "transient" in topology:
        return "transient_state"
    if "hub" in topology:
        return "hub_supported_state"
    return "basin_state"


def token_branch_weight(token: str, token_topology: dict[str, dict[str, str]]) -> float:
    state_class = token_state_class(token, token_topology)
    if state_class == "branch_state":
        return 1.0
    if state_class == "bridge_state":
        return 0.75
    if state_class == "transient_state":
        return 0.60
    if state_class == "hub_supported_state":
        return 0.35
    return 0.0


def context_text(prediction: dict[str, Any], benchmark_by_id: dict[str, dict[str, str]]) -> str:
    row = benchmark_by_id.get(str(prediction.get("example_id", "")), {})
    parts = [
        prediction.get("context_id", ""),
        row.get("context_category", ""),
        row.get("context_fingerprint", ""),
        row.get("context_vector", ""),
        prediction.get("state_pair", ""),
    ]
    return " ".join(str(part) for part in parts if part)


def infer_biological_context_flags(text: str) -> dict[str, bool]:
    lower = text.lower()
    return {
        "interface_context": any(token in lower for token in ("interface", "assembly", "chain", "complex")),
        "metal_context": any(token in lower for token in ("metal", "zinc", " zn", "mg", "ca", "ion")),
        "ligand_context": any(token in lower for token in ("ligand", "holo", "hetero", "substrate")),
        "redox_context": any(token in lower for token in ("redox", "oxid", "disulfide", "cys")),
        "acidic_or_ph_context": any(token in lower for token in ("acid", "endosomal", "lysosomal", "high_ph", "ph")),
        "antibody_context": "antibody" in lower or "antigen" in lower,
        "membrane_context": "membrane" in lower,
    }


def generate_state_candidates(
    prediction: dict[str, Any],
    token_topology: dict[str, dict[str, str]],
    max_states: int = 10,
) -> list[dict[str, object]]:
    occ = state_occupancy(prediction)
    topology = topology_probs(prediction)
    sentence_items = prediction.get("top_shard_sentence_tokens", [])
    if not isinstance(sentence_items, list):
        sentence_items = []
    sentence_probs = token_probability_map(sentence_items)
    if not sentence_probs:
        sentence_probs = {"unknown": 1.0}

    basin_ranked = sorted(occ.items(), key=lambda item: item[1], reverse=True)
    token_ranked = sorted(sentence_probs.items(), key=lambda item: item[1], reverse=True)
    branch_mass = topology.get("branch-like", 0.0) + 0.5 * topology.get("bridge-like", 0.0)
    candidates: list[dict[str, object]] = []
    for basin_rank, (basin, basin_prob) in enumerate(basin_ranked, start=1):
        for token_rank, (token, token_prob) in enumerate(token_ranked, start=1):
            state_class = token_state_class(token, token_topology)
            diversity_bonus = 1.0 + 0.07 * (token_rank - 1)
            branch_bonus = 1.0 + branch_mass * token_branch_weight(token, token_topology) * 0.20
            combined = basin_prob * (0.25 + 0.75 * token_prob) * branch_bonus / diversity_bonus
            candidates.append(
                {
                    "basin_label": basin,
                    "basin_probability": basin_prob,
                    "shard_sentence": token,
                    "sentence_probability": token_prob,
                    "combined_score": combined,
                    "state_class": state_class,
                    "basin_rank": basin_rank,
                    "token_rank": token_rank,
                }
            )
    candidates.sort(key=lambda row: row["combined_score"], reverse=True)
    score_total = sum(float(row["combined_score"]) for row in candidates[:max_states]) or 1.0
    for rank, row in enumerate(candidates[:max_states], start=1):
        row["state_rank"] = rank
        row["state_probability"] = float(row["combined_score"]) / score_total
    return candidates[:max_states]


def generated_state_rows(
    predictions: list[dict[str, Any]],
    token_topology: dict[str, dict[str, str]],
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    ensemble_rows: list[dict[str, object]] = []
    occupancy_rows: list[dict[str, object]] = []
    for prediction in predictions:
        candidates = generate_state_candidates(prediction, token_topology, max_states=10)
        occ = state_occupancy(prediction)
        top_occ = sorted(occ.items(), key=lambda item: item[1], reverse=True)
        occupancy_rows.append(
            {
                "example_id": prediction.get("example_id", ""),
                "protein": prediction.get("protein", ""),
                "uniprot_id": prediction.get("uniprot_id", ""),
                "context_id": prediction.get("context_id", ""),
                "sequence_length": prediction.get("sequence_length", ""),
                "top_basin": top_occ[0][0] if top_occ else "",
                "top_basin_probability": fmt(top_occ[0][1]) if top_occ else "",
                "occupancy_A": fmt(occ.get("A", 0.0)),
                "occupancy_B": fmt(occ.get("B", 0.0)),
                "occupancy_C": fmt(occ.get("C", 0.0)),
                "occupancy_D": fmt(occ.get("D", 0.0)),
                "occupancy_E": fmt(occ.get("E", 0.0)),
                "occupancy_entropy": fmt(normalized_entropy(list(occ.values()))),
                "plausible_state_count": sum(1 for value in occ.values() if value >= 0.10),
            }
        )
        for ensemble_size in (2, 5, 10):
            limited = candidates[:ensemble_size]
            total = sum(float(row["combined_score"]) for row in limited) or 1.0
            for row in limited:
                ensemble_rows.append(
                    {
                        "example_id": prediction.get("example_id", ""),
                        "protein": prediction.get("protein", ""),
                        "uniprot_id": prediction.get("uniprot_id", ""),
                        "context_id": prediction.get("context_id", ""),
                        "state_pair": prediction.get("state_pair", ""),
                        "ensemble_size": ensemble_size,
                        "state_rank": row["state_rank"],
                        "generated_state_id": f"{prediction.get('example_id', '')}:top{ensemble_size}:state{row['state_rank']}",
                        "basin_label": row["basin_label"],
                        "basin_probability": fmt(float(row["basin_probability"])),
                        "shard_sentence": row["shard_sentence"],
                        "sentence_probability": fmt(float(row["sentence_probability"])),
                        "state_probability": fmt(float(row["combined_score"]) / total),
                        "combined_score": fmt(float(row["combined_score"])),
                        "state_class": row["state_class"],
                        "representative_state_identifiers": ";".join(
                            str(item) for item in prediction.get("representative_state_identifiers", [])
                        ),
                    }
                )
    return ensemble_rows, occupancy_rows


def residue_scores(
    prediction: dict[str, Any],
    token_topology: dict[str, dict[str, str]],
) -> list[dict[str, object]]:
    topology = topology_probs(prediction)
    occ_entropy = normalized_entropy(list(state_occupancy(prediction).values()))
    topology_branch_mass = topology.get("branch-like", 0.0) + 0.5 * topology.get("bridge-like", 0.0)
    residues = prediction.get("per_residue_shard_probabilities", [])
    if not isinstance(residues, list):
        return []
    rows: list[dict[str, object]] = []
    for residue in residues:
        top_tokens = residue.get("top_tokens", []) if isinstance(residue, dict) else []
        if not isinstance(top_tokens, list):
            top_tokens = []
        labels = [str(item.get("label", "")) for item in top_tokens if item.get("label")]
        probs = [row_float(item, "probability") for item in top_tokens if item.get("label")]
        norm = normalize(probs)
        p1 = norm[0] if norm else 0.0
        p2 = norm[1] if len(norm) > 1 else 0.0
        shard_entropy = normalized_entropy(norm)
        ambiguity = clamp(1.0 - (p1 - p2))
        branch_usage = sum(prob * token_branch_weight(labels[index], token_topology) for index, prob in enumerate(norm))
        local_branch_score = clamp(
            0.32 * shard_entropy
            + 0.22 * ambiguity
            + 0.18 * occ_entropy
            + 0.18 * branch_usage
            + 0.10 * topology_branch_mass
        )
        rows.append(
            {
                "residue_index": int(residue.get("residue_index", len(rows) + 1)),
                "aa": residue.get("aa", ""),
                "top_token": labels[0] if labels else "",
                "second_token": labels[1] if len(labels) > 1 else "",
                "token_family": ";".join(labels[:3]),
                "top_probability": probs[0] if probs else 0.0,
                "second_probability": probs[1] if len(probs) > 1 else 0.0,
                "shard_entropy": shard_entropy,
                "sentence_ambiguity": ambiguity,
                "occupancy_uncertainty": occ_entropy,
                "branch_family_usage": branch_usage,
                "topology_branch_mass": topology_branch_mass,
                "local_branch_score": local_branch_score,
            }
        )
    return rows


def classify_region(score: float, branch_usage: float, topology_branch_mass: float) -> str:
    if score >= 0.72 and (branch_usage >= 0.35 or topology_branch_mass >= 0.60):
        return "branch region"
    if score >= 0.62 and (branch_usage >= 0.20 or topology_branch_mass >= 0.40):
        return "bridge region"
    if score >= 0.55:
        return "ambiguous region"
    return "basin region"


def segment_branch_regions(
    prediction: dict[str, Any],
    residue_rows: list[dict[str, object]],
    threshold: float,
    max_gap: int = 1,
) -> list[dict[str, object]]:
    if not residue_rows:
        return []
    scores = [float(row["local_branch_score"]) for row in residue_rows]
    mean = sum(scores) / len(scores)
    variance = sum((score - mean) ** 2 for score in scores) / max(1, len(scores))
    dynamic_threshold = max(threshold, mean + 0.35 * math.sqrt(variance))
    selected = [row for row in residue_rows if float(row["local_branch_score"]) >= dynamic_threshold]
    if not selected:
        selected = sorted(residue_rows, key=lambda row: float(row["local_branch_score"]), reverse=True)[:1]

    selected_indices = sorted(int(row["residue_index"]) for row in selected)
    segments: list[tuple[int, int]] = []
    start = selected_indices[0]
    prev = selected_indices[0]
    for idx in selected_indices[1:]:
        if idx - prev <= max_gap + 1:
            prev = idx
            continue
        segments.append((start, prev))
        start = prev = idx
    segments.append((start, prev))

    by_index = {int(row["residue_index"]): row for row in residue_rows}
    out: list[dict[str, object]] = []
    for segment_index, (start, end) in enumerate(segments, start=1):
        members = [by_index[idx] for idx in range(start, end + 1) if idx in by_index]
        if not members:
            continue
        avg_score = sum(float(row["local_branch_score"]) for row in members) / len(members)
        avg_entropy = sum(float(row["shard_entropy"]) for row in members) / len(members)
        avg_ambiguity = sum(float(row["sentence_ambiguity"]) for row in members) / len(members)
        avg_branch = sum(float(row["branch_family_usage"]) for row in members) / len(members)
        topology_branch = sum(float(row["topology_branch_mass"]) for row in members) / len(members)
        token_counts = Counter(str(row["top_token"]) for row in members if row.get("top_token"))
        alt_counts = Counter(str(row["second_token"]) for row in members if row.get("second_token"))
        out.append(
            {
                "example_id": prediction.get("example_id", ""),
                "protein": prediction.get("protein", ""),
                "uniprot_id": prediction.get("uniprot_id", ""),
                "context_id": prediction.get("context_id", ""),
                "region_id": f"{prediction.get('example_id', '')}:branch_region_{segment_index}",
                "region_start": start,
                "region_end": end,
                "region_length": end - start + 1,
                "local_branch_score": fmt(avg_score),
                "shard_entropy": fmt(avg_entropy),
                "sentence_ambiguity": fmt(avg_ambiguity),
                "occupancy_uncertainty": fmt(float(members[0]["occupancy_uncertainty"])),
                "branch_family_usage": fmt(avg_branch),
                "topology_branch_mass": fmt(topology_branch),
                "dominant_tokens": ";".join(token for token, _ in token_counts.most_common(5)),
                "alternative_tokens": ";".join(token for token, _ in alt_counts.most_common(5)),
                "region_class": classify_region(avg_score, avg_branch, topology_branch),
                "threshold_used": fmt(dynamic_threshold),
            }
        )
    return out


def build_local_branch_regions(
    predictions: list[dict[str, Any]],
    token_topology: dict[str, dict[str, str]],
    threshold: float,
) -> tuple[list[dict[str, object]], dict[str, list[dict[str, object]]]]:
    all_regions: list[dict[str, object]] = []
    residue_cache: dict[str, list[dict[str, object]]] = {}
    for prediction in predictions:
        example_id = str(prediction.get("example_id", ""))
        rows = residue_scores(prediction, token_topology)
        residue_cache[example_id] = rows
        all_regions.extend(segment_branch_regions(prediction, rows, threshold=threshold))
    return all_regions, residue_cache


def anchor_hits_for_region(
    protein: str,
    start: int,
    end: int,
    anchors_by_protein: dict[str, list[dict[str, str]]],
) -> list[dict[str, str]]:
    hits: list[dict[str, str]] = []
    for anchor in anchors_by_protein.get(protein, []):
        i = row_int(anchor, "sequence_i")
        j = row_int(anchor, "sequence_j")
        if start <= i <= end or start <= j <= end:
            hits.append(anchor)
    return hits


def functional_annotations(
    regions: list[dict[str, object]],
    predictions_by_id: dict[str, dict[str, Any]],
    benchmark_by_id: dict[str, dict[str, str]],
    anchors_by_protein: dict[str, list[dict[str, str]]],
) -> list[dict[str, object]]:
    out: list[dict[str, object]] = []
    for region in regions:
        example_id = str(region.get("example_id", ""))
        protein = str(region.get("protein", ""))
        prediction = predictions_by_id.get(example_id, {})
        text = context_text(prediction, benchmark_by_id)
        flags = infer_biological_context_flags(text)
        hits = anchor_hits_for_region(
            protein=protein,
            start=int(region.get("region_start", 0)),
            end=int(region.get("region_end", 0)),
            anchors_by_protein=anchors_by_protein,
        )
        max_anchor = max((row_float(hit, "transition_anchor_score") for hit in hits), default=0.0)
        anchor_ids = sorted({hit.get("candidate_id", "") for hit in hits if hit.get("candidate_id")})
        hit_pairs = [
            f"{hit.get('sequence_i', '')}-{hit.get('sequence_j', '')}:{hit.get('anchor_class', '')}"
            for hit in hits[:8]
        ]
        if hits and "branch" in str(region.get("region_class", "")):
            annotation = "fold-switch-region switching"
        elif flags["interface_context"] and "branch" in str(region.get("region_class", "")):
            annotation = "interface switching"
        elif flags["metal_context"]:
            annotation = "metal-sensitive local grammar"
        elif flags["ligand_context"]:
            annotation = "ligand-sensitive local grammar"
        elif "bridge" in str(region.get("region_class", "")):
            annotation = "bridge region"
        elif "branch" in str(region.get("region_class", "")):
            annotation = "branch region"
        else:
            annotation = "ambiguous region"
        out.append(
            {
                **region,
                "functional_region_class": annotation,
                "transition_anchor_overlap": bool(hits),
                "transition_anchor_count": len(hits),
                "max_transition_anchor_score": fmt(max_anchor),
                "transition_anchor_ids": ";".join(anchor_ids),
                "anchor_pairs": ";".join(hit_pairs),
                "interface_context": flags["interface_context"],
                "metal_context": flags["metal_context"],
                "ligand_context": flags["ligand_context"],
                "redox_context": flags["redox_context"],
                "acidic_or_ph_context": flags["acidic_or_ph_context"],
                "antibody_context": flags["antibody_context"],
                "membrane_context": flags["membrane_context"],
            }
        )
    return out


def slideshow_rows(
    predictions: list[dict[str, Any]],
    token_topology: dict[str, dict[str, str]],
    regions_by_example: dict[str, list[dict[str, object]]],
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for prediction in predictions:
        example_id = str(prediction.get("example_id", ""))
        candidates = generate_state_candidates(prediction, token_topology, max_states=10)
        regions = regions_by_example.get(example_id, [])
        branch_points = [
            f"{row.get('region_start')}-{row.get('region_end')}:{row.get('region_class')}"
            for row in regions[:5]
        ]
        for index, current in enumerate(candidates, start=1):
            next_state = candidates[index] if index < len(candidates) else None
            current_tokens = set(split_tokens(current.get("shard_sentence")))
            next_tokens = set(split_tokens(next_state.get("shard_sentence"))) if next_state else set()
            rows.append(
                {
                    "example_id": example_id,
                    "protein": prediction.get("protein", ""),
                    "uniprot_id": prediction.get("uniprot_id", ""),
                    "context_id": prediction.get("context_id", ""),
                    "slide_index": index,
                    "state_id": f"{example_id}:slide_{index}",
                    "basin_label": current.get("basin_label", ""),
                    "shard_sentence": current.get("shard_sentence", ""),
                    "state_probability": fmt(float(current.get("state_probability", 0.0))),
                    "state_class": current.get("state_class", ""),
                    "next_state_id": f"{example_id}:slide_{index + 1}" if next_state else "",
                    "next_basin_label": next_state.get("basin_label", "") if next_state else "",
                    "retained_tokens_to_next": ";".join(sorted(current_tokens & next_tokens)),
                    "lost_tokens_to_next": ";".join(sorted(current_tokens - next_tokens)),
                    "gained_tokens_to_next": ";".join(sorted(next_tokens - current_tokens)),
                    "basin_shift_to_next": bool(next_state and current.get("basin_label") != next_state.get("basin_label")),
                    "branch_point_count": len(regions),
                    "branch_points": ";".join(branch_points),
                    "trajectory_role": (
                        "dominant_state"
                        if index == 1
                        else "alternate_state"
                        if index <= 3
                        else "tail_state"
                    ),
                }
            )
    return rows


def effective_state_multiplicity(states: list[dict[str, object]]) -> float:
    top_states = [row for row in states if row.get("ensemble_size") == 10]
    probs = normalize([row_float(row, "state_probability") for row in top_states])
    if not probs:
        return 0.0
    return math.exp(entropy(probs))


def top10_branch_occupancy(states: list[dict[str, object]]) -> float:
    return sum(
        row_float(row, "state_probability")
        for row in states
        if row.get("ensemble_size") == 10 and "branch" in str(row.get("state_class", ""))
    )


def top10_bridge_occupancy(states: list[dict[str, object]]) -> float:
    return sum(
        row_float(row, "state_probability")
        for row in states
        if row.get("ensemble_size") == 10 and "bridge" in str(row.get("state_class", ""))
    )


def branch_rank_rows(
    predictions: list[dict[str, Any]],
    regions_by_example: dict[str, list[dict[str, object]]],
    ensembles_by_example: dict[str, list[dict[str, object]]],
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    example_rows: list[dict[str, object]] = []
    protein_acc: dict[str, list[dict[str, object]]] = defaultdict(list)
    for prediction in predictions:
        example_id = str(prediction.get("example_id", ""))
        length = int(prediction.get("sequence_length") or len(prediction.get("per_residue_shard_probabilities", [])) or 1)
        regions = regions_by_example.get(example_id, [])
        covered = set()
        branch_covered = set()
        bridge_covered = set()
        for region in regions:
            indices = range(int(region.get("region_start", 0)), int(region.get("region_end", 0)) + 1)
            covered.update(indices)
            if "branch" in str(region.get("region_class", "")):
                branch_covered.update(indices)
            if "bridge" in str(region.get("region_class", "")):
                bridge_covered.update(indices)
        states = ensembles_by_example.get(example_id, [])
        branch_occupancy = top10_branch_occupancy(states)
        multiplicity = effective_state_multiplicity(states)
        occ = state_occupancy(prediction)
        topology = topology_probs(prediction)
        ambiguity = 1.0 - max(topology.values() or [1.0])
        density = len(covered) / max(1, length)
        branch_density = len(branch_covered) / max(1, length)
        bridge_density = len(bridge_covered) / max(1, length)
        score = clamp(0.30 * branch_density + 0.20 * branch_occupancy + 0.20 * min(1.0, multiplicity / 10) + 0.15 * ambiguity + 0.15 * normalized_entropy(list(occ.values())))
        row = {
            "row_type": "example",
            "example_id": example_id,
            "protein": prediction.get("protein", ""),
            "uniprot_id": prediction.get("uniprot_id", ""),
            "context_id": prediction.get("context_id", ""),
            "branch_region_count": len(regions),
            "branch_density": fmt(branch_density),
            "bridge_density": fmt(bridge_density),
            "branch_or_ambiguous_density": fmt(density),
            "branch_occupancy": fmt(branch_occupancy),
            "sentence_multiplicity": fmt(multiplicity),
            "topology_ambiguity": fmt(ambiguity),
            "occupancy_entropy": fmt(normalized_entropy(list(occ.values()))),
            "branch_state_score": fmt(score),
        }
        example_rows.append(row)
        protein_acc[str(prediction.get("protein", ""))].append(row)

    protein_rows: list[dict[str, object]] = []
    for protein, rows in protein_acc.items():
        n = max(1, len(rows))
        row = {
            "row_type": "protein_summary",
            "example_id": "",
            "protein": protein,
            "uniprot_id": rows[0].get("uniprot_id", "") if rows else "",
            "context_id": "all_contexts",
            "branch_region_count": sum(row_int(row, "branch_region_count") for row in rows),
            "branch_density": fmt(sum(row_float(row, "branch_density") for row in rows) / n),
            "bridge_density": fmt(sum(row_float(row, "bridge_density") for row in rows) / n),
            "branch_or_ambiguous_density": fmt(sum(row_float(row, "branch_or_ambiguous_density") for row in rows) / n),
            "branch_occupancy": fmt(sum(row_float(row, "branch_occupancy") for row in rows) / n),
            "sentence_multiplicity": fmt(sum(row_float(row, "sentence_multiplicity") for row in rows) / n),
            "topology_ambiguity": fmt(sum(row_float(row, "topology_ambiguity") for row in rows) / n),
            "occupancy_entropy": fmt(sum(row_float(row, "occupancy_entropy") for row in rows) / n),
            "branch_state_score": fmt(sum(row_float(row, "branch_state_score") for row in rows) / n),
        }
        protein_rows.append(row)
    protein_rows.sort(key=lambda row: row_float(row, "branch_state_score"), reverse=True)
    for rank, row in enumerate(protein_rows, start=1):
        row["rank"] = rank
    return protein_rows + example_rows, example_rows


def biological_flags(
    annotations: list[dict[str, object]],
    predictions_by_id: dict[str, dict[str, Any]],
    benchmark_by_id: dict[str, dict[str, str]],
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for row in annotations:
        prediction = predictions_by_id.get(str(row.get("example_id", "")), {})
        text = context_text(prediction, benchmark_by_id).lower()
        protein = str(row.get("protein", "")).lower()
        flags = []
        if "kinase" in text or "kinase" in protein or "phospho" in text:
            flags.append("kinase-like local switching")
        if "viral" in text or "virus" in text or "viral" in protein:
            flags.append("viral-protein local switching")
        if str(row.get("interface_context", "")).lower() == "true":
            flags.append("interface switching")
        if str(row.get("transition_anchor_overlap", "")).lower() == "true":
            flags.append("fold-switch-region switching")
        if str(row.get("metal_context", "")).lower() == "true":
            flags.append("metal/context-supported switching")
        if row.get("functional_region_class") in {"branch region", "fold-switch-region switching"}:
            flags.append("regulatory-domain switching")
        if not flags:
            flags.append("no specific biological flag")
        rows.append(
            {
                "example_id": row.get("example_id", ""),
                "protein": row.get("protein", ""),
                "context_id": row.get("context_id", ""),
                "region_id": row.get("region_id", ""),
                "region_start": row.get("region_start", ""),
                "region_end": row.get("region_end", ""),
                "branch_region_class": row.get("region_class", ""),
                "biological_flags": ";".join(sorted(set(flags))),
                "evidence": row.get("functional_region_class", ""),
                "transition_anchor_count": row.get("transition_anchor_count", ""),
                "max_transition_anchor_score": row.get("max_transition_anchor_score", ""),
            }
        )
    return rows


def ensemble_diversity_rows(
    predictions: list[dict[str, Any]],
    rank_examples: list[dict[str, object]],
) -> list[dict[str, object]]:
    by_example = {str(row.get("example_id", "")): row for row in rank_examples}
    rows: list[dict[str, object]] = []
    protein_acc: dict[str, list[dict[str, object]]] = defaultdict(list)
    for prediction in predictions:
        example_id = str(prediction.get("example_id", ""))
        rank_row = by_example.get(example_id, {})
        occ_entropy = normalized_entropy(list(state_occupancy(prediction).values()))
        sentence_component = min(1.0, row_float(rank_row, "sentence_multiplicity") / 10.0)
        branch_density = row_float(rank_row, "branch_density")
        bridge_density = row_float(rank_row, "bridge_density")
        eds = clamp(0.30 * sentence_component + 0.30 * occ_entropy + 0.25 * branch_density + 0.15 * bridge_density)
        row = {
            "row_type": "example",
            "example_id": example_id,
            "protein": prediction.get("protein", ""),
            "uniprot_id": prediction.get("uniprot_id", ""),
            "context_id": prediction.get("context_id", ""),
            "sentence_multiplicity_component": fmt(sentence_component),
            "occupancy_entropy_component": fmt(occ_entropy),
            "branch_density_component": fmt(branch_density),
            "bridge_density_component": fmt(bridge_density),
            "ensemble_diversity_score": fmt(eds),
        }
        rows.append(row)
        protein_acc[str(prediction.get("protein", ""))].append(row)
    protein_rows: list[dict[str, object]] = []
    for protein, protein_rows_raw in protein_acc.items():
        n = max(1, len(protein_rows_raw))
        row = {
            "row_type": "protein_summary",
            "example_id": "",
            "protein": protein,
            "uniprot_id": protein_rows_raw[0].get("uniprot_id", "") if protein_rows_raw else "",
            "context_id": "all_contexts",
            "sentence_multiplicity_component": fmt(sum(row_float(row, "sentence_multiplicity_component") for row in protein_rows_raw) / n),
            "occupancy_entropy_component": fmt(sum(row_float(row, "occupancy_entropy_component") for row in protein_rows_raw) / n),
            "branch_density_component": fmt(sum(row_float(row, "branch_density_component") for row in protein_rows_raw) / n),
            "bridge_density_component": fmt(sum(row_float(row, "bridge_density_component") for row in protein_rows_raw) / n),
            "ensemble_diversity_score": fmt(sum(row_float(row, "ensemble_diversity_score") for row in protein_rows_raw) / n),
        }
        protein_rows.append(row)
    protein_rows.sort(key=lambda row: row_float(row, "ensemble_diversity_score"), reverse=True)
    for rank, row in enumerate(protein_rows, start=1):
        row["rank"] = rank
    return protein_rows + rows


def report_text(
    predictions: list[dict[str, Any]],
    branch_ranking: list[dict[str, object]],
    diversity_rows: list[dict[str, object]],
    annotations: list[dict[str, object]],
) -> str:
    protein_rank = [row for row in branch_ranking if row.get("row_type") == "protein_summary"]
    diversity_rank = [row for row in diversity_rows if row.get("row_type") == "protein_summary"]
    annotation_counts = Counter(str(row.get("functional_region_class", "")) for row in annotations)
    lines = [
        "# PEG ensemble generation and local branch-state discovery",
        "",
        "This layer turns sequence-to-shard-state predictions into explicit ranked state ensembles and scans residue-level shard uncertainty for local branch regions.",
        "",
        "## Inputs",
        "",
        f"- Prediction records: {len(predictions)}",
        "- State generation uses basin occupancies crossed with top shard-sentence probabilities.",
        "- Local branch scores combine residue shard entropy, sentence ambiguity, occupancy uncertainty, branch/bridge token usage, and topology branch mass.",
        "- Functional overlays use transition-anchor rows when available, including ACE/GREMLIN-supported pairs.",
        "",
        "## Top branch-state proteins",
        "",
        "| Rank | Protein | Branch score | Branch density | Branch occupancy | Multiplicity |",
        "|---:|---|---:|---:|---:|---:|",
    ]
    for row in protein_rank[:10]:
        lines.append(
            f"| {row.get('rank', '')} | {row.get('protein', '')} | {row.get('branch_state_score', '')} | "
            f"{row.get('branch_density', '')} | {row.get('branch_occupancy', '')} | {row.get('sentence_multiplicity', '')} |"
        )
    lines.extend(
        [
            "",
            "## Top ensemble-diversity proteins",
            "",
            "| Rank | Protein | EDS | Occupancy entropy | Branch density | Bridge density |",
            "|---:|---|---:|---:|---:|---:|",
        ]
    )
    for row in diversity_rank[:10]:
        lines.append(
            f"| {row.get('rank', '')} | {row.get('protein', '')} | {row.get('ensemble_diversity_score', '')} | "
            f"{row.get('occupancy_entropy_component', '')} | {row.get('branch_density_component', '')} | {row.get('bridge_density_component', '')} |"
        )
    lines.extend(["", "## Functional region classes", ""])
    for label, count in annotation_counts.most_common():
        lines.append(f"- {label}: {count}")
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "The output separates global fold-switch evidence from local grammar ambiguity. A high local branch score means the model sees multiple plausible shard grammars for that region, not necessarily a whole-protein fold switch.",
            "",
            "State slideshows should be read as shard-sentence trajectories: dominant basin first, alternate basins next, and low-probability tail states last.",
        ]
    )
    return "\n".join(lines) + "\n"


def run(args: argparse.Namespace) -> dict[str, object]:
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    predictions = read_jsonl(args.predictor_dir / "sequence_shard_predictions.jsonl", limit=args.prediction_limit)
    if args.target_proteins:
        targets = {protein.strip() for protein in args.target_proteins.split(",") if protein.strip()}
        predictions = [row for row in predictions if str(row.get("protein", "")) in targets]
    token_topology = load_token_topology(args.language_atlas_dir / "shard_topology_classification.csv")
    benchmark_by_id = load_benchmark_rows(args.predictor_dir / "sequence_shard_benchmark.csv")
    anchors_by_protein = load_anchor_rows(args.transition_anchor_dir / "transition_anchor_candidates.csv")
    predictions_by_id = {str(row.get("example_id", "")): row for row in predictions}

    ensemble_rows, occupancy_rows = generated_state_rows(predictions, token_topology)
    regions, _residue_cache = build_local_branch_regions(predictions, token_topology, threshold=args.branch_threshold)
    regions_by_example: dict[str, list[dict[str, object]]] = defaultdict(list)
    for region in regions:
        regions_by_example[str(region.get("example_id", ""))].append(region)

    annotations = functional_annotations(regions, predictions_by_id, benchmark_by_id, anchors_by_protein)
    slides = slideshow_rows(predictions, token_topology, regions_by_example)
    ensembles_by_example: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in ensemble_rows:
        ensembles_by_example[str(row.get("example_id", ""))].append(row)
    branch_ranking, branch_example_rows = branch_rank_rows(predictions, regions_by_example, ensembles_by_example)
    flags = biological_flags(annotations, predictions_by_id, benchmark_by_id)
    diversity = ensemble_diversity_rows(predictions, branch_example_rows)

    write_csv(out_dir / "generated_state_ensembles.csv", ensemble_rows)
    write_csv(out_dir / "generated_state_occupancies.csv", occupancy_rows)
    write_csv(out_dir / "local_branch_regions.csv", regions)
    write_csv(out_dir / "functional_branch_annotations.csv", annotations)
    write_csv(out_dir / "protein_state_slideshow.csv", slides)
    write_csv(out_dir / "branch_state_ranking.csv", branch_ranking)
    write_csv(out_dir / "branch_region_biological_flags.csv", flags)
    write_csv(out_dir / "ensemble_diversity_scores.csv", diversity)
    write_text(out_dir / "protein_state_slideshow_report.md", report_text(predictions, branch_ranking, diversity, annotations))

    metadata = {
        "prediction_records": len(predictions),
        "generated_state_ensemble_rows": len(ensemble_rows),
        "generated_state_occupancy_rows": len(occupancy_rows),
        "local_branch_regions": len(regions),
        "functional_branch_annotations": len(annotations),
        "state_slideshow_rows": len(slides),
        "branch_state_ranking_rows": len(branch_ranking),
        "biological_flag_rows": len(flags),
        "ensemble_diversity_rows": len(diversity),
        "outputs": {
            "generated_state_ensembles": str(out_dir / "generated_state_ensembles.csv"),
            "generated_state_occupancies": str(out_dir / "generated_state_occupancies.csv"),
            "local_branch_regions": str(out_dir / "local_branch_regions.csv"),
            "functional_branch_annotations": str(out_dir / "functional_branch_annotations.csv"),
            "protein_state_slideshow": str(out_dir / "protein_state_slideshow.csv"),
            "protein_state_slideshow_report": str(out_dir / "protein_state_slideshow_report.md"),
            "branch_state_ranking": str(out_dir / "branch_state_ranking.csv"),
            "branch_region_biological_flags": str(out_dir / "branch_region_biological_flags.csv"),
            "ensemble_diversity_scores": str(out_dir / "ensemble_diversity_scores.csv"),
        },
    }
    write_text(out_dir / "run_metadata.json", json.dumps(metadata, indent=2, sort_keys=True) + "\n")
    return metadata


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictor-dir", type=Path, default=DEFAULT_PREDICTOR_DIR)
    parser.add_argument("--language-atlas-dir", type=Path, default=DEFAULT_LANGUAGE_ATLAS_DIR)
    parser.add_argument("--transition-anchor-dir", type=Path, default=DEFAULT_TRANSITION_ANCHOR_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--prediction-limit", type=int, default=0)
    parser.add_argument("--branch-threshold", type=float, default=0.56)
    parser.add_argument(
        "--target-proteins",
        default=",".join(TARGET_PROTEINS),
        help="Comma-separated protein names to include. Pass an empty string to include all predictions.",
    )
    args = parser.parse_args()
    if args.prediction_limit <= 0:
        args.prediction_limit = None
    metadata = run(args)
    print(json.dumps(metadata, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
