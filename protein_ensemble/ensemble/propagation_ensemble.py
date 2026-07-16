from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path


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


def load_keyed(path: str | Path, key_fields: tuple[str, ...]) -> dict[tuple[str, ...], dict[str, str]]:
    keyed: dict[tuple[str, ...], dict[str, str]] = {}
    for row in read_csv(path):
        key = tuple(row.get(field, "") for field in key_fields)
        if all(key):
            keyed[key] = row
    return keyed


def group_by(rows: list[dict[str, str]], field: str) -> dict[str, list[dict[str, str]]]:
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[row.get(field, "")].append(row)
    return dict(grouped)


def load_sequence_map(path: str | Path | None) -> dict[str, str]:
    if path is None:
        return {}
    sequence_by_chunk: dict[str, str] = {}
    for row in read_csv(path):
        chunk_id = row_chunk_id(row)
        sequence = row.get("chunk_sequence", "")
        if chunk_id and sequence and chunk_id not in sequence_by_chunk:
            sequence_by_chunk[chunk_id] = sequence
    return sequence_by_chunk


def row_chunk_id(row: dict[str, str]) -> str:
    chunk_id = row.get("chunk_id", "")
    if chunk_id:
        return chunk_id
    accession = row.get("accession", "")
    start = row.get("chunk_start_1based", "")
    end = row.get("chunk_end_1based", "")
    if accession and start and end:
        return f"{accession}_{start}_{end}"
    return ""


def load_label_map(*paths: Path | None) -> dict[str, dict[str, str]]:
    labels: dict[str, dict[str, str]] = {}
    for path in paths:
        if path is None:
            continue
        for row in read_csv(path):
            chunk_id = row_chunk_id(row)
            if not chunk_id:
                continue
            current = labels.setdefault(chunk_id, {})
            match_class = row.get("match_class", "")
            if match_class:
                current["match_class"] = ";".join(
                    sorted(set(filter(None, (current.get("match_class", "") + ";" + match_class).split(";"))))
                )
            priority_tier = row.get("priority_tier", "")
            if priority_tier:
                current["priority_tier"] = priority_tier
            case_seed = row.get("case_study_seed", "")
            if case_seed:
                current["case_study_seed"] = case_seed
            gene = row.get("gene_name", "")
            if gene:
                current["gene_name"] = gene
    return labels


def classify_label(chunk_id: str, gene_name: str, labels: dict[str, dict[str, str]]) -> str:
    row = labels.get(chunk_id, {})
    match_class = row.get("match_class", "").lower()
    if gene_name == "XCL1" or "known" in match_class or "calibration" in match_class:
        return "known_or_calibration_switcher"
    if row.get("priority_tier") == "experimental_ready":
        return "experimental_candidate"
    if row.get("case_study_seed", "").lower() == "true":
        return "case_study_candidate"
    return "unlabeled_candidate"


def parse_positions(value: str) -> set[int]:
    positions: set[int] = set()
    for part in str(value or "").split(";"):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            left, right = part.split("-", 1)
            start = row_int(left, default=0)
            end = row_int(right, default=-1)
            if end >= start:
                positions.update(range(start, end + 1))
        else:
            number = row_int(part, default=0)
            if number:
                positions.add(number)
    return positions


def compact_positions(values: set[int]) -> str:
    if not values:
        return ""
    ordered = sorted(values)
    spans: list[str] = []
    start = previous = ordered[0]
    for value in ordered[1:]:
        if value == previous + 1:
            previous = value
            continue
        spans.append(str(start) if start == previous else f"{start}-{previous}")
        start = previous = value
    spans.append(str(start) if start == previous else f"{start}-{previous}")
    return ";".join(spans)


def strongest_context_trigger(rows: list[dict[str, str]]) -> tuple[str, float]:
    non_baseline = [row for row in rows if row.get("scenario") != "baseline"]
    if not non_baseline:
        return "baseline", 0.0
    best = min(non_baseline, key=lambda row: row_int(row.get("affected_residue_delta_vs_baseline"), default=0))
    return best.get("scenario", ""), row_float(best.get("affected_residue_delta_vs_baseline"), default=0.0)


def confidence_score(cascade: dict[str, str], occupancy: dict[str, str], trigger_delta: float) -> float:
    nucleation = row_float(cascade.get("nucleation_score"))
    basin_b = row_float(occupancy.get("basin_b_probability"), default=0.0)
    affected = row_float(cascade.get("affected_residue_count"), default=0.0)
    length = row_float(cascade.get("cascade_length"), default=0.0)
    context_sensitivity = min(1.0, abs(trigger_delta) / 30.0)
    score = (
        0.34 * nucleation
        + 0.26 * basin_b
        + 0.16 * min(1.0, affected / 60.0)
        + 0.14 * min(1.0, length / 18.0)
        + 0.10 * context_sensitivity
    )
    return min(1.0, max(0.0, score))


def basin_transition_label(cascade: dict[str, str], occupancy: dict[str, str]) -> str:
    basin_b = row_float(occupancy.get("basin_b_probability"), default=0.0)
    affected = row_int(cascade.get("affected_residue_count"), default=0)
    endpoint = cascade.get("endpoint_basin", "")
    if basin_b >= 0.75 and affected >= 25:
        return f"strong_alternate_shift:{endpoint}"
    if basin_b >= 0.45:
        return f"mixed_or_intermediate_shift:{endpoint}"
    return f"dominant_state_retained:{endpoint}"


def build_propagation_summary(
    cascades: list[dict[str, str]],
    nucleation_by_pair: dict[str, list[dict[str, str]]],
    perturb_by_pair: dict[str, list[dict[str, str]]],
    occupancy_by_pair: dict[tuple[str, str], dict[str, str]],
    labels: dict[str, dict[str, str]],
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for cascade in cascades:
        state_pair = cascade.get("state_pair", "")
        chunk_id = cascade.get("chunk_id", "")
        protein = cascade.get("protein", "")
        trigger, trigger_delta = strongest_context_trigger(perturb_by_pair.get(state_pair, []))
        occupancy = occupancy_by_pair.get((chunk_id, state_pair), {})
        top_nuc = nucleation_by_pair.get(state_pair, [{}])[0]
        confidence = confidence_score(cascade, occupancy, trigger_delta)
        rows.append(
            {
                "protein": protein,
                "chunk_id": chunk_id,
                "accession": cascade.get("accession", ""),
                "state_pair": state_pair,
                "top_nucleation_chunk": cascade.get("nucleation_chunk", ""),
                "top_nucleation_chunk_type": top_nuc.get("chunk_type", ""),
                "nucleation_score": cascade.get("nucleation_score", ""),
                "cascade_length": cascade.get("cascade_length", ""),
                "affected_residue_count": cascade.get("affected_residue_count", ""),
                "propagation_order": cascade.get("propagation_sequence", ""),
                "strongest_context_trigger": trigger,
                "context_trigger_delta": trigger_delta,
                "likely_basin_transition": basin_transition_label(cascade, occupancy),
                "basin_a_probability": occupancy.get("basin_a_probability", ""),
                "basin_b_probability": occupancy.get("basin_b_probability", ""),
                "confidence_score": confidence,
                "known_fold_switch_label": classify_label(chunk_id, protein, labels),
                "endpoint_basin": cascade.get("endpoint_basin", ""),
                "graph_path": cascade.get("graph_path", ""),
                "ramapath_map_path": cascade.get("ramapath_map_path", ""),
            }
        )
    rows.sort(key=lambda row: (-row_float(row["confidence_score"]), str(row["protein"]), str(row["state_pair"])))
    return rows


def representative_midpoint(map_rows: list[dict[str, str]]) -> dict[str, str]:
    if not map_rows:
        return {}
    midpoint = max(0, min(len(map_rows) - 1, len(map_rows) // 2))
    return map_rows[midpoint]


def final_map_row(map_rows: list[dict[str, str]]) -> dict[str, str]:
    return map_rows[-1] if map_rows else {}


def build_basin_candidates(
    summaries: list[dict[str, object]],
    occupancy_by_pair: dict[tuple[str, str], dict[str, str]],
    ramapath_dir: Path,
) -> list[dict[str, object]]:
    candidates: list[dict[str, object]] = []
    for summary in summaries:
        chunk_id = str(summary["chunk_id"])
        state_pair = str(summary["state_pair"])
        state_a, _, state_b = state_pair.partition("->")
        occupancy = occupancy_by_pair.get((chunk_id, state_pair), {})
        basin_a = row_float(occupancy.get("basin_a_probability"), default=0.5)
        basin_b = row_float(occupancy.get("basin_b_probability"), default=0.5)
        affected = row_int(summary.get("affected_residue_count"), default=0)
        confidence = row_float(summary.get("confidence_score"), default=0.0)
        map_path = Path(str(summary.get("ramapath_map_path", "")))
        if not map_path.exists():
            map_path = ramapath_dir / f"{safe_id(chunk_id + '__' + state_pair.replace('->', '__to__'))}_ramapath_map.csv"
        map_rows = read_csv(map_path)
        midpoint = representative_midpoint(map_rows)
        endpoint = final_map_row(map_rows)
        context_trigger = str(summary.get("strongest_context_trigger", "baseline"))
        context_delta = row_float(summary.get("context_trigger_delta"), default=0.0)

        common_score = min(1.0, basin_a * 0.72 + (1.0 - confidence) * 0.18 + 0.10)
        alternate_score = min(1.0, basin_b * 0.60 + confidence * 0.26 + min(1.0, affected / 60.0) * 0.14)
        intermediate_score = min(1.0, min(basin_a, basin_b) * 0.35 + confidence * 0.20 + min(1.0, affected / 50.0) * 0.22 + min(1.0, abs(context_delta) / 25.0) * 0.23)
        weak_score = max(0.0, alternate_score * 0.45 - 0.08)

        rows = [
            {
                "basin_id": "A",
                "basin_role": "dominant_or_start_state",
                "representative_state": state_a,
                "representative_chunk": "",
                "representative_basin_summary": "start_state",
                "occupancy_estimate": basin_a,
                "diversity_score": 0.0,
                "context_plausibility": 1.0,
                "physical_plausibility": 0.82,
                "rank_score": common_score,
            },
            {
                "basin_id": "B",
                "basin_role": "alternate_propagated_state",
                "representative_state": state_b,
                "representative_chunk": endpoint.get("chunk_uid", summary.get("top_nucleation_chunk", "")),
                "representative_basin_summary": endpoint.get("basin_summary", summary.get("endpoint_basin", "")),
                "occupancy_estimate": basin_b,
                "diversity_score": min(1.0, affected / 60.0),
                "context_plausibility": max(0.2, 1.0 - min(0.7, abs(context_delta) / 80.0)),
                "physical_plausibility": 0.75 if affected >= 10 else 0.60,
                "rank_score": alternate_score,
            },
        ]
        if affected >= 12 and len(map_rows) >= 6:
            rows.append(
                {
                    "basin_id": "C",
                    "basin_role": "partial_shift_intermediate",
                    "representative_state": f"{state_a}_to_{state_b}_intermediate",
                    "representative_chunk": midpoint.get("chunk_uid", ""),
                    "representative_basin_summary": midpoint.get("basin_summary", ""),
                    "occupancy_estimate": min(0.35, max(0.08, intermediate_score * 0.35)),
                    "diversity_score": min(0.75, affected / 85.0),
                    "context_plausibility": max(0.25, 1.0 - min(0.6, abs(context_delta) / 90.0)),
                    "physical_plausibility": 0.62,
                    "rank_score": intermediate_score,
                }
            )
        if weak_score >= 0.08:
            rows.append(
                {
                    "basin_id": "D",
                    "basin_role": "weak_or_unstable_tail_state",
                    "representative_state": f"{state_b}_weak_tail",
                    "representative_chunk": endpoint.get("chunk_uid", ""),
                    "representative_basin_summary": endpoint.get("basin_summary", ""),
                    "occupancy_estimate": min(0.18, weak_score * 0.28),
                    "diversity_score": min(1.0, affected / 45.0),
                    "context_plausibility": 0.35,
                    "physical_plausibility": 0.38,
                    "rank_score": weak_score,
                }
            )

        rows.sort(
            key=lambda row: (
                0 if row["basin_id"] == "A" else 1,
                -row_float(row["rank_score"]),
                -row_float(row["diversity_score"]),
            )
        )
        for rank, row in enumerate(rows, start=1):
            candidates.append(
                {
                    "protein": summary["protein"],
                    "chunk_id": chunk_id,
                    "accession": summary["accession"],
                    "state_pair": state_pair,
                    "basin_rank": rank,
                    "context_imprint": context_trigger,
                    "confidence_score": summary["confidence_score"],
                    "likely_basin_transition": summary["likely_basin_transition"],
                    **row,
                }
            )
    return candidates


def generate_ensemble_candidates(
    basin_candidates: list[dict[str, object]],
    sequence_by_chunk: dict[str, str],
    *,
    max_basins_per_pair: int = 4,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    grouped: dict[tuple[str, str], list[dict[str, object]]] = defaultdict(list)
    for row in basin_candidates:
        grouped[(str(row["chunk_id"]), str(row["state_pair"]))].append(row)

    for (chunk_id, state_pair), candidates in grouped.items():
        candidates = sorted(
            candidates,
            key=lambda row: (
                row_int(row["basin_rank"]),
                -row_float(row["rank_score"]),
                -row_float(row["diversity_score"]),
            ),
        )
        for ensemble_rank, row in enumerate(candidates[:max_basins_per_pair], start=1):
            rows.append(
                {
                    "ensemble_id": f"{safe_id(chunk_id)}__{safe_id(state_pair)}__basin_{row['basin_id']}",
                    "protein": row["protein"],
                    "chunk_id": chunk_id,
                    "accession": row["accession"],
                    "input_sequence": sequence_by_chunk.get(chunk_id, ""),
                    "context_imprint": row["context_imprint"],
                    "state_pair": state_pair,
                    "ensemble_rank": ensemble_rank,
                    "basin_id": row["basin_id"],
                    "basin_role": row["basin_role"],
                    "representative_state": row["representative_state"],
                    "representative_chunk": row["representative_chunk"],
                    "representative_basin_summary": row["representative_basin_summary"],
                    "occupancy_estimate": row["occupancy_estimate"],
                    "diversity_score": row["diversity_score"],
                    "context_plausibility": row["context_plausibility"],
                    "physical_plausibility": row["physical_plausibility"],
                    "rank_score": row["rank_score"],
                    "candidate_backbone_status": "torsion_basin_representative_only",
                    "next_sampler": "future_torsion_path_to_backbone_sampler",
                }
            )
    return rows


def build_sensitive_sites(
    summaries: list[dict[str, object]],
    nucleation_by_pair: dict[str, list[dict[str, str]]],
    ramapath_dir: Path,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for summary in summaries:
        state_pair = str(summary["state_pair"])
        chunk_id = str(summary["chunk_id"])
        map_path = Path(str(summary.get("ramapath_map_path", "")))
        if not map_path.exists():
            map_path = ramapath_dir / f"{safe_id(chunk_id + '__' + state_pair.replace('->', '__to__'))}_ramapath_map.csv"
        map_rows = read_csv(map_path)
        if not map_rows:
            continue
        top_positions: set[int] = set()
        for row in nucleation_by_pair.get(state_pair, [])[:3]:
            top_positions.update(parse_positions(row.get("affected_positions", "")))
        final_positions = parse_positions(map_rows[-1].get("residue_positions", ""))
        previous_positions: set[int] = set()
        for map_row in map_rows:
            positions = parse_positions(map_row.get("residue_positions", ""))
            new_positions = positions - previous_positions
            previous_positions.update(positions)
            order = row_int(map_row.get("propagation_order"), default=0)
            for position in sorted(positions):
                roles = []
                if position in top_positions:
                    roles.append("nucleation_residue")
                if position in new_positions and order > 0:
                    roles.append("propagation_residue")
                if position in final_positions and order >= max(0, len(map_rows) - 3):
                    roles.append("boundary_or_endpoint_residue")
                if row_float(map_row.get("mean_context_change_score"), default=0.0) >= 2.0:
                    roles.append("context_sensitive_residue")
                basin_summary = map_row.get("basin_summary", "")
                if "loop_or_boundary" in basin_summary or "turn_bridge" in basin_summary or "unknown" in basin_summary:
                    roles.append("ramachandran_boundary_candidate")
                if not roles:
                    continue
                rows.append(
                    {
                        "protein": summary["protein"],
                        "chunk_id": chunk_id,
                        "accession": summary["accession"],
                        "state_pair": state_pair,
                        "residue_position": position,
                        "sensitive_roles": ";".join(sorted(set(roles))),
                        "first_seen_order": order,
                        "chunk_uid": map_row.get("chunk_uid", ""),
                        "chunk_type": map_row.get("chunk_type", ""),
                        "activation": map_row.get("activation", ""),
                        "mean_torsion_displacement_deg": map_row.get("mean_torsion_displacement_deg", ""),
                        "mean_context_change_score": map_row.get("mean_context_change_score", ""),
                        "basin_summary": basin_summary,
                    }
                )
    dedup: dict[tuple[str, str, int, str], dict[str, object]] = {}
    for row in rows:
        key = (str(row["chunk_id"]), str(row["state_pair"]), row_int(row["residue_position"]), str(row["chunk_uid"]))
        existing = dedup.get(key)
        if existing is None or row_int(row["first_seen_order"]) < row_int(existing["first_seen_order"]):
            dedup[key] = row
    return sorted(dedup.values(), key=lambda row: (str(row["protein"]), str(row["state_pair"]), row_int(row["first_seen_order"]), row_int(row["residue_position"])))


def select_demo_rows(summaries: list[dict[str, object]], max_per_category: int = 3) -> list[dict[str, object]]:
    if not summaries:
        return []
    ordered = sorted(summaries, key=lambda row: -row_float(row["confidence_score"]))
    by_protein: dict[str, dict[str, object]] = {}
    for row in ordered:
        by_protein.setdefault(str(row["protein"]), row)

    demos: list[dict[str, object]] = []
    xcl = [row for row in summaries if row.get("protein") == "XCL1"]
    for row in sorted(xcl, key=lambda item: -row_float(item["confidence_score"]))[:2]:
        demos.append({**row, "demo_category": "known_switcher_xcl1"})

    strong = [row for row in ordered if row not in xcl][:max_per_category]
    for row in strong:
        demos.append({**row, "demo_category": "strong_candidate"})

    mid_index = len(ordered) // 2
    moderate_pool = ordered[max(0, mid_index - 8) : min(len(ordered), mid_index + 8)]
    for row in moderate_pool[:max_per_category]:
        demos.append({**row, "demo_category": "moderate_candidate"})

    weak = sorted(ordered, key=lambda row: row_float(row["confidence_score"]))[:max_per_category]
    for row in weak:
        demos.append({**row, "demo_category": "weak_or_control_like"})

    seen: set[tuple[str, str, str]] = set()
    unique: list[dict[str, object]] = []
    for row in demos:
        key = (str(row["protein"]), str(row["chunk_id"]), str(row["state_pair"]))
        if key in seen:
            continue
        seen.add(key)
        unique.append(row)
    return unique


def write_demo_artifacts(
    demo_rows: list[dict[str, object]],
    ensemble_candidates: list[dict[str, object]],
    sensitive_sites: list[dict[str, object]],
    out_dir: Path,
) -> None:
    demo_dir = out_dir / "demo_set"
    demo_dir.mkdir(parents=True, exist_ok=True)
    write_csv(demo_dir / "demo_manifest.csv", demo_rows)
    ensemble_by_pair = group_by([{key: str(value) for key, value in row.items()} for row in ensemble_candidates], "state_pair")
    sites_by_pair = group_by([{key: str(value) for key, value in row.items()} for row in sensitive_sites], "state_pair")

    for row in demo_rows:
        stem = safe_id(f"{row['protein']}__{row['state_pair']}")
        lines = [
            f"protein: {row['protein']}",
            f"category: {row['demo_category']}",
            f"chunk_id: {row['chunk_id']}",
            f"state_pair: {row['state_pair']}",
            f"confidence: {row['confidence_score']}",
            f"nucleation: {row['top_nucleation_chunk_type']} {row['top_nucleation_chunk']}",
            f"context_trigger: {row['strongest_context_trigger']} ({row['context_trigger_delta']})",
            "",
            "ranked ensemble candidates:",
        ]
        for candidate in ensemble_by_pair.get(str(row["state_pair"]), [])[:4]:
            lines.append(
                f"  {candidate['ensemble_rank']}. basin {candidate['basin_id']} "
                f"{candidate['basin_role']} occupancy={float(candidate['occupancy_estimate']):.3f} "
                f"diversity={float(candidate['diversity_score']):.3f}"
            )
        lines.append("")
        lines.append("transition-sensitive sites:")
        for site in sites_by_pair.get(str(row["state_pair"]), [])[:12]:
            lines.append(
                f"  {site['residue_position']}: {site['sensitive_roles']} "
                f"order={site['first_seen_order']} chunk={site['chunk_type']}"
            )
        (demo_dir / f"{stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_ensemble_layer(
    propagation_dir: Path,
    out_dir: Path,
    *,
    proteome_hits: Path | None = Path("data/proteome_search_full/human_proteome_foldswitch_hits.csv"),
    case_study_manifest: Path | None = Path("data/psibelius_case_studies/case_study_manifest.csv"),
    max_basins_per_pair: int = 4,
) -> dict[str, object]:
    nucleation = read_csv(propagation_dir / "nucleation_chunks.csv")
    cascades = read_csv(propagation_dir / "fold_switch_cascades.csv")
    perturb = read_csv(propagation_dir / "context_perturbation_analysis.csv")
    occupancy = read_csv(propagation_dir / "basin_occupancy_estimates.csv")
    nucleation_by_pair = group_by(nucleation, "state_pair")
    for rows in nucleation_by_pair.values():
        rows.sort(key=lambda row: row_int(row.get("rank"), default=999))
    perturb_by_pair = group_by(perturb, "state_pair")
    occupancy_by_pair = {
        (row.get("chunk_id", ""), row.get("state_pair", "")): row
        for row in occupancy
    }
    labels = load_label_map(proteome_hits, case_study_manifest)
    sequence_by_chunk = load_sequence_map(proteome_hits)

    out_dir.mkdir(parents=True, exist_ok=True)
    summaries = build_propagation_summary(cascades, nucleation_by_pair, perturb_by_pair, occupancy_by_pair, labels)
    basins = build_basin_candidates(summaries, occupancy_by_pair, propagation_dir / "ramapath_propagation_maps")
    ensembles = generate_ensemble_candidates(basins, sequence_by_chunk, max_basins_per_pair=max_basins_per_pair)
    sites = build_sensitive_sites(summaries, nucleation_by_pair, propagation_dir / "ramapath_propagation_maps")
    demos = select_demo_rows(summaries)

    write_csv(out_dir / "propagation_summary.csv", summaries)
    write_csv(out_dir / "basin_candidates.csv", basins)
    write_csv(out_dir / "ensemble_candidates.csv", ensembles)
    write_csv(out_dir / "transition_sensitive_sites.csv", sites)
    write_demo_artifacts(demos, ensembles, sites, out_dir)

    metadata = {
        "propagation_dir": str(propagation_dir),
        "summary_count": len(summaries),
        "basin_candidate_count": len(basins),
        "ensemble_candidate_count": len(ensembles),
        "transition_sensitive_site_count": len(sites),
        "demo_count": len(demos),
        "max_basins_per_pair": max_basins_per_pair,
        "note": "Graph-based Ganesha ensemble interface; representatives are torsion-basin candidates, not generated atomistic structures yet.",
    }
    (out_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")
    return metadata


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Convert chunk propagation outputs into first-pass Psibelius ensemble candidates.")
    parser.add_argument("--propagation-dir", type=Path, default=Path("data/psibelius_chunk_propagation"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/psibelius_ensemble_demo"))
    parser.add_argument("--proteome-hits", type=Path, default=Path("data/proteome_search_full/human_proteome_foldswitch_hits.csv"))
    parser.add_argument("--case-study-manifest", type=Path, default=Path("data/psibelius_case_studies/case_study_manifest.csv"))
    parser.add_argument("--max-basins-per-pair", type=int, default=4)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    metadata = build_ensemble_layer(
        args.propagation_dir,
        args.out_dir,
        proteome_hits=args.proteome_hits,
        case_study_manifest=args.case_study_manifest,
        max_basins_per_pair=args.max_basins_per_pair,
    )
    print(
        f"Done: {metadata['summary_count']} propagation summaries, "
        f"{metadata['ensemble_candidate_count']} ensemble candidates. Output: {args.out_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
