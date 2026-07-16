from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path


TARGET_PROTEINS = ("XCL1", "XRCC1", "SNCA", "BAX", "SNAP25")

DEFAULT_SAME_SEQUENCE_DIR = Path("data/peg_same_sequence_context_explorer")
DEFAULT_TRANSITION_ANCHOR_DIR = Path("data/peg_transition_anchor_atlas")
DEFAULT_TAXONOMY = Path("data/psibelius_generator_compression/generator_taxonomy.csv")
DEFAULT_OUT_DIR = Path("data/peg_multi_resolution_state_atlas")

BASINS = ("A", "B", "C", "D", "E")


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({name: row.get(name, "") for name in fieldnames})


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def row_float(row: dict[str, str], key: str, default: float = 0.0) -> float:
    value = row.get(key, "")
    if value in ("", None):
        return default
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return default
    if math.isnan(parsed) or math.isinf(parsed):
        return default
    return parsed


def row_bool(row: dict[str, str], key: str) -> bool:
    return str(row.get(key, "")).strip().lower() in {"true", "1", "yes", "y"}


def unique_join(values: object, limit: int = 24) -> str:
    if isinstance(values, str):
        return values
    seen: list[str] = []
    for value in values:
        text = str(value or "").strip()
        if not text:
            continue
        if text not in seen:
            seen.append(text)
    if len(seen) > limit:
        return ";".join(seen[:limit]) + f";...(+{len(seen) - limit})"
    return ";".join(seen)


def safe_name(value: object) -> str:
    text = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value or "").strip())
    return text.strip("_")[:80] or "unknown"


def protein_filter(row: dict[str, str]) -> bool:
    return row.get("protein") in TARGET_PROTEINS or row.get("protein_id") in TARGET_PROTEINS


def occupancy_vector(row: dict[str, str]) -> dict[str, float]:
    return {basin: row_float(row, f"occupancy_{basin}") for basin in BASINS}


def format_occupancy(vector: dict[str, float]) -> str:
    parts = [f"{basin}:{vector.get(basin, 0.0):.3f}" for basin in BASINS if vector.get(basin, 0.0) > 0]
    return ";".join(parts) or "none"


def dominant_basin(vector: dict[str, float], fallback: str = "") -> str:
    if any(value > 0 for value in vector.values()):
        return max(vector, key=lambda basin: vector[basin])
    return fallback


def load_taxonomy(path: Path) -> dict[str, dict[str, str]]:
    taxonomy: dict[str, dict[str, str]] = {}
    for row in read_csv(path):
        family = row.get("family_id", "")
        if not family or family in taxonomy:
            continue
        taxonomy[family] = {
            "family_name": row.get("family_name", ""),
            "subfamily_id": row.get("subfamily_id", ""),
            "subfamily_name": row.get("subfamily_name", ""),
            "generator_type": row.get("generator_type", ""),
            "torsion_class": row.get("torsion_class", ""),
            "secondary_class": row.get("secondary_class", ""),
            "contact_class": row.get("contact_class", ""),
            "context_class": row.get("context_class", ""),
            "representative_shard": row.get("representative_shard", ""),
        }
    return taxonomy


def node_rows(manifest: list[dict[str, str]]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for row in manifest:
        if not protein_filter(row):
            continue
        vector = occupancy_vector(row)
        basin = row.get("basin_label") or dominant_basin(vector)
        target_basin = row.get("target_basin_label") or row.get("basin_b") or ""
        rows.append(
            {
                "state_node_id": row.get("node_id", ""),
                "protein": row.get("protein", ""),
                "uniprot_id": row.get("uniprot_id", ""),
                "same_sequence_group_id": row.get("same_sequence_group_id", ""),
                "processed_segment": row.get("processed_segment", ""),
                "sequence_length": row.get("sequence_length", ""),
                "state_pair": row.get("state_pair", ""),
                "state_a": f"{row.get('state_a_pdb', '')}{row.get('state_a_chain', '')}",
                "state_b": f"{row.get('state_b_pdb', '')}{row.get('state_b_chain', '')}",
                "context_id": row.get("context_id", ""),
                "context_category": row.get("context_category", ""),
                "context_fingerprint": row.get("context_fingerprint", ""),
                "shard_id": row.get("shard_id", ""),
                "generator_family": row.get("generator_family", ""),
                "generator_family_name": row.get("generator_family_name", ""),
                "generator_subfamily": row.get("generator_subfamily", ""),
                "generator_context_feature": row.get("generator_context_feature", ""),
                "basin_label": basin,
                "target_basin_label": target_basin,
                "dominant_basin": dominant_basin(vector, basin),
                "occupancy_vector": format_occupancy(vector),
                "dominant_occupancy": max(vector.values()) if vector else 0.0,
                "torsion_signature": row.get("torsion_signature", ""),
                "secondary_structure_signature": row.get("secondary_structure_signature", ""),
                "contact_signature": row.get("contact_signature", ""),
                "ramapath_signature": row.get("ramapath_signature", ""),
                "source_status": row.get("source_status", ""),
            }
        )
    return rows


def edge_rows(edges: list[dict[str, str]]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for row in edges:
        if not protein_filter(row):
            continue
        family_a = row.get("family_a", "")
        family_b = row.get("family_b", "")
        basin_a = row.get("basin_a", "")
        basin_b = row.get("basin_b", "")
        family_shift = row_bool(row, "generator_family_shift") or family_a != family_b
        basin_shift = row_bool(row, "basin_shift") or basin_a != basin_b
        changed = []
        if family_shift:
            changed.append("generator_family_shift")
        if row_bool(row, "generator_subfamily_shift"):
            changed.append("subfamily_shift")
        if basin_shift:
            changed.append("basin_shift")
        if row_float(row, "context_delta_score") >= 0.35:
            changed.append("large_context_delta")
        if row_float(row, "ramapath_delta") >= 0.5:
            changed.append("large_ramapath_delta")
        bridge_family = family_b if family_shift else ""
        rows.append(
            {
                "edge_id": row.get("pair_id", ""),
                "same_sequence_group_id": row.get("same_sequence_group_id", ""),
                "protein": row.get("protein", ""),
                "uniprot_id": row.get("uniprot_id", ""),
                "source_state_node": row.get("node_a", ""),
                "target_state_node": row.get("node_b", ""),
                "context_a": row.get("context_a", ""),
                "context_b": row.get("context_b", ""),
                "context_category_a": row.get("context_category_a", ""),
                "context_category_b": row.get("context_category_b", ""),
                "source_shard": row.get("shard_a", ""),
                "target_shard": row.get("shard_b", ""),
                "source_family": family_a,
                "target_family": family_b,
                "source_subfamily": row.get("subfamily_a", ""),
                "target_subfamily": row.get("subfamily_b", ""),
                "source_basin": basin_a,
                "target_basin": basin_b,
                "retained_family": str(family_a == family_b),
                "gained_family": family_b if family_shift else "",
                "lost_family": family_a if family_shift else "",
                "bridge_family": bridge_family,
                "branch_family": "",
                "family_shift": str(family_shift),
                "basin_shift": str(basin_shift),
                "occupancy_shift": row_float(row, "occupancy_shift"),
                "shard_delta": row_float(row, "shard_delta"),
                "secondary_structure_delta": row_float(row, "secondary_structure_delta"),
                "contact_map_delta": row_float(row, "contact_map_delta"),
                "ramapath_delta": row_float(row, "ramapath_delta"),
                "context_delta_score": row_float(row, "context_delta_score"),
                "edge_score": row_float(row, "edge_score"),
                "transition_interpretation": row.get("transition_interpretation", ""),
                "shift_components": ";".join(changed) or "retained_or_low_delta",
            }
        )
    return rows


def classify_family(
    protein: str,
    family: str,
    node_count: int,
    total_nodes: int,
    basin_count: int,
    context_count: int,
    family_shift_edges: int,
    retained_edges: int,
    high_delta_edges: int,
    connected_families: set[str],
) -> tuple[str, str, float]:
    node_fraction = node_count / max(1, total_nodes)
    edge_total = family_shift_edges + retained_edges
    shift_fraction = family_shift_edges / max(1, edge_total)
    bridge_score = 0.35 * shift_fraction + 0.25 * min(1.0, high_delta_edges / 10.0)
    bridge_score += 0.2 * min(1.0, len(connected_families) / 3.0)
    bridge_score += 0.2 * min(1.0, context_count / 8.0)

    if node_fraction >= 0.45 and retained_edges >= family_shift_edges:
        return "basin shard", "high node occupancy with mostly retained family edges", bridge_score
    if basin_count >= 3 or (len(connected_families) >= 2 and context_count >= 4 and high_delta_edges > 0):
        return "branch-state shard", "connects multiple family neighborhoods across several contexts", bridge_score
    if bridge_score >= 0.45 or (family_shift_edges >= 3 and high_delta_edges > 0):
        return "bridge shard", "frequent family-shift participation with context or ramapath deltas", bridge_score
    if node_fraction <= 0.12 and family_shift_edges <= 2:
        return "transient shard", "rarely observed in the state graph", bridge_score
    return "ambiguous shard", "mixed basin and transition evidence", bridge_score


def build_family_profiles(
    nodes: list[dict[str, object]],
    edges: list[dict[str, object]],
    taxonomy: dict[str, dict[str, str]],
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    nodes_by_protein = defaultdict(list)
    for node in nodes:
        nodes_by_protein[str(node["protein"])].append(node)

    edge_stats: dict[tuple[str, str], dict[str, object]] = defaultdict(
        lambda: {
            "family_shift_edges": 0,
            "retained_edges": 0,
            "high_delta_edges": 0,
            "connected_families": set(),
            "edge_ids": [],
        }
    )
    for edge in edges:
        protein = str(edge["protein"])
        source = str(edge["source_family"])
        target = str(edge["target_family"])
        high_delta = (
            float(edge["context_delta_score"]) >= 0.35
            or float(edge["ramapath_delta"]) >= 0.5
            or float(edge["occupancy_shift"]) >= 0.08
        )
        for family, other in ((source, target), (target, source)):
            if not family:
                continue
            stats = edge_stats[(protein, family)]
            stats["edge_ids"].append(edge["edge_id"])
            if source == target:
                stats["retained_edges"] += 1
            else:
                stats["family_shift_edges"] += 1
                if other:
                    stats["connected_families"].add(other)
            if high_delta:
                stats["high_delta_edges"] += 1

    profiles: list[dict[str, object]] = []
    classifications: list[dict[str, object]] = []

    for protein, protein_nodes in sorted(nodes_by_protein.items()):
        total_nodes = len(protein_nodes)
        by_family = defaultdict(list)
        for node in protein_nodes:
            family = str(node.get("generator_family", ""))
            if family:
                by_family[family].append(node)

        for family, family_nodes in sorted(by_family.items()):
            basins = {str(node.get("basin_label", "")) for node in family_nodes if node.get("basin_label")}
            contexts = {str(node.get("context_id", "")) for node in family_nodes if node.get("context_id")}
            shards = {str(node.get("shard_id", "")) for node in family_nodes if node.get("shard_id")}
            subfamilies = {str(node.get("generator_subfamily", "")) for node in family_nodes if node.get("generator_subfamily")}
            occupancies = [float(node.get("dominant_occupancy", 0.0) or 0.0) for node in family_nodes]
            basin_occupancy = defaultdict(list)
            for node in family_nodes:
                vector_text = str(node.get("occupancy_vector", ""))
                for piece in vector_text.split(";"):
                    if ":" not in piece:
                        continue
                    basin, value = piece.split(":", 1)
                    try:
                        basin_occupancy[basin].append(float(value))
                    except ValueError:
                        pass
            state_specific = ";".join(
                f"{basin}:{sum(vals) / max(1, len(vals)):.3f}" for basin, vals in sorted(basin_occupancy.items())
            )

            stats = edge_stats[(protein, family)]
            role, reason, bridge_score = classify_family(
                protein=protein,
                family=family,
                node_count=len(family_nodes),
                total_nodes=total_nodes,
                basin_count=len(basins),
                context_count=len(contexts),
                family_shift_edges=int(stats["family_shift_edges"]),
                retained_edges=int(stats["retained_edges"]),
                high_delta_edges=int(stats["high_delta_edges"]),
                connected_families=set(stats["connected_families"]),
            )
            tax = taxonomy.get(family, {})
            common_node = Counter(str(node.get("state_pair", "")) for node in family_nodes).most_common(1)
            profile = {
                "protein": protein,
                "uniprot_id": family_nodes[0].get("uniprot_id", ""),
                "generator_family": family,
                "generator_family_name": family_nodes[0].get("generator_family_name", "") or tax.get("family_name", ""),
                "generator_subfamilies": unique_join(subfamilies),
                "shard_ids": unique_join(shards),
                "dominant_state_pair": common_node[0][0] if common_node else "",
                "basin_labels": unique_join(sorted(basins)),
                "context_ids": unique_join(sorted(contexts)),
                "state_node_count": len(family_nodes),
                "state_node_fraction": f"{len(family_nodes) / max(1, total_nodes):.6f}",
                "family_shift_edges": stats["family_shift_edges"],
                "retained_edges": stats["retained_edges"],
                "high_delta_edges": stats["high_delta_edges"],
                "connected_families": unique_join(sorted(stats["connected_families"])),
                "unique_basin_count": len(basins),
                "unique_context_count": len(contexts),
                "mean_dominant_occupancy": f"{sum(occupancies) / max(1, len(occupancies)):.6f}",
                "max_dominant_occupancy": f"{max(occupancies) if occupancies else 0.0:.6f}",
                "state_specific_shard_occupancy": state_specific,
                "state_role": role,
                "classification_reason": reason,
                "bridge_score": f"{bridge_score:.6f}",
            }
            profiles.append(profile)
            classifications.append(
                {
                    "protein": protein,
                    "uniprot_id": profile["uniprot_id"],
                    "generator_family": family,
                    "generator_family_name": profile["generator_family_name"],
                    "classification": role,
                    "classification_reason": reason,
                    "state_node_count": len(family_nodes),
                    "state_node_fraction": profile["state_node_fraction"],
                    "unique_basin_count": len(basins),
                    "unique_context_count": len(contexts),
                    "family_shift_edges": stats["family_shift_edges"],
                    "retained_edges": stats["retained_edges"],
                    "high_delta_edges": stats["high_delta_edges"],
                    "connected_families": profile["connected_families"],
                    "bridge_score": profile["bridge_score"],
                }
            )
    return profiles, classifications


def detect_branch_candidates(
    nodes: list[dict[str, object]],
    edges: list[dict[str, object]],
    classifications: list[dict[str, object]],
) -> list[dict[str, object]]:
    nodes_by_protein = defaultdict(list)
    edges_by_protein = defaultdict(list)
    classes_by_protein = defaultdict(list)
    for node in nodes:
        nodes_by_protein[str(node["protein"])].append(node)
    for edge in edges:
        edges_by_protein[str(edge["protein"])].append(edge)
    for row in classifications:
        classes_by_protein[str(row["protein"])].append(row)

    candidates: list[dict[str, object]] = []
    for protein in sorted(nodes_by_protein):
        families = {str(node.get("generator_family", "")) for node in nodes_by_protein[protein] if node.get("generator_family")}
        basins = {str(node.get("basin_label", "")) for node in nodes_by_protein[protein] if node.get("basin_label")}
        transition_pairs = Counter(
            f"{edge['source_family']}->{edge['target_family']}"
            for edge in edges_by_protein[protein]
            if edge.get("source_family") and edge.get("target_family") and edge.get("source_family") != edge.get("target_family")
        )
        branch_families = [
            row["generator_family"]
            for row in classes_by_protein[protein]
            if row.get("classification") == "branch-state shard"
        ]
        bridge_families = [
            row["generator_family"]
            for row in classes_by_protein[protein]
            if row.get("classification") in {"bridge shard", "branch-state shard"}
        ]
        small_moves = [
            edge
            for edge in edges_by_protein[protein]
            if float(edge.get("shard_delta", 0.0) or 0.0) <= 0.08
            and float(edge.get("context_delta_score", 0.0) or 0.0) >= 0.25
            and str(edge.get("source_family", "")) != str(edge.get("target_family", ""))
        ]
        branch_score = 0.0
        branch_score += min(1.0, max(0, len(families) - 2) / 3.0) * 0.35
        branch_score += min(1.0, len(branch_families) / 2.0) * 0.25
        branch_score += min(1.0, len(transition_pairs) / 4.0) * 0.2
        branch_score += min(1.0, len(small_moves) / 10.0) * 0.2
        if len(families) >= 3 or branch_families or small_moves:
            candidates.append(
                {
                    "protein": protein,
                    "uniprot_id": nodes_by_protein[protein][0].get("uniprot_id", ""),
                    "state_node_count": len(nodes_by_protein[protein]),
                    "generator_family_count": len(families),
                    "basin_count": len(basins),
                    "distinct_transition_pairs": len(transition_pairs),
                    "branch_state_families": unique_join(branch_families),
                    "bridge_families": unique_join(bridge_families),
                    "top_transition_pairs": unique_join([pair for pair, _ in transition_pairs.most_common(8)]),
                    "small_move_edge_count": len(small_moves),
                    "branch_score": f"{branch_score:.6f}",
                    "three_state_call": "candidate_branch_or_third_state" if branch_score >= 0.45 else "weak_branch_hint",
                    "interpretation": branch_interpretation(protein, len(families), len(branch_families), len(small_moves)),
                }
            )
    return sorted(candidates, key=lambda row: float(row["branch_score"]), reverse=True)


def branch_interpretation(protein: str, family_count: int, branch_count: int, small_move_count: int) -> str:
    if branch_count > 0:
        return "state graph contains family neighborhoods that connect multiple basins or contexts"
    if family_count >= 3 and small_move_count > 0:
        return "three or more shard families are reachable with small shard-space moves under context change"
    if family_count >= 3:
        return "three or more shard families observed; branch remains context-dependent"
    return "limited branch evidence"


def apply_branch_labels_to_edges(
    edges: list[dict[str, object]],
    classifications: list[dict[str, object]],
) -> None:
    branch_families = {
        (str(row.get("protein", "")), str(row.get("generator_family", "")))
        for row in classifications
        if row.get("classification") == "branch-state shard"
    }
    for edge in edges:
        protein = str(edge.get("protein", ""))
        labels: list[str] = []
        source = str(edge.get("source_family", ""))
        target = str(edge.get("target_family", ""))
        if (protein, source) in branch_families:
            labels.append(source)
        if target != source and (protein, target) in branch_families:
            labels.append(target)
        edge["branch_family"] = unique_join(labels)


def annotate_anchors(
    candidates: list[dict[str, str]],
    distance_atlas: list[dict[str, str]],
    intersections: list[dict[str, str]],
    generator_links: list[dict[str, str]],
) -> list[dict[str, object]]:
    intersection_keys = set()
    ace_support_by_key: dict[tuple[str, str, str], dict[str, str]] = {}
    for row in intersections:
        if not protein_filter(row):
            continue
        key = (row.get("candidate_id", ""), row.get("sequence_i", ""), row.get("sequence_j", ""))
        intersection_keys.add(key)
        ace_support_by_key[key] = row

    link_by_key: dict[tuple[str, str, str], dict[str, str]] = {}
    for row in generator_links:
        if not protein_filter(row):
            continue
        key = (row.get("candidate_id", ""), row.get("sequence_i", ""), row.get("sequence_j", ""))
        link_by_key[key] = row

    candidate_rows: dict[tuple[str, str, str], dict[str, str]] = {}
    for row in distance_atlas:
        if not protein_filter(row):
            continue
        key = (row.get("candidate_id", ""), row.get("sequence_i", ""), row.get("sequence_j", ""))
        candidate_rows[key] = row
    annotations: list[dict[str, object]] = []
    for row in candidates:
        if not protein_filter(row):
            continue
        key = (row.get("candidate_id", ""), row.get("sequence_i", ""), row.get("sequence_j", ""))
        candidate_rows[key] = {**candidate_rows.get(key, {}), **row}

    for key, row in candidate_rows.items():
        link = link_by_key.get(key, {})
        ace = ace_support_by_key.get(key, {})
        distance_class = row.get("distance_class", "")
        anchor_class = row.get("anchor_class", "") or "gremlin_distance_atlas_only"
        state_annotation_score = row.get("transition_anchor_score", "") or row.get("gremlin_zscore", "")
        state_support = classify_anchor_state_support(distance_class, anchor_class, row_float(row, "abs_distance_change"))
        annotations.append(
            {
                "candidate_id": row.get("candidate_id", ""),
                "protein": row.get("protein_id", ""),
                "uniprot_id": row.get("uniprot_id", ""),
                "sequence_i": row.get("sequence_i", ""),
                "sequence_j": row.get("sequence_j", ""),
                "uniprot_i": row.get("uniprot_i", ""),
                "uniprot_j": row.get("uniprot_j", ""),
                "gremlin_rank": row.get("gremlin_rank", ""),
                "gremlin_zscore": row.get("gremlin_zscore", ""),
                "ace_support": "True" if key in intersection_keys else "False",
                "ace_match_mode": row.get("ace_match_mode", "") or ace.get("ace_match_mode", ""),
                "ace_zscore": ace.get("ace_zscore", ""),
                "state_a_ca_distance": row.get("state_a_ca_distance", ""),
                "state_b_ca_distance": row.get("state_b_ca_distance", ""),
                "abs_distance_change": row.get("abs_distance_change", ""),
                "distance_class": distance_class,
                "fold_switch_region_class": row.get("fold_switch_region_class", ""),
                "transition_anchor_score": row.get("transition_anchor_score", ""),
                "state_annotation_score": state_annotation_score,
                "anchor_class": anchor_class,
                "state_graph_annotation": state_support,
                "source_family": first_transition_part(link.get("transition_family_pair", ""), 0),
                "target_family": first_transition_part(link.get("transition_family_pair", ""), 1),
                "precursor_family": link.get("precursor_family", ""),
                "generator_family_evidence": link.get("generator_family", ""),
                "novelty_class": link.get("novelty_class", ""),
            }
        )
    return sorted(
        annotations,
        key=lambda row: (str(row["protein"]), -row_float({"score": str(row["state_annotation_score"])}, "score")),
    )


def first_transition_part(value: str, index: int) -> str:
    parts = str(value or "").split("->")
    if len(parts) > index:
        return parts[index]
    return ""


def classify_anchor_state_support(distance_class: str, anchor_class: str, distance_change: float) -> str:
    if anchor_class in {"high_confidence_transition_anchor", "possible_distal_transition_anchor"}:
        if distance_class in {"close_far", "far_close"} or distance_change >= 6.0:
            return "transition-specific bridge support"
        if distance_class == "far_far":
            return "distal transition-supporting anchor"
    if distance_class == "close_close" and distance_change < 4.0:
        return "fold-1/fold-2 retained structural contact"
    if distance_class in {"close_far", "far_close"}:
        return "state-selective contact"
    if distance_class == "far_far":
        return "nonlocal candidate bridge"
    return "ambiguous state annotation"


def build_reports(
    out_dir: Path,
    nodes: list[dict[str, object]],
    edges: list[dict[str, object]],
    profiles: list[dict[str, object]],
    classifications: list[dict[str, object]],
    anchors: list[dict[str, object]],
    branch_candidates: list[dict[str, object]],
) -> None:
    reports_dir = out_dir / "reports"
    nodes_by_protein = group_by(nodes, "protein")
    edges_by_protein = group_by(edges, "protein")
    profiles_by_protein = group_by(profiles, "protein")
    classes_by_protein = group_by(classifications, "protein")
    anchors_by_protein = group_by(anchors, "protein")
    branch_by_protein = {row["protein"]: row for row in branch_candidates}

    for protein in TARGET_PROTEINS:
        protein_nodes = nodes_by_protein.get(protein, [])
        protein_edges = edges_by_protein.get(protein, [])
        protein_profiles = profiles_by_protein.get(protein, [])
        protein_classes = classes_by_protein.get(protein, [])
        protein_anchors = anchors_by_protein.get(protein, [])
        title = protein_report_title(protein)
        lines = [
            f"# {protein} multi-resolution shard-state summary",
            "",
            title,
            "",
            "## State graph",
            "",
            f"- Observed state nodes: {len(protein_nodes)}",
            f"- Same-sequence state edges: {len(protein_edges)}",
            f"- Generator families: {len({p.get('generator_family') for p in protein_profiles})}",
            f"- Basin labels: {unique_join(sorted({str(n.get('basin_label', '')) for n in protein_nodes if n.get('basin_label')}))}",
            "",
            "## Main shard families",
            "",
        ]
        top_profiles = sorted(
            protein_profiles,
            key=lambda row: (float(row.get("state_node_fraction", 0) or 0), float(row.get("bridge_score", 0) or 0)),
            reverse=True,
        )[:6]
        if top_profiles:
            for row in top_profiles:
                lines.append(
                    f"- {row.get('generator_family')}: {row.get('state_role')} "
                    f"({row.get('state_node_count')} nodes, basins {row.get('basin_labels')}, "
                    f"contexts {row.get('unique_context_count')})"
                )
        else:
            lines.append("- No state-shard evidence found.")
        lines.extend(["", "## Basin / bridge classification", ""])
        for row in sorted(protein_classes, key=lambda item: float(item.get("bridge_score", 0) or 0), reverse=True)[:6]:
            lines.append(
                f"- {row.get('classification')}: {row.get('generator_family')} "
                f"- {row.get('classification_reason')}"
            )
        branch = branch_by_protein.get(protein)
        lines.extend(["", "## Third-state / branch-state signal", ""])
        if branch:
            lines.append(
                f"- {branch.get('three_state_call')} with branch score {branch.get('branch_score')}: "
                f"{branch.get('interpretation')}"
            )
            lines.append(f"- Bridge families: {branch.get('bridge_families') or 'none'}")
            lines.append(f"- Small move edges: {branch.get('small_move_edge_count')}")
        else:
            lines.append("- No third-state branch signal above the reporting threshold.")
        lines.extend(["", "## ACE / GREMLIN annotations", ""])
        for row in sorted(
            protein_anchors,
            key=lambda item: float(item.get("state_annotation_score", 0) or 0),
            reverse=True,
        )[:8]:
            score = row.get("transition_anchor_score") or row.get("state_annotation_score")
            lines.append(
                f"- residues {row.get('sequence_i')}->{row.get('sequence_j')}: "
                f"{row.get('state_graph_annotation')} "
                f"(score {score}, {row.get('distance_class')}, "
                f"ACE={row.get('ace_support')})"
            )
        if not protein_anchors:
            lines.append("- No ACE/GREMLIN anchor annotations found.")
        lines.extend(["", "## Readout", ""])
        lines.append(protein_readout(protein, branch, protein_classes, protein_anchors))
        write_text(reports_dir / f"{safe_name(protein).lower()}_state_atlas_report.md", "\n".join(lines) + "\n")

    write_text(out_dir / "shard_state_classification_report.md", classification_report(classifications))
    write_text(out_dir / "three_state_report.md", three_state_report(branch_candidates))


def group_by(rows: list[dict[str, object]], key: str) -> dict[str, list[dict[str, object]]]:
    grouped: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        grouped[str(row.get(key, ""))].append(row)
    return grouped


def protein_report_title(protein: str) -> str:
    titles = {
        "XCL1": "Positive control: expected to show a clear two-basin switch with bridge/transition anchors.",
        "XRCC1": "Clean anchor-like candidate: expected to concentrate evidence around a small number of transition anchors.",
        "SNCA": "Intermediate-state rich candidate: expected to show many context-conditioned shard neighborhoods.",
        "BAX": "Near-neighbor comparison: useful for separating true switching from context-sensitive structural variation.",
        "SNAP25": "Ensemble-heavy case: expected to be state-rich and potentially less cleanly two-state.",
    }
    return titles.get(protein, "")


def protein_readout(
    protein: str,
    branch: dict[str, object] | None,
    classes: list[dict[str, object]],
    anchors: list[dict[str, object]],
) -> str:
    bridge_count = sum(1 for row in classes if row.get("classification") in {"bridge shard", "branch-state shard"})
    top_anchor = max((float(row.get("state_annotation_score", 0) or 0) for row in anchors), default=0.0)
    if protein == "XCL1":
        return "XCL1 behaves as the control: interpret retained basin shards as the two known folds and bridge shards as switch-region route markers."
    if protein == "XRCC1":
        return "XRCC1 is strongest when high-scoring ACE/GREMLIN anchors align with a small bridge-family set rather than a broad branch graph."
    if protein == "SNCA":
        return "SNCA should be treated as an ensemble/branch candidate when multiple bridge families coexist with moderate anchor support."
    if protein == "BAX":
        return "BAX is most useful as a near-neighbor comparator: strong state calls should require bridge evidence beyond retained structural contacts."
    if protein == "SNAP25":
        return "SNAP25 is likely state-rich: broad bridge evidence is more informative than a single exact two-fold path."
    if branch and bridge_count and top_anchor:
        return "Small shard-family moves have enough support to justify candidate branch-state follow-up."
    return "Evidence remains observation-level and should be interpreted as shard-state support, not a final fold assignment."


def classification_report(classifications: list[dict[str, object]]) -> str:
    counts = Counter(str(row.get("classification", "")) for row in classifications)
    by_protein = defaultdict(Counter)
    for row in classifications:
        by_protein[str(row.get("protein", ""))][str(row.get("classification", ""))] += 1
    lines = ["# Shard-state classification report", "", "## Overall counts", ""]
    for label, count in counts.most_common():
        lines.append(f"- {label}: {count}")
    lines.extend(["", "## Protein-level pattern", ""])
    for protein in TARGET_PROTEINS:
        counter = by_protein.get(protein, Counter())
        parts = [f"{label}={count}" for label, count in counter.most_common()]
        lines.append(f"- {protein}: {', '.join(parts) if parts else 'no classified families'}")
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "These labels are observation-level calls from same-sequence shard/context evidence. "
            "A basin shard is repeatedly occupied and retained. A bridge shard participates in "
            "family-changing state edges. A branch-state shard connects multiple neighborhoods "
            "or basins and is the main third-state candidate signal.",
        ]
    )
    return "\n".join(lines) + "\n"


def three_state_report(candidates: list[dict[str, object]]) -> str:
    lines = ["# Three-state / branch-state report", ""]
    if not candidates:
        lines.append("No branch-state candidates were detected.")
        return "\n".join(lines) + "\n"
    lines.append("## Ranked candidates")
    lines.append("")
    for row in candidates:
        lines.append(
            f"- {row.get('protein')}: {row.get('three_state_call')} "
            f"(score {row.get('branch_score')}, families {row.get('generator_family_count')}, "
            f"small moves {row.get('small_move_edge_count')})"
        )
        lines.append(f"  Bridge families: {row.get('bridge_families') or 'none'}")
    lines.extend(
        [
            "",
            "## Caveat",
            "",
            "A branch call means the observed shard graph supports a third neighborhood or intermediate route. "
            "It is not yet an experimentally confirmed third fold.",
        ]
    )
    return "\n".join(lines) + "\n"


def write_run_metadata(out_dir: Path, counts: dict[str, object]) -> None:
    metadata = {
        "mission": "multi_resolution_shard_state_atlas",
        "target_proteins": list(TARGET_PROTEINS),
        "inputs": {
            "same_sequence_context_explorer": str(DEFAULT_SAME_SEQUENCE_DIR),
            "transition_anchor_atlas": str(DEFAULT_TRANSITION_ANCHOR_DIR),
            "generator_taxonomy": str(DEFAULT_TAXONOMY),
        },
        "counts": counts,
        "note": "State calls are observation-level, not fixed structural truth.",
    }
    write_text(out_dir / "run_metadata.json", json.dumps(metadata, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a multi-resolution shard-state atlas for PEG validation proteins.")
    parser.add_argument("--same-sequence-dir", type=Path, default=DEFAULT_SAME_SEQUENCE_DIR)
    parser.add_argument("--transition-anchor-dir", type=Path, default=DEFAULT_TRANSITION_ANCHOR_DIR)
    parser.add_argument("--taxonomy", type=Path, default=DEFAULT_TAXONOMY)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    same_sequence_dir: Path = args.same_sequence_dir
    transition_anchor_dir: Path = args.transition_anchor_dir

    manifest = read_csv(same_sequence_dir / "same_sequence_shard_manifest.csv")
    graph_edges = read_csv(same_sequence_dir / "same_sequence_shard_graph_edges.csv")
    if not graph_edges:
        graph_edges = read_csv(same_sequence_dir / "same_sequence_shard_pairs.csv")
    taxonomy = load_taxonomy(args.taxonomy)

    nodes = node_rows(manifest)
    edges = edge_rows(graph_edges)
    profiles, classifications = build_family_profiles(nodes, edges, taxonomy)
    branch_candidates = detect_branch_candidates(nodes, edges, classifications)
    apply_branch_labels_to_edges(edges, classifications)

    anchors = annotate_anchors(
        candidates=read_csv(transition_anchor_dir / "transition_anchor_candidates.csv"),
        distance_atlas=read_csv(transition_anchor_dir / "inverted_coupling_distance_atlas.csv"),
        intersections=read_csv(transition_anchor_dir / "ace_gremlin_intersection.csv"),
        generator_links=read_csv(transition_anchor_dir / "transition_anchor_generator_links.csv"),
    )

    write_csv(out_dir / "state_shard_profiles.csv", profiles, STATE_PROFILE_FIELDS)
    write_csv(out_dir / "state_transition_graph.csv", nodes, STATE_GRAPH_FIELDS)
    write_csv(out_dir / "state_transition_edges.csv", edges, STATE_EDGE_FIELDS)
    write_csv(out_dir / "shard_state_classification.csv", classifications, CLASSIFICATION_FIELDS)
    write_csv(out_dir / "three_state_candidates.csv", branch_candidates, THREE_STATE_FIELDS)
    write_csv(out_dir / "ace_gremlin_state_annotations.csv", anchors, ACE_GREMLIN_FIELDS)

    build_reports(out_dir, nodes, edges, profiles, classifications, anchors, branch_candidates)

    write_run_metadata(
        out_dir,
        {
            "state_nodes": len(nodes),
            "state_edges": len(edges),
            "state_shard_profiles": len(profiles),
            "classified_families": len(classifications),
            "three_state_candidates": len(branch_candidates),
            "ace_gremlin_annotations": len(anchors),
        },
    )
    print(
        json.dumps(
            {
                "out_dir": str(out_dir),
                "state_nodes": len(nodes),
                "state_edges": len(edges),
                "state_shard_profiles": len(profiles),
                "classified_families": len(classifications),
                "three_state_candidates": len(branch_candidates),
                "ace_gremlin_annotations": len(anchors),
            },
            indent=2,
        )
    )


STATE_PROFILE_FIELDS = [
    "protein",
    "uniprot_id",
    "generator_family",
    "generator_family_name",
    "generator_subfamilies",
    "shard_ids",
    "dominant_state_pair",
    "basin_labels",
    "context_ids",
    "state_node_count",
    "state_node_fraction",
    "family_shift_edges",
    "retained_edges",
    "high_delta_edges",
    "connected_families",
    "unique_basin_count",
    "unique_context_count",
    "mean_dominant_occupancy",
    "max_dominant_occupancy",
    "state_specific_shard_occupancy",
    "state_role",
    "classification_reason",
    "bridge_score",
]

STATE_GRAPH_FIELDS = [
    "state_node_id",
    "protein",
    "uniprot_id",
    "same_sequence_group_id",
    "processed_segment",
    "sequence_length",
    "state_pair",
    "state_a",
    "state_b",
    "context_id",
    "context_category",
    "context_fingerprint",
    "shard_id",
    "generator_family",
    "generator_family_name",
    "generator_subfamily",
    "generator_context_feature",
    "basin_label",
    "target_basin_label",
    "dominant_basin",
    "occupancy_vector",
    "dominant_occupancy",
    "torsion_signature",
    "secondary_structure_signature",
    "contact_signature",
    "ramapath_signature",
    "source_status",
]

STATE_EDGE_FIELDS = [
    "edge_id",
    "same_sequence_group_id",
    "protein",
    "uniprot_id",
    "source_state_node",
    "target_state_node",
    "context_a",
    "context_b",
    "context_category_a",
    "context_category_b",
    "source_shard",
    "target_shard",
    "source_family",
    "target_family",
    "source_subfamily",
    "target_subfamily",
    "source_basin",
    "target_basin",
    "retained_family",
    "gained_family",
    "lost_family",
    "bridge_family",
    "branch_family",
    "family_shift",
    "basin_shift",
    "occupancy_shift",
    "shard_delta",
    "secondary_structure_delta",
    "contact_map_delta",
    "ramapath_delta",
    "context_delta_score",
    "edge_score",
    "transition_interpretation",
    "shift_components",
]

CLASSIFICATION_FIELDS = [
    "protein",
    "uniprot_id",
    "generator_family",
    "generator_family_name",
    "classification",
    "classification_reason",
    "state_node_count",
    "state_node_fraction",
    "unique_basin_count",
    "unique_context_count",
    "family_shift_edges",
    "retained_edges",
    "high_delta_edges",
    "connected_families",
    "bridge_score",
]

THREE_STATE_FIELDS = [
    "protein",
    "uniprot_id",
    "state_node_count",
    "generator_family_count",
    "basin_count",
    "distinct_transition_pairs",
    "branch_state_families",
    "bridge_families",
    "top_transition_pairs",
    "small_move_edge_count",
    "branch_score",
    "three_state_call",
    "interpretation",
]

ACE_GREMLIN_FIELDS = [
    "candidate_id",
    "protein",
    "uniprot_id",
    "sequence_i",
    "sequence_j",
    "uniprot_i",
    "uniprot_j",
    "gremlin_rank",
    "gremlin_zscore",
    "ace_support",
    "ace_match_mode",
    "ace_zscore",
    "state_a_ca_distance",
    "state_b_ca_distance",
    "abs_distance_change",
    "distance_class",
    "fold_switch_region_class",
    "transition_anchor_score",
    "state_annotation_score",
    "anchor_class",
    "state_graph_annotation",
    "source_family",
    "target_family",
    "precursor_family",
    "generator_family_evidence",
    "novelty_class",
]


if __name__ == "__main__":
    main()
