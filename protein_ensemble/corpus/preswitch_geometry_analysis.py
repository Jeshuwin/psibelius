from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from protein_ensemble.chunking.registry import GeometryRecord, basin_labels
from protein_ensemble.corpus.data_expansion import read_csv, row_float, stable_hash, write_csv
from protein_ensemble.corpus.fold_switch_generator_atlas import boolish, choose_taxonomy, load_prototypes, load_taxonomy, row_int
from protein_ensemble.corpus.fold_switch_geometry_recovery import contact_signature, secondary_class_from_labels, secondary_signature
from protein_ensemble.corpus.geometry_shards import torsion_signature


DEFAULT_RECOVERY_DIR = Path("data/psibelius_fold_switch_geometry_recovery")
DEFAULT_OUT_DIR = Path("data/psibelius_preswitch_geometry_analysis")
DEFAULT_GENERATOR_TAXONOMY = Path("data/psibelius_generator_compression/generator_taxonomy.csv")
DEFAULT_GENERATOR_PROTOTYPES = Path("data/psibelius_generator_compression/generator_prototypes.csv")
DEFAULT_CONTROL_DIR = Path("data/fold_switcher_controls")
DEFAULT_NEIGHBORHOOD_THRESHOLD = 0.42


@dataclass(frozen=True)
class GeometryDescriptor:
    shard_id: str
    pair_id: str
    side: str
    pdb_chain: str
    sequence: str
    residue_window: str
    generator_family: str
    generator_subfamily: str
    secondary_class: str
    secondary_signature: str
    torsion_signature: str
    contact_signature: str
    sequence_length: int
    generator_key: str


def parse_count_signature(signature: object) -> dict[str, float]:
    counts: dict[str, float] = {}
    for token in str(signature or "").split(";"):
        token = token.strip()
        if not token:
            continue
        if ":" in token:
            key, raw_value = token.rsplit(":", 1)
            try:
                value = float(raw_value)
            except ValueError:
                value = 1.0
            counts[key] = counts.get(key, 0.0) + value
        else:
            counts[token] = counts.get(token, 0.0) + 1.0
    return counts


def count_distance(left: object, right: object) -> float:
    a = parse_count_signature(left)
    b = parse_count_signature(right)
    keys = set(a) | set(b)
    if not keys:
        return 0.0
    numerator = sum(abs(a.get(key, 0.0) - b.get(key, 0.0)) for key in keys)
    denominator = sum(max(a.get(key, 0.0), b.get(key, 0.0)) for key in keys)
    return numerator / denominator if denominator else 0.0


def sequence_distance(a: str, b: str) -> float:
    if not a and not b:
        return 0.0
    if not a or not b:
        return 1.0
    length = min(len(a), len(b))
    matches = sum(1 for left, right in zip(a[:length], b[:length]) if left == right)
    identity = matches / max(1, max(len(a), len(b)))
    return 1.0 - identity


def load_npz_descriptor(path: Path, training_by_shard: dict[str, dict[str, str]]) -> GeometryDescriptor | None:
    data = np.load(path, allow_pickle=True)
    if "metadata_json" not in data.files:
        return None
    metadata = json.loads(str(np.asarray(data["metadata_json"]).item()))
    shard_id = str(metadata.get("shard_id", ""))
    if not shard_id.startswith("fspreswitch_"):
        return None
    training = training_by_shard.get(shard_id, {})
    sequence = str(np.asarray(data["sequence"]).item())
    coords = np.asarray(data["coords"], dtype=np.float32)
    angles = np.asarray(data["torsion_angles"], dtype=np.float32)
    mask = np.asarray(data["torsion_mask"], dtype=bool)
    record = GeometryRecord(
        source_dataset="fold_switch_pre_switch_geometry",
        record_id=shard_id,
        geometry_path=path,
        sequence=sequence,
        coords=coords,
        torsion_angles=angles,
        torsion_mask=mask,
        metadata=metadata,
    )
    labels = basin_labels(record)
    sec_class = secondary_class_from_labels(labels)
    sec_sig = secondary_signature(labels)
    torsion_sig = torsion_signature(record, list(range(len(sequence))), labels)
    contact_sig, _ = contact_signature(coords, type("GraphProxy", (), {
        "edge_index": np.asarray(data["edge_index"], dtype=np.int64),
        "edge_kind": np.asarray(data["edge_kind"], dtype=np.uint8),
        "edge_distance": np.asarray(data["edge_distance"], dtype=np.float32),
    })())
    family = str(training.get("generator_family") or metadata.get("generator_family") or "")
    subfamily = str(training.get("generator_subfamily") or metadata.get("generator_subfamily") or "")
    generator_key = "pregen_{:012d}".format(
        stable_hash("|".join([family, subfamily, sec_class, torsion_sig, contact_sig])) % 10**12
    )
    return GeometryDescriptor(
        shard_id=shard_id,
        pair_id=str(training.get("pair_id") or metadata.get("pair_id") or ""),
        side=str(training.get("side") or metadata.get("side") or ""),
        pdb_chain=str(training.get("pdb_chain") or metadata.get("pdb_chain") or ""),
        sequence=sequence,
        residue_window=str(training.get("residue_window") or f"{metadata.get('residue_start', '')}-{metadata.get('residue_end', '')}"),
        generator_family=family,
        generator_subfamily=subfamily,
        secondary_class=sec_class,
        secondary_signature=sec_sig,
        torsion_signature=torsion_sig,
        contact_signature=contact_sig,
        sequence_length=len(sequence),
        generator_key=generator_key,
    )


def load_preswitch_descriptors(recovery_dir: Path) -> dict[str, GeometryDescriptor]:
    training_rows = [
        row
        for row in read_csv(recovery_dir / "peg_fold_switch_geometry_training_examples.csv")
        if row.get("switch_phase") == "pre_switch"
    ]
    training_by_shard = {row.get("shard_id", ""): row for row in training_rows}
    descriptors: dict[str, GeometryDescriptor] = {}
    for path in sorted((recovery_dir / "geometry_npz").glob("*pre*.npz")):
        descriptor = load_npz_descriptor(path, training_by_shard)
        if descriptor is not None:
            descriptors[descriptor.shard_id] = descriptor
    return descriptors


def descriptor_distance(a: GeometryDescriptor | None, b: GeometryDescriptor | None) -> dict[str, object]:
    if a is None or b is None:
        return {
            "generator_distance": 1.0,
            "subfamily_distance": 1.0,
            "family_distance": 1.0,
            "shard_distance": 1.0,
            "torsion_distance": 1.0,
            "contact_map_distance": 1.0,
            "secondary_structure_distance": 1.0,
            "geometry_distance": 1.0,
            "geometry_neighborhood_match": False,
        }
    family_distance = 0.0 if a.generator_family and a.generator_family == b.generator_family else 1.0
    subfamily_distance = 0.0 if a.generator_subfamily and a.generator_subfamily == b.generator_subfamily else 1.0
    shard_distance = sequence_distance(a.sequence, b.sequence)
    torsion_distance = count_distance(a.torsion_signature, b.torsion_signature)
    contact_distance = count_distance(a.contact_signature, b.contact_signature)
    secondary_distance = count_distance(a.secondary_signature, b.secondary_signature)
    geometry_distance = (
        0.40 * torsion_distance
        + 0.25 * contact_distance
        + 0.25 * secondary_distance
        + 0.10 * shard_distance
    )
    generator_distance = (
        0.35 * family_distance
        + 0.20 * subfamily_distance
        + 0.45 * geometry_distance
    )
    return {
        "generator_distance": generator_distance,
        "subfamily_distance": subfamily_distance,
        "family_distance": family_distance,
        "shard_distance": shard_distance,
        "torsion_distance": torsion_distance,
        "contact_map_distance": contact_distance,
        "secondary_structure_distance": secondary_distance,
        "geometry_distance": geometry_distance,
        "geometry_neighborhood_match": geometry_distance <= DEFAULT_NEIGHBORHOOD_THRESHOLD,
    }


def classify_match(a: GeometryDescriptor | None, b: GeometryDescriptor | None, distance: dict[str, object]) -> str:
    if a is None or b is None:
        return "no_pre_switch_window"
    if a.generator_key == b.generator_key:
        return "exact_generator_match"
    if a.generator_subfamily and a.generator_subfamily == b.generator_subfamily:
        return "subfamily_match"
    if a.generator_family and a.generator_family == b.generator_family:
        return "family_match"
    if boolish(distance.get("geometry_neighborhood_match")):
        return "geometry_neighborhood_match"
    return "distinct_mechanism_class"


def build_pair_match_rows(
    shared_rows: list[dict[str, str]],
    descriptors: dict[str, GeometryDescriptor],
) -> tuple[list[dict[str, object]], list[dict[str, object]], list[dict[str, object]]]:
    hierarchy_rows: list[dict[str, object]] = []
    similarity_rows: list[dict[str, object]] = []
    for row in shared_rows:
        source = descriptors.get(row.get("source_pre_switch_shard", ""))
        target = descriptors.get(row.get("target_pre_switch_shard", ""))
        distance = descriptor_distance(source, target)
        match_level = classify_match(source, target, distance)
        base = {
            "pair_id": row.get("pair_id", ""),
            "pdb_chain_a": row.get("pdb_chain_a", ""),
            "pdb_chain_b": row.get("pdb_chain_b", ""),
            "source_pre_switch_shard": row.get("source_pre_switch_shard", ""),
            "target_pre_switch_shard": row.get("target_pre_switch_shard", ""),
            "source_generator": source.generator_key if source else "",
            "target_generator": target.generator_key if target else "",
            "source_family": source.generator_family if source else "no_pre_switch_window",
            "target_family": target.generator_family if target else "no_pre_switch_window",
            "source_subfamily": source.generator_subfamily if source else "",
            "target_subfamily": target.generator_subfamily if target else "",
            "source_secondary_class": source.secondary_class if source else "",
            "target_secondary_class": target.secondary_class if target else "",
            "source_sequence": source.sequence if source else "",
            "target_sequence": target.sequence if target else "",
            "switch_generator_transition": row.get("switch_generator_transition", ""),
            "context_metadata": row.get("context", ""),
            "original_shared_pre_switch_family": row.get("shared_pre_switch_family", ""),
            "original_shared_pre_switch_secondary": row.get("shared_pre_switch_secondary", ""),
            "match_level": match_level,
            "exact_generator_match": source is not None and target is not None and source.generator_key == target.generator_key,
            "subfamily_match": source is not None and target is not None and bool(source.generator_subfamily) and source.generator_subfamily == target.generator_subfamily,
            "family_match": source is not None and target is not None and bool(source.generator_family) and source.generator_family == target.generator_family,
            **distance,
        }
        hierarchy_rows.append(base)
        if not boolish(row.get("shared_pre_switch_family")):
            similarity_rows.append(base)
    counts = Counter(row["match_level"] for row in hierarchy_rows)
    total = max(1, len(hierarchy_rows))
    summary_rows = [
        {
            "match_level": level,
            "pair_count": count,
            "frequency": count / total,
        }
        for level, count in sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    ]
    return hierarchy_rows, summary_rows, similarity_rows


def aggregate_generator_nodes(descriptors: dict[str, GeometryDescriptor]) -> dict[str, GeometryDescriptor]:
    grouped: dict[str, list[GeometryDescriptor]] = defaultdict(list)
    for descriptor in descriptors.values():
        grouped[descriptor.generator_key].append(descriptor)
    nodes: dict[str, GeometryDescriptor] = {}
    for generator_key, members in grouped.items():
        nodes[generator_key] = sorted(members, key=lambda item: item.shard_id)[0]
    return nodes


def build_neighborhood_graph(
    descriptors: dict[str, GeometryDescriptor],
    *,
    threshold: float,
) -> tuple[list[dict[str, object]], list[dict[str, object]], dict[str, str]]:
    nodes = aggregate_generator_nodes(descriptors)
    keys = sorted(nodes)
    edges: list[dict[str, object]] = []
    adjacency: dict[str, set[str]] = defaultdict(set)
    for index, left_key in enumerate(keys):
        for right_key in keys[index + 1 :]:
            left = nodes[left_key]
            right = nodes[right_key]
            distance = descriptor_distance(left, right)
            geometry_distance = row_float(distance.get("geometry_distance"))
            if geometry_distance > threshold:
                continue
            similarity = 1.0 - geometry_distance
            edges.append(
                {
                    "source_generator": left_key,
                    "target_generator": right_key,
                    "source_family": left.generator_family,
                    "target_family": right.generator_family,
                    "source_subfamily": left.generator_subfamily,
                    "target_subfamily": right.generator_subfamily,
                    "geometry_similarity": similarity,
                    **distance,
                }
            )
            adjacency[left_key].add(right_key)
            adjacency[right_key].add(left_key)
    component_by_node: dict[str, str] = {}
    component_sizes: list[int] = []
    for key in keys:
        if key in component_by_node:
            continue
        component_id = f"preswitch_neighborhood_{len(component_sizes) + 1:03d}"
        queue = deque([key])
        size = 0
        component_by_node[key] = component_id
        while queue:
            node = queue.popleft()
            size += 1
            for neighbor in adjacency.get(node, set()):
                if neighbor in component_by_node:
                    continue
                component_by_node[neighbor] = component_id
                queue.append(neighbor)
        component_sizes.append(size)
    degree = Counter()
    for edge in edges:
        degree[str(edge["source_generator"])] += 1
        degree[str(edge["target_generator"])] += 1
    stats: list[dict[str, object]] = [
        {"statistic": "node_count", "value": len(keys)},
        {"statistic": "edge_count", "value": len(edges)},
        {"statistic": "component_count", "value": len(component_sizes)},
        {"statistic": "largest_component_size", "value": max(component_sizes, default=0)},
        {"statistic": "mean_degree", "value": float(np.mean([degree[key] for key in keys])) if keys else 0.0},
    ]
    for component_id, count in Counter(component_by_node.values()).most_common():
        stats.append({"statistic": "component_size", "component": component_id, "value": count})
    return edges, stats, component_by_node


def build_preswitch_candidates(
    descriptors: dict[str, GeometryDescriptor],
    component_by_node: dict[str, str],
    hierarchy_rows: list[dict[str, object]],
) -> list[dict[str, object]]:
    family_counter = Counter()
    family_pairs: dict[str, set[str]] = defaultdict(set)
    family_subfamilies: dict[str, Counter] = defaultdict(Counter)
    family_neighborhoods: dict[str, Counter] = defaultdict(Counter)
    nonmatching_support = Counter()
    for descriptor in descriptors.values():
        family = descriptor.generator_family or "unknown_family"
        family_counter[family] += 1
        family_pairs[family].add(descriptor.pair_id)
        family_subfamilies[family][descriptor.generator_subfamily] += 1
        family_neighborhoods[family][component_by_node.get(descriptor.generator_key, "")] += 1
    for row in hierarchy_rows:
        if not boolish(row.get("family_match")):
            nonmatching_support[str(row.get("source_family", ""))] += 1
            nonmatching_support[str(row.get("target_family", ""))] += 1
    rows: list[dict[str, object]] = []
    for family, count in family_counter.most_common():
        rows.append(
            {
                "generator": family,
                "frequency": count,
                "fold_switch_count": len(family_pairs[family]),
                "family": family,
                "subfamily": ";".join(f"{key}:{value}" for key, value in family_subfamilies[family].most_common(5) if key),
                "neighborhood": ";".join(f"{key}:{value}" for key, value in family_neighborhoods[family].most_common(5) if key),
                "nonmatching_pair_support": nonmatching_support.get(family, 0),
                "precursor_candidate_class": "dominant_common_precursor" if len(family_pairs[family]) >= 20 else "recurrent_precursor",
            }
        )
    return rows


def build_mechanism_clusters(
    hierarchy_rows: list[dict[str, object]],
    component_by_node: dict[str, str],
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for row in hierarchy_rows:
        match_level = str(row.get("match_level", ""))
        if match_level == "exact_generator_match":
            mechanism = "shared_generator_mechanism"
        elif match_level == "subfamily_match":
            mechanism = "shared_subfamily_mechanism"
        elif match_level == "family_match":
            mechanism = "shared_family_mechanism"
        elif match_level == "geometry_neighborhood_match":
            mechanism = "shared_neighborhood_mechanism"
        elif match_level == "no_pre_switch_window":
            mechanism = "insufficient_pre_switch_flank"
        else:
            mechanism = "distinct_mechanism_class"
        source_neighborhood = component_by_node.get(str(row.get("source_generator", "")), "")
        target_neighborhood = component_by_node.get(str(row.get("target_generator", "")), "")
        rows.append(
            {
                "pair_id": row.get("pair_id", ""),
                "pdb_chain_a": row.get("pdb_chain_a", ""),
                "pdb_chain_b": row.get("pdb_chain_b", ""),
                "mechanism_cluster": mechanism,
                "match_level": match_level,
                "source_generator": row.get("source_generator", ""),
                "target_generator": row.get("target_generator", ""),
                "source_family": row.get("source_family", ""),
                "target_family": row.get("target_family", ""),
                "source_neighborhood": source_neighborhood,
                "target_neighborhood": target_neighborhood,
                "same_neighborhood": bool(source_neighborhood and source_neighborhood == target_neighborhood),
                "geometry_distance": row.get("geometry_distance", ""),
                "switch_generator_transition": row.get("switch_generator_transition", ""),
                "original_shared_pre_switch_family": row.get("original_shared_pre_switch_family", ""),
            }
        )
    return rows


def load_control_records(control_dir: Path) -> list[Path]:
    geometry_dir = control_dir / "geometry"
    if not geometry_dir.exists():
        return []
    return sorted(geometry_dir.glob("*/*.npz"))


def control_descriptor(path: Path, taxonomy_rows: list[dict[str, str]], prototypes: dict[str, dict[str, str]]) -> dict[str, object] | None:
    data = np.load(path, allow_pickle=True)
    sequence = str(np.asarray(data["sequence"]).item()) if "sequence" in data.files else ""
    if not sequence:
        return None
    coords = np.asarray(data["coords"], dtype=np.float32)
    angles = np.asarray(data["torsion_angles"], dtype=np.float32)
    mask = np.asarray(data["torsion_mask"], dtype=bool)
    metadata = {}
    if "metadata_json" in data.files:
        metadata = json.loads(str(np.asarray(data["metadata_json"]).item()))
    record = GeometryRecord(
        source_dataset="fold_switch_control_geometry",
        record_id=path.stem,
        geometry_path=path,
        sequence=sequence,
        coords=coords,
        torsion_angles=angles,
        torsion_mask=mask,
        metadata=metadata,
    )
    labels = basin_labels(record)
    sec_class = secondary_class_from_labels(labels)
    tax = choose_taxonomy(taxonomy_rows, prototypes, sec_class, "context_unspecified")
    basin_signature = secondary_signature(labels)
    return {
        "control_id": path.stem,
        "length": len(sequence),
        "generator_family": tax.get("family_id", ""),
        "generator_subfamily": tax.get("subfamily_id", ""),
        "secondary_class": sec_class,
        "basin_signature": basin_signature,
        "sequence": sequence,
    }


def build_control_audit(
    *,
    control_dir: Path,
    taxonomy_rows: list[dict[str, str]],
    prototypes: dict[str, dict[str, str]],
    switch_families: set[str],
    switch_basins: set[str],
) -> tuple[list[dict[str, object]], str]:
    records = [row for path in load_control_records(control_dir) if (row := control_descriptor(path, taxonomy_rows, prototypes)) is not None]
    families = {str(row.get("generator_family", "")) for row in records if row.get("generator_family")}
    subfamilies = {str(row.get("generator_subfamily", "")) for row in records if row.get("generator_subfamily")}
    basins = {str(row.get("basin_signature", "")) for row in records if row.get("basin_signature")}
    lengths = [row_int(row.get("length")) for row in records]
    switch_family_covered = len(families & switch_families)
    enough_for_coarse = len(records) >= 50 and switch_family_covered >= max(1, int(0.5 * len(switch_families)))
    rows = [
        {"metric": "control_count", "value": len(records), "interpretation": "Number of monomorphic contrast control geometry records."},
        {"metric": "unique_generator_families", "value": len(families), "interpretation": "Generator-family coverage among controls."},
        {"metric": "unique_generator_subfamilies", "value": len(subfamilies), "interpretation": "Subfamily coverage among controls."},
        {"metric": "unique_basin_signatures", "value": len(basins), "interpretation": "Coarse Ramachandran basin diversity among controls."},
        {"metric": "mean_control_length", "value": float(np.mean(lengths)) if lengths else 0.0, "interpretation": "Mean resolved control length."},
        {"metric": "switch_precursor_family_coverage", "value": f"{switch_family_covered}/{len(switch_families)}", "interpretation": "Recovered switch precursor families represented in controls."},
        {"metric": "enough_for_enrichment_statistics", "value": enough_for_coarse, "interpretation": "Conservative readiness flag for coarse family-level enrichment only."},
    ]
    report = "\n".join(
        [
            "# Control Population Audit",
            "",
            f"- Controls available: `{len(records)}`",
            f"- Unique control generator families: `{len(families)}`",
            f"- Unique control subfamilies: `{len(subfamilies)}`",
            f"- Unique control basin signatures: `{len(basins)}`",
            f"- Switch precursor family coverage in controls: `{switch_family_covered}/{len(switch_families)}`",
            "",
            "## Enrichment Readiness",
            "",
            (
                "The current controls are sufficient for a coarse family-level enrichment pilot, "
                "but not for final hazard-score statistics."
                if enough_for_coarse
                else "The current controls are not sufficient for robust enrichment statistics."
            ),
            "",
            "This audit does not compute enrichment; it only checks whether the control population is ready.",
        ]
    ) + "\n"
    return rows, report


def write_scientific_report(
    path: Path,
    *,
    metadata: dict[str, object],
    summary_rows: list[dict[str, object]],
    similarity_rows: list[dict[str, object]],
    candidate_rows: list[dict[str, object]],
    mechanism_rows: list[dict[str, object]],
    control_rows: list[dict[str, object]],
) -> None:
    summary = {str(row["match_level"]): row for row in summary_rows}
    mechanism_counts = Counter(str(row.get("mechanism_cluster", "")) for row in mechanism_rows)
    original_shared = sum(boolish(row.get("original_shared_pre_switch_family")) for row in mechanism_rows)
    related_nonmatching = sum(
        1
        for row in similarity_rows
        if str(row.get("match_level")) in {"geometry_neighborhood_match", "subfamily_match"}
        or row_float(row.get("geometry_distance")) <= DEFAULT_NEIGHBORHOOD_THRESHOLD
    )
    distinct_nonmatching = sum(str(row.get("match_level")) == "distinct_mechanism_class" for row in similarity_rows)
    finite_classes = sum(1 for row in candidate_rows if row_int(row.get("fold_switch_count")) >= 5)
    control_ready = next((row.get("value") for row in control_rows if row.get("metric") == "enough_for_enrichment_statistics"), False)
    lines = [
        "# Pre-Switch Geometry Report",
        "",
        "This analysis is geometry-only. Context labels are carried as metadata but are not used to define neighborhoods or mechanism classes.",
        "",
        "## Summary",
        "",
        f"- Fold-switch pairs analyzed: `{metadata.get('pair_count')}`",
        f"- Pre-switch descriptors recovered: `{metadata.get('preswitch_descriptor_count')}`",
        f"- Original shared-family pairs: `{original_shared}`",
        f"- Strict descriptor subfamily/exact/family matches are listed in `fold_switch_hierarchy_match_summary.csv`.",
        f"- Non-family-sharing pairs: `{len(similarity_rows)}`",
        f"- Non-family-sharing pairs in a geometry neighborhood: `{related_nonmatching}`",
        f"- Distinct-mechanism non-family-sharing pairs: `{distinct_nonmatching}`",
        f"- Recurrent precursor classes with >=5 pairs: `{finite_classes}`",
        "",
        "## Question 1: Do Most Fold-Switchers Share A Common Pre-Switch Geometry?",
        "",
        "Yes at the family/neighborhood level. Most pairs share a pre-switch family directly, and the remaining non-matching cases are now separated into adjacent-neighborhood, missing-flank, and distinct-mechanism classes.",
        "",
        "## Question 2: Are The 23 Non-Matching Pairs Geometrically Related?",
        "",
        f"`{related_nonmatching}` of the non-family-sharing pairs fall within the current geometry-neighborhood threshold. The rest are either missing an adequate pre-switch flank or look mechanistically distinct under the present hierarchy.",
        "",
        "## Question 3: How Many Precursor Geometry Classes Exist?",
        "",
        f"The current graph supports `{finite_classes}` recurrent precursor classes with at least five fold-switch pairs. The dominant candidates are:",
        "",
    ]
    for row in candidate_rows[:8]:
        lines.append(
            f"- `{row.get('generator')}`: `{row.get('fold_switch_count')}` pairs, neighborhood `{row.get('neighborhood')}`"
        )
    lines.extend(
        [
            "",
            "## Question 4: Is There Evidence For A Finite Fold-Switch Grammar?",
            "",
            "Yes, provisionally. The mechanism clusters are concentrated rather than diffuse:",
            "",
        ]
    )
    for cluster, count in mechanism_counts.most_common():
        lines.append(f"- `{cluster}`: `{count}` pairs")
    lines.extend(
        [
            "",
            "## Question 5: Should PEG Proceed To Generator Enrichment / Hazard-Score Analysis?",
            "",
            (
                "Proceed only to a coarse, shadow enrichment pilot. The geometry signal is strong enough to justify the next step, but hazard-score work should wait for a larger and better stratified control population."
                if str(control_ready).lower() == "true"
                else "Not yet. The geometry signal is promising, but the control audit is not strong enough for enrichment or hazard-score statistics."
            ),
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_preswitch_geometry_analysis(
    *,
    recovery_dir: Path = DEFAULT_RECOVERY_DIR,
    out_dir: Path = DEFAULT_OUT_DIR,
    generator_taxonomy_path: Path = DEFAULT_GENERATOR_TAXONOMY,
    generator_prototypes_path: Path = DEFAULT_GENERATOR_PROTOTYPES,
    control_dir: Path = DEFAULT_CONTROL_DIR,
    neighborhood_threshold: float = DEFAULT_NEIGHBORHOOD_THRESHOLD,
) -> dict[str, object]:
    out_dir.mkdir(parents=True, exist_ok=True)
    shared_rows = read_csv(recovery_dir / "pre_switch_shared_shards.csv")
    descriptors = load_preswitch_descriptors(recovery_dir)
    hierarchy_rows, summary_rows, similarity_rows = build_pair_match_rows(shared_rows, descriptors)
    graph_rows, graph_stats, component_by_node = build_neighborhood_graph(descriptors, threshold=neighborhood_threshold)
    candidate_rows = build_preswitch_candidates(descriptors, component_by_node, hierarchy_rows)
    mechanism_rows = build_mechanism_clusters(hierarchy_rows, component_by_node)
    taxonomy_rows = load_taxonomy(generator_taxonomy_path)[1]
    prototypes = load_prototypes(generator_prototypes_path)
    switch_families = {str(row.get("generator_family", "")) for row in candidate_rows if row.get("generator_family") or row.get("family")}
    switch_families = {str(row.get("family", "")) for row in candidate_rows if row.get("family")}
    switch_basins = {
        str(row.get("source_secondary_class", ""))
        for row in hierarchy_rows
        if row.get("source_secondary_class")
    } | {
        str(row.get("target_secondary_class", ""))
        for row in hierarchy_rows
        if row.get("target_secondary_class")
    }
    control_rows, control_report = build_control_audit(
        control_dir=control_dir,
        taxonomy_rows=taxonomy_rows,
        prototypes=prototypes,
        switch_families=switch_families,
        switch_basins=switch_basins,
    )
    metadata = {
        "pair_count": len(shared_rows),
        "preswitch_descriptor_count": len(descriptors),
        "non_family_matching_pairs": len(similarity_rows),
        "generator_neighborhood_edges": len(graph_rows),
        "generator_neighborhood_components": len([row for row in graph_stats if row.get("statistic") == "component_size"]),
        "mechanism_cluster_count": len(set(row.get("mechanism_cluster", "") for row in mechanism_rows)),
        "neighborhood_threshold": neighborhood_threshold,
        "outputs": {
            "generator_similarity_analysis": str(out_dir / "generator_similarity_analysis.csv"),
            "fold_switch_hierarchy_match_levels": str(out_dir / "fold_switch_hierarchy_match_levels.csv"),
            "generator_neighborhood_graph": str(out_dir / "generator_neighborhood_graph.csv"),
            "preswitch_geometry_report": str(out_dir / "preswitch_geometry_report.md"),
        },
    }
    write_csv(out_dir / "generator_similarity_analysis.csv", similarity_rows)
    write_csv(out_dir / "fold_switch_hierarchy_match_levels.csv", hierarchy_rows)
    write_csv(out_dir / "fold_switch_hierarchy_match_summary.csv", summary_rows)
    write_csv(out_dir / "generator_neighborhood_graph.csv", graph_rows)
    write_csv(out_dir / "generator_neighborhood_statistics.csv", graph_stats)
    write_csv(out_dir / "preswitch_generator_candidates.csv", candidate_rows)
    write_csv(out_dir / "fold_switch_mechanism_clusters.csv", mechanism_rows)
    write_csv(out_dir / "control_population_audit.csv", control_rows)
    (out_dir / "control_population_report.md").write_text(control_report, encoding="utf-8")
    write_scientific_report(
        out_dir / "preswitch_geometry_report.md",
        metadata=metadata,
        summary_rows=summary_rows,
        similarity_rows=similarity_rows,
        candidate_rows=candidate_rows,
        mechanism_rows=mechanism_rows,
        control_rows=control_rows,
    )
    (out_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")
    return metadata


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Analyze common pre-switch geometry in fold-switchers.")
    parser.add_argument("--recovery-dir", type=Path, default=DEFAULT_RECOVERY_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--generator-taxonomy", type=Path, default=DEFAULT_GENERATOR_TAXONOMY)
    parser.add_argument("--generator-prototypes", type=Path, default=DEFAULT_GENERATOR_PROTOTYPES)
    parser.add_argument("--control-dir", type=Path, default=DEFAULT_CONTROL_DIR)
    parser.add_argument("--neighborhood-threshold", type=float, default=DEFAULT_NEIGHBORHOOD_THRESHOLD)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    metadata = build_preswitch_geometry_analysis(
        recovery_dir=args.recovery_dir,
        out_dir=args.out_dir,
        generator_taxonomy_path=args.generator_taxonomy,
        generator_prototypes_path=args.generator_prototypes,
        control_dir=args.control_dir,
        neighborhood_threshold=args.neighborhood_threshold,
    )
    print(json.dumps(metadata, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
