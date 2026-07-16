from __future__ import annotations

import argparse
import itertools
import json
import re
from collections import defaultdict
from pathlib import Path

from protein_ensemble.corpus.data_expansion import read_csv, row_float, stable_hash, unique_join, write_csv
from protein_ensemble.ensemble.basin_occupancy import BASINS


DEFAULT_OUT_DIR = Path("data/peg_same_sequence_context_explorer")
DEFAULT_FAMILY_EXAMPLES = Path("data/peg_generator_family_training/generator_family_training_examples.csv")
DEFAULT_FUSION_BENCHMARK = Path("data/peg_generator_family_fusion/calibrated_fusion_benchmark.csv")
DEFAULT_COMPRESSED_BENCHMARK = Path("data/peg_generator_family_training/compressed_hierarchy_benchmark.csv")
DEFAULT_TAXONOMY = Path("data/psibelius_generator_compression/generator_taxonomy.csv")
DEFAULT_SHARDS = Path("data/psibelius_geometry_shards/geometry_shards.csv")
DEFAULT_MAX_PAIRS_PER_GROUP = 5000

CONTEXT_NUMERIC_FIELDS = (
    "pH_scaled",
    "oxidizing_flag",
    "mixed_redox_flag",
    "metal_count_scaled",
    "ligand_count_scaled",
    "interface_context_flag",
    "membrane_context_flag",
    "antibody_context_flag",
    "crowding_scaled",
    "acidic_pressure",
    "high_ph_pressure",
    "disulfide_support",
    "metal_support",
    "interface_support",
    "membrane_support",
    "ligand_context_count",
    "ion_context_count",
    "metal_context_count",
    "zinc_context_count",
    "water_context_count",
    "external_chain_context_count",
    "interface_residue_count_max",
    "corpus_mean_packing_density_max",
)


def clean_sequence(sequence: object) -> str:
    allowed = set("ACDEFGHIKLMNPQRSTVWYXUOBZ")
    return "".join(ch if ch in allowed else "X" for ch in str(sequence or "").upper() if ch.isalpha()).replace("U", "C")


def safe_name(value: object) -> str:
    text = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value or "").strip())
    return text[:120] or "unknown"


def split_tokens(value: object) -> set[str]:
    text = str(value or "")
    if not text:
        return set()
    tokens = re.split(r"[;,|\s]+", text)
    return {token.strip().upper() for token in tokens if token.strip() and token.strip().lower() not in {"none", "nan", "unknown"}}


def jaccard_delta(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 0.0
    return 1.0 - len(a & b) / max(1, len(a | b))


def parse_segment(chunk_id: object) -> tuple[str, str, str]:
    text = str(chunk_id or "")
    match = re.match(r"([^_]+)_(\d+)_(\d+)$", text)
    if match:
        return match.group(1), match.group(2), match.group(3)
    if "_" in text:
        return text.split("_", 1)[0], "", ""
    return text, "", ""


def parse_state_token(token: str) -> tuple[str, str]:
    match = re.search(r"pdb_([0-9A-Za-z]{4})_([^_\s|>]+)", token)
    if match:
        return match.group(1).upper(), match.group(2)
    match = re.search(r"\b([0-9A-Za-z]{4})[_:.-]([^_\s|>]+)\b", token)
    if match:
        return match.group(1).upper(), match.group(2)
    return "", ""


def parse_state_pair(state_pair: object) -> dict[str, object]:
    text = str(state_pair or "")
    parts = text.split("->")
    a_pdb, a_chain = parse_state_token(parts[0] if parts else "")
    b_pdb, b_chain = parse_state_token(parts[1] if len(parts) > 1 else "")
    if a_chain and b_chain and a_chain == b_chain:
        relation = "same_chain"
    elif a_chain and b_chain:
        relation = "alternate_chain"
    elif a_pdb or b_pdb:
        relation = "single_or_unresolved_chain"
    else:
        relation = "context_only_or_unknown_chain"
    return {
        "state_a_pdb": a_pdb,
        "state_a_chain": a_chain,
        "state_b_pdb": b_pdb,
        "state_b_chain": b_chain,
        "chain_relation": relation,
    }


def sequence_identity(a: str, b: str) -> float:
    a = clean_sequence(a)
    b = clean_sequence(b)
    if not a or not b:
        return 0.0
    length = max(len(a), len(b))
    matches = sum(1 for x, y in itertools.zip_longest(a, b, fillvalue="-") if x == y)
    return matches / max(1, length)


def sequence_sketch(sequence: str, *, k: int = 5, n: int = 16) -> str:
    sequence = clean_sequence(sequence)
    kmers = {sequence[index : index + k] for index in range(max(0, len(sequence) - k + 1))}
    return ";".join(sorted(kmers)[:n])


def build_group_feature_map(family_examples_path: Path) -> dict[str, dict[str, object]]:
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in read_csv(family_examples_path):
        group_key = row.get("group_key", "")
        if group_key:
            grouped[group_key].append(row)
    output: dict[str, dict[str, object]] = {}
    for group_key, rows in grouped.items():
        first = rows[0]
        target_top = max(rows, key=lambda row: row_float(row.get("target_occupancy"))).get("basin_id", "")
        state_info = parse_state_pair(first.get("state_pair", ""))
        sequence = clean_sequence(first.get("sequence") or first.get("input_sequence") or "")
        output[group_key] = {
            **first,
            **state_info,
            "sequence": sequence,
            "target_top_from_training": target_top,
            "sequence_hash": f"seq_{stable_hash(sequence) % 10**12:012d}",
        }
        for field in CONTEXT_NUMERIC_FIELDS:
            values = [row_float(row.get(field)) for row in rows]
            output[group_key][field] = sum(values) / max(1, len(values))
    return output


def load_taxonomy(taxonomy_path: Path) -> dict[str, dict[str, str]]:
    by_family: dict[str, dict[str, str]] = {}
    for row in read_csv(taxonomy_path):
        family_id = row.get("family_id", "")
        if family_id and family_id not in by_family:
            by_family[family_id] = row
    return by_family


def load_shard_signatures(shard_path: Path) -> dict[str, dict[str, str]]:
    output: dict[str, dict[str, str]] = {}
    for row in read_csv(shard_path):
        shard_id = row.get("shard_id", "")
        if shard_id:
            output[shard_id] = row
    return output


def context_fingerprint(row: dict[str, object]) -> str:
    tokens = [
        f"context={row.get('context_id', row.get('context_preset', ''))}",
        f"category={row.get('context_category', '')}",
        f"pH={row_float(row.get('pH_scaled')):.2f}",
        f"redox={row_float(row.get('oxidizing_flag')):.1f}/{row_float(row.get('mixed_redox_flag')):.1f}",
        f"ligand={row_float(row.get('ligand_count_scaled')):.2f}",
        f"metal={row_float(row.get('metal_count_scaled')):.2f}",
        f"interface={row_float(row.get('interface_context_flag')):.2f}",
        f"water={row_float(row.get('water_context_count')):.2f}",
    ]
    return ";".join(tokens)


def build_node_manifest(
    *,
    fusion_benchmark_path: Path,
    compressed_benchmark_path: Path,
    family_examples_path: Path,
    taxonomy_path: Path,
    shard_path: Path,
) -> list[dict[str, object]]:
    group_features = build_group_feature_map(family_examples_path)
    active_by_group = {row.get("group_key", ""): row for row in read_csv(compressed_benchmark_path)}
    taxonomy = load_taxonomy(taxonomy_path)
    shard_signatures = load_shard_signatures(shard_path)
    rows: list[dict[str, object]] = []
    for index, fusion in enumerate(read_csv(fusion_benchmark_path), start=1):
        group_key = fusion.get("group_key", "")
        features = group_features.get(group_key, {})
        active = active_by_group.get(group_key, {})
        sequence = clean_sequence(features.get("sequence", ""))
        if not sequence:
            continue
        uniprot_id, segment_start, segment_end = parse_segment(fusion.get("chunk_id") or features.get("chunk_id", ""))
        family_id = active.get("active_family", "")
        subfamily_id = active.get("active_subfamily", "")
        shard_id = active.get("active_representative_shard", "")
        family_row = taxonomy.get(family_id, {})
        shard_row = shard_signatures.get(shard_id, {})
        node_id = f"ss_node_{stable_hash(group_key) % 10**12:012d}"
        node = {
            "node_id": node_id,
            "same_sequence_group_id": f"seq_{stable_hash(sequence) % 10**12:012d}",
            "segment_group_id": str(fusion.get("chunk_id") or features.get("chunk_id", "")),
            "sequence": sequence,
            "sequence_length": len(sequence),
            "sequence_hash": f"seq_{stable_hash(sequence) % 10**12:012d}",
            "sequence_sketch": sequence_sketch(sequence),
            "protein": fusion.get("protein", features.get("protein", "")),
            "uniprot_id": uniprot_id,
            "processed_segment": fusion.get("chunk_id", features.get("chunk_id", "")),
            "segment_start": segment_start,
            "segment_end": segment_end,
            "group_key": group_key,
            "state_pair": features.get("state_pair", ""),
            "same_chain_or_alternate": features.get("chain_relation", ""),
            "state_a_pdb": features.get("state_a_pdb", ""),
            "state_a_chain": features.get("state_a_chain", ""),
            "state_b_pdb": features.get("state_b_pdb", ""),
            "state_b_chain": features.get("state_b_chain", ""),
            "context_id": fusion.get("context_id", fusion.get("context_preset", "")),
            "context_category": fusion.get("context_category", ""),
            "context_fingerprint": "",
            "shard_id": shard_id,
            "generator_family": family_id,
            "generator_family_name": active.get("active_family_name", family_row.get("family_name", "")),
            "generator_subfamily": subfamily_id,
            "generator_context_feature": active.get("active_context_feature", family_row.get("context_feature", "")),
            "basin_label": fusion.get("predicted_top_basin", ""),
            "target_basin_label": fusion.get("target_top_basin", features.get("target_top_from_training", "")),
            "top_basin_hit": fusion.get("top_basin_hit", ""),
            "torsion_signature": shard_row.get("torsion_signature", ""),
            "secondary_structure_signature": shard_row.get("secondary_structure_signature", family_row.get("secondary_class", "")),
            "contact_signature": shard_row.get("contact_signature", family_row.get("contact_class", "")),
            "ramapath_signature": shard_row.get("torsion_signature", family_row.get("torsion_class", "")),
            "source_status": shard_row.get("source_status", ""),
        }
        for basin in BASINS:
            node[f"occupancy_{basin}"] = row_float(fusion.get(f"final_{basin}"))
            node[f"raw_occupancy_{basin}"] = row_float(fusion.get(f"raw_{basin}"))
            node[f"family_prior_{basin}"] = row_float(fusion.get(f"family_prior_{basin}"))
        for field in CONTEXT_NUMERIC_FIELDS:
            node[field] = row_float(features.get(field))
        for field in ("source_ligand_types", "source_ion_types", "corpus_source_ligand_types", "corpus_source_ion_types"):
            node[field] = features.get(field, "")
        node["context_fingerprint"] = context_fingerprint(node)
        rows.append(node)
    return rows


def context_delta(a: dict[str, object], b: dict[str, object]) -> dict[str, float]:
    ligand_delta = max(
        abs(row_float(a.get("ligand_count_scaled")) - row_float(b.get("ligand_count_scaled"))),
        jaccard_delta(split_tokens(a.get("source_ligand_types") or a.get("corpus_source_ligand_types")), split_tokens(b.get("source_ligand_types") or b.get("corpus_source_ligand_types"))),
    )
    metal_delta = max(
        abs(row_float(a.get("metal_count_scaled")) - row_float(b.get("metal_count_scaled"))),
        abs(row_float(a.get("metal_context_count")) - row_float(b.get("metal_context_count"))) / 5.0,
        jaccard_delta(split_tokens(a.get("source_ion_types") or a.get("corpus_source_ion_types")), split_tokens(b.get("source_ion_types") or b.get("corpus_source_ion_types"))),
    )
    water_delta = min(1.0, abs(row_float(a.get("water_context_count")) - row_float(b.get("water_context_count"))) / 5.0)
    interface_delta = max(
        abs(row_float(a.get("interface_context_flag")) - row_float(b.get("interface_context_flag"))),
        abs(row_float(a.get("interface_support")) - row_float(b.get("interface_support"))),
        min(1.0, abs(row_float(a.get("external_chain_context_count")) - row_float(b.get("external_chain_context_count"))) / 5.0),
    )
    assembly_delta = 1.0 if a.get("same_chain_or_alternate") != b.get("same_chain_or_alternate") else 0.0
    ph_delta = max(abs(row_float(a.get("pH_scaled")) - row_float(b.get("pH_scaled"))), abs(row_float(a.get("acidic_pressure")) - row_float(b.get("acidic_pressure"))), abs(row_float(a.get("high_ph_pressure")) - row_float(b.get("high_ph_pressure"))))
    redox_delta = max(abs(row_float(a.get("oxidizing_flag")) - row_float(b.get("oxidizing_flag"))), abs(row_float(a.get("mixed_redox_flag")) - row_float(b.get("mixed_redox_flag"))), abs(row_float(a.get("disulfide_support")) - row_float(b.get("disulfide_support"))))
    intrachain_delta = max(
        abs(row_float(a.get("crowding_scaled")) - row_float(b.get("crowding_scaled"))),
        abs(row_float(a.get("corpus_mean_packing_density_max")) - row_float(b.get("corpus_mean_packing_density_max"))) / 30.0,
    )
    interchain_delta = interface_delta
    score = min(
        1.0,
        0.18 * ligand_delta
        + 0.18 * metal_delta
        + 0.12 * water_delta
        + 0.18 * interface_delta
        + 0.08 * assembly_delta
        + 0.14 * ph_delta
        + 0.08 * redox_delta
        + 0.04 * intrachain_delta,
    )
    return {
        "inter_chain_context_difference": interchain_delta,
        "intra_chain_context_difference": intrachain_delta,
        "ligand_difference": ligand_delta,
        "metal_difference": metal_delta,
        "water_difference": water_delta,
        "interface_difference": interface_delta,
        "assembly_difference": assembly_delta,
        "pH_like_difference": ph_delta,
        "redox_like_difference": redox_delta,
        "context_delta_score": score,
    }


def occupancy_shift(a: dict[str, object], b: dict[str, object]) -> float:
    return 0.5 * sum(abs(row_float(a.get(f"occupancy_{basin}")) - row_float(b.get(f"occupancy_{basin}"))) for basin in BASINS)


def pair_interpretation(row: dict[str, object]) -> str:
    context = row_float(row.get("context_delta_score"))
    occupancy = row_float(row.get("occupancy_shift"))
    family = bool(row.get("generator_family_shift"))
    basin = bool(row.get("basin_shift"))
    if context < 0.03 and occupancy < 0.03 and not family and not basin:
        return "likely_redundant_same_sequence_context"
    if context >= 0.10 and (family or basin or occupancy >= 0.05):
        return "likely_context_driven_geometry_shift"
    if family or basin:
        return "possible_generator_or_basin_shift"
    return "weak_context_difference"


def build_pair_rows(nodes: list[dict[str, object]], *, max_pairs_per_group: int = DEFAULT_MAX_PAIRS_PER_GROUP) -> list[dict[str, object]]:
    grouped: dict[str, list[dict[str, object]]] = defaultdict(list)
    for node in nodes:
        grouped[str(node.get("same_sequence_group_id", ""))].append(node)
    pairs: list[dict[str, object]] = []
    for group_id, group_nodes in grouped.items():
        if len(group_nodes) < 2:
            continue
        candidates: list[dict[str, object]] = []
        for a, b in itertools.combinations(sorted(group_nodes, key=lambda row: str(row.get("node_id"))), 2):
            if a.get("group_key") == b.get("group_key"):
                continue
            deltas = context_delta(a, b)
            occ_shift = occupancy_shift(a, b)
            family_shift = a.get("generator_family") != b.get("generator_family")
            subfamily_shift = a.get("generator_subfamily") != b.get("generator_subfamily")
            basin_shift = a.get("basin_label") != b.get("basin_label")
            shard_shift = a.get("shard_id") != b.get("shard_id")
            secondary_delta = 1.0 if a.get("secondary_structure_signature") != b.get("secondary_structure_signature") else 0.0
            contact_delta = 1.0 if a.get("contact_signature") != b.get("contact_signature") else 0.0
            ramapath_delta = 1.0 if a.get("ramapath_signature") != b.get("ramapath_signature") else 0.0
            edge_score = (
                0.35 * deltas["context_delta_score"]
                + 0.25 * occ_shift
                + 0.14 * int(family_shift)
                + 0.10 * int(basin_shift)
                + 0.06 * secondary_delta
                + 0.05 * contact_delta
                + 0.05 * ramapath_delta
            )
            row = {
                "pair_id": f"ss_pair_{stable_hash(str(a.get('node_id')) + '|' + str(b.get('node_id'))) % 10**12:012d}",
                "same_sequence_group_id": group_id,
                "sequence_identity": sequence_identity(str(a.get("sequence", "")), str(b.get("sequence", ""))),
                "node_a": a.get("node_id", ""),
                "node_b": b.get("node_id", ""),
                "protein": a.get("protein", ""),
                "uniprot_id": a.get("uniprot_id", ""),
                "processed_segment": a.get("processed_segment", ""),
                "context_a": a.get("context_id", ""),
                "context_b": b.get("context_id", ""),
                "context_category_a": a.get("context_category", ""),
                "context_category_b": b.get("context_category", ""),
                "shard_a": a.get("shard_id", ""),
                "shard_b": b.get("shard_id", ""),
                "family_a": a.get("generator_family", ""),
                "family_b": b.get("generator_family", ""),
                "subfamily_a": a.get("generator_subfamily", ""),
                "subfamily_b": b.get("generator_subfamily", ""),
                "basin_a": a.get("basin_label", ""),
                "basin_b": b.get("basin_label", ""),
                "occupancy_shift": occ_shift,
                "generator_family_shift": family_shift,
                "generator_subfamily_shift": subfamily_shift,
                "basin_shift": basin_shift,
                "shard_delta": int(shard_shift),
                "secondary_structure_delta": secondary_delta,
                "contact_map_delta": contact_delta,
                "ramapath_delta": ramapath_delta,
                "edge_score": edge_score,
                **deltas,
            }
            row["transition_interpretation"] = pair_interpretation(row)
            candidates.append(row)
        candidates.sort(key=lambda row: (-row_float(row.get("edge_score")), str(row.get("pair_id"))))
        pairs.extend(candidates[:max_pairs_per_group])
    return pairs


def build_graph_summary(nodes: list[dict[str, object]], pairs: list[dict[str, object]]) -> list[dict[str, object]]:
    nodes_by_group: dict[str, list[dict[str, object]]] = defaultdict(list)
    pairs_by_group: dict[str, list[dict[str, object]]] = defaultdict(list)
    for node in nodes:
        nodes_by_group[str(node.get("same_sequence_group_id", ""))].append(node)
    for pair in pairs:
        pairs_by_group[str(pair.get("same_sequence_group_id", ""))].append(pair)
    rows: list[dict[str, object]] = []
    for group_id, group_nodes in sorted(nodes_by_group.items()):
        group_pairs = pairs_by_group.get(group_id, [])
        contexts = {str(node.get("context_id", "")) for node in group_nodes}
        families = {str(node.get("generator_family", "")) for node in group_nodes}
        basins = {str(node.get("basin_label", "")) for node in group_nodes}
        meaningful = [pair for pair in group_pairs if str(pair.get("transition_interpretation")) == "likely_context_driven_geometry_shift"]
        rows.append(
            {
                "same_sequence_group_id": group_id,
                "protein": group_nodes[0].get("protein", ""),
                "uniprot_id": group_nodes[0].get("uniprot_id", ""),
                "processed_segment_examples": unique_join([node.get("processed_segment", "") for node in group_nodes[:8]]),
                "sequence_length": group_nodes[0].get("sequence_length", ""),
                "node_count": len(group_nodes),
                "edge_count": len(group_pairs),
                "context_count": len(contexts),
                "generator_family_count": len(families),
                "basin_count": len(basins),
                "meaningful_context_shift_edges": len(meaningful),
                "max_context_delta": max((row_float(pair.get("context_delta_score")) for pair in group_pairs), default=0.0),
                "max_occupancy_shift": max((row_float(pair.get("occupancy_shift")) for pair in group_pairs), default=0.0),
                "top_transition": meaningful[0].get("pair_id", "") if meaningful else (group_pairs[0].get("pair_id", "") if group_pairs else ""),
            }
        )
    return rows


def build_retrieval_index(nodes: list[dict[str, object]]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    seen: set[tuple[str, str]] = set()
    for node in nodes:
        key = (str(node.get("sequence_hash", "")), str(node.get("processed_segment", "")))
        if key in seen:
            continue
        seen.add(key)
        rows.append(
            {
                "sequence_hash": node.get("sequence_hash", ""),
                "sequence": node.get("sequence", ""),
                "sequence_length": node.get("sequence_length", ""),
                "sequence_sketch": node.get("sequence_sketch", ""),
                "uniprot_id": node.get("uniprot_id", ""),
                "processed_segment": node.get("processed_segment", ""),
                "protein": node.get("protein", ""),
                "same_sequence_group_id": node.get("same_sequence_group_id", ""),
            }
        )
    return rows


def write_reports(out_dir: Path, nodes: list[dict[str, object]], pairs: list[dict[str, object]], summary: list[dict[str, object]]) -> list[dict[str, object]]:
    report_dir = out_dir / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    nodes_by_group: dict[str, list[dict[str, object]]] = defaultdict(list)
    pairs_by_group: dict[str, list[dict[str, object]]] = defaultdict(list)
    summary_by_group = {str(row.get("same_sequence_group_id", "")): row for row in summary}
    for node in nodes:
        nodes_by_group[str(node.get("same_sequence_group_id", ""))].append(node)
    for pair in pairs:
        pairs_by_group[str(pair.get("same_sequence_group_id", ""))].append(pair)
    report_rows: list[dict[str, object]] = []
    for group_id, group_nodes in sorted(nodes_by_group.items()):
        group_pairs = sorted(pairs_by_group.get(group_id, []), key=lambda row: -row_float(row.get("edge_score")))
        if not group_pairs:
            continue
        summary_row = summary_by_group.get(group_id, {})
        path = report_dir / f"{safe_name(group_nodes[0].get('protein') or group_id)}_{safe_name(group_id)}.md"
        lines = [
            f"# Same-Sequence Context Report: {group_nodes[0].get('protein', group_id)}",
            "",
            f"- Group: `{group_id}`",
            f"- UniProt/segment: `{group_nodes[0].get('processed_segment', '')}`",
            f"- Sequence length: `{group_nodes[0].get('sequence_length', '')}`",
            f"- Contexts: `{summary_row.get('context_count', '')}`",
            f"- Generator families: `{summary_row.get('generator_family_count', '')}`",
            f"- Basins: `{summary_row.get('basin_count', '')}`",
            "",
            "## Strongest Transitions",
            "",
        ]
        for pair in group_pairs[:8]:
            lines.append(
                "- `{context_a}` -> `{context_b}`: family `{family_a}` -> `{family_b}`, basin `{basin_a}` -> `{basin_b}`, occupancy shift `{occ:.3f}`, context delta `{ctx:.3f}`; `{interp}`.".format(
                    context_a=pair.get("context_a", ""),
                    context_b=pair.get("context_b", ""),
                    family_a=pair.get("family_a", ""),
                    family_b=pair.get("family_b", ""),
                    basin_a=pair.get("basin_a", ""),
                    basin_b=pair.get("basin_b", ""),
                    occ=row_float(pair.get("occupancy_shift")),
                    ctx=row_float(pair.get("context_delta_score")),
                    interp=pair.get("transition_interpretation", ""),
                )
            )
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        report_rows.append(
            {
                "same_sequence_group_id": group_id,
                "protein": group_nodes[0].get("protein", ""),
                "report_path": str(path),
                "top_pair": group_pairs[0].get("pair_id", ""),
                "top_interpretation": group_pairs[0].get("transition_interpretation", ""),
            }
        )
    return report_rows


def build_same_sequence_context_explorer(
    *,
    out_dir: Path = DEFAULT_OUT_DIR,
    family_examples_path: Path = DEFAULT_FAMILY_EXAMPLES,
    fusion_benchmark_path: Path = DEFAULT_FUSION_BENCHMARK,
    compressed_benchmark_path: Path = DEFAULT_COMPRESSED_BENCHMARK,
    taxonomy_path: Path = DEFAULT_TAXONOMY,
    shard_path: Path = DEFAULT_SHARDS,
    max_pairs_per_group: int = DEFAULT_MAX_PAIRS_PER_GROUP,
) -> dict[str, object]:
    out_dir.mkdir(parents=True, exist_ok=True)
    nodes = build_node_manifest(
        fusion_benchmark_path=fusion_benchmark_path,
        compressed_benchmark_path=compressed_benchmark_path,
        family_examples_path=family_examples_path,
        taxonomy_path=taxonomy_path,
        shard_path=shard_path,
    )
    pairs = build_pair_rows(nodes, max_pairs_per_group=max_pairs_per_group)
    summary = build_graph_summary(nodes, pairs)
    retrieval = build_retrieval_index(nodes)
    reports = write_reports(out_dir, nodes, pairs, summary)
    context_diff_fields = [
        "pair_id",
        "same_sequence_group_id",
        "context_a",
        "context_b",
        "inter_chain_context_difference",
        "intra_chain_context_difference",
        "ligand_difference",
        "metal_difference",
        "water_difference",
        "interface_difference",
        "assembly_difference",
        "pH_like_difference",
        "redox_like_difference",
        "context_delta_score",
        "occupancy_shift",
        "generator_family_shift",
        "basin_shift",
        "transition_interpretation",
    ]
    context_differences = [{key: pair.get(key, "") for key in context_diff_fields} for pair in pairs]
    write_csv(out_dir / "same_sequence_shard_manifest.csv", nodes)
    write_csv(out_dir / "same_sequence_shard_pairs.csv", pairs)
    write_csv(out_dir / "same_sequence_context_differences.csv", context_differences)
    write_csv(out_dir / "same_sequence_shard_graph.csv", nodes)
    write_csv(out_dir / "same_sequence_shard_graph_edges.csv", pairs)
    write_csv(out_dir / "same_sequence_shard_graph_summary.csv", summary)
    write_csv(out_dir / "same_sequence_retrieval_index.csv", retrieval)
    write_csv(out_dir / "same_sequence_group_reports.csv", reports)
    metadata = {
        "node_count": len(nodes),
        "pair_count": len(pairs),
        "same_sequence_group_count": len({row.get("same_sequence_group_id", "") for row in nodes}),
        "retrieval_index_count": len(retrieval),
        "report_count": len(reports),
        "meaningful_context_shift_edges": sum(str(pair.get("transition_interpretation")) == "likely_context_driven_geometry_shift" for pair in pairs),
        "max_pairs_per_group": max_pairs_per_group,
        "frontdoor_default_update": "not_applied",
        "note": "Optional same-sequence/different-shard retrieval and context interpretation layer.",
    }
    (out_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")
    return metadata


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build the PEG same-sequence / different-shard context explorer.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--family-examples", type=Path, default=DEFAULT_FAMILY_EXAMPLES)
    parser.add_argument("--fusion-benchmark", type=Path, default=DEFAULT_FUSION_BENCHMARK)
    parser.add_argument("--compressed-benchmark", type=Path, default=DEFAULT_COMPRESSED_BENCHMARK)
    parser.add_argument("--taxonomy", type=Path, default=DEFAULT_TAXONOMY)
    parser.add_argument("--shards", type=Path, default=DEFAULT_SHARDS)
    parser.add_argument("--max-pairs-per-group", type=int, default=DEFAULT_MAX_PAIRS_PER_GROUP)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    metadata = build_same_sequence_context_explorer(
        out_dir=args.out_dir,
        family_examples_path=args.family_examples,
        fusion_benchmark_path=args.fusion_benchmark,
        compressed_benchmark_path=args.compressed_benchmark,
        taxonomy_path=args.taxonomy,
        shard_path=args.shards,
        max_pairs_per_group=args.max_pairs_per_group,
    )
    print(json.dumps(metadata, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
