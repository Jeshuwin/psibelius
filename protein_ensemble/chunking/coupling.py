from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

from protein_ensemble.chunking.registry import read_csv, row_float, row_int, write_csv


CONTEXT_CHUNK_TYPES = {
    "interface_context_segment",
    "hetero_context_segment",
    "metal_context_segment",
    "zinc_context_segment",
    "dense_packing_context_segment",
}
SECONDARY_CHUNK_TYPES = {
    "alpha_helix_torsion_run",
    "beta_strand_torsion_run",
    "loop_boundary_torsion_run",
}
PHYSICAL_CHUNK_TYPES = {
    "beta_turn_geometry",
    "beta_sheet_hbond_pair",
    "backbone_hbond_motif",
    "cysteine_pair_backbone_candidate",
}
COMPETING_TYPES = {
    frozenset(("alpha_helix_torsion_run", "beta_strand_torsion_run")),
    frozenset(("alpha_helix_torsion_run", "beta_sheet_hbond_pair")),
    frozenset(("alpha_helix_torsion_run", "loop_boundary_torsion_run")),
    frozenset(("beta_strand_torsion_run", "loop_boundary_torsion_run")),
}


@dataclass(frozen=True)
class ChunkNode:
    uid: str
    source_dataset: str
    source_record_id: str
    chunk_type: str
    ramapath_modes: str
    start: int
    end: int
    offsets: frozenset[int]
    residue_count: int
    row: dict[str, str]

    @property
    def node_class(self) -> str:
        if self.chunk_type in CONTEXT_CHUNK_TYPES:
            return "context_imprint"
        if self.chunk_type in PHYSICAL_CHUNK_TYPES:
            return "physical_motif"
        if self.chunk_type in SECONDARY_CHUNK_TYPES:
            return "secondary_torsion"
        if self.chunk_type == "sequence_window":
            return "sequence_window"
        return "other"

    @property
    def is_context(self) -> bool:
        return self.chunk_type in CONTEXT_CHUNK_TYPES

    @property
    def is_physical(self) -> bool:
        return self.chunk_type in PHYSICAL_CHUNK_TYPES


def parse_offsets(value: object) -> frozenset[int]:
    offsets: set[int] = set()
    for part in str(value or "").split(";"):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            left, right = part.split("-", 1)
            start = row_int(left, default=0)
            end = row_int(right, default=-1)
            if end >= start:
                offsets.update(range(start, end + 1))
        else:
            offsets.add(row_int(part))
    return frozenset(offsets)


def make_nodes(chunk_rows: list[dict[str, str]]) -> list[ChunkNode]:
    nodes: list[ChunkNode] = []
    for row in chunk_rows:
        offsets = parse_offsets(row.get("residue_offsets", ""))
        if not offsets:
            continue
        nodes.append(
            ChunkNode(
                uid=row.get("chunk_uid", ""),
                source_dataset=row.get("source_dataset", ""),
                source_record_id=row.get("source_record_id", ""),
                chunk_type=row.get("chunk_type", ""),
                ramapath_modes=row.get("ramapath_modes", ""),
                start=row_int(row.get("start_offset"), default=min(offsets)),
                end=row_int(row.get("end_offset"), default=max(offsets)),
                offsets=offsets,
                residue_count=row_int(row.get("residue_count"), default=len(offsets)),
                row=row,
            )
        )
    return nodes


def node_priority(node: ChunkNode) -> int:
    if node.is_context:
        return 5
    if node.chunk_type in {"beta_sheet_hbond_pair", "cysteine_pair_backbone_candidate"}:
        return 4
    if node.is_physical:
        return 3
    if node.chunk_type in SECONDARY_CHUNK_TYPES:
        return 2
    if node.chunk_type == "sequence_window":
        return 1
    return 0


def sorted_pair(uid_a: str, uid_b: str) -> tuple[str, str]:
    return (uid_a, uid_b) if uid_a < uid_b else (uid_b, uid_a)


def sequence_gap(a: ChunkNode, b: ChunkNode) -> int:
    if a.end < b.start:
        return b.start - a.end - 1
    if b.end < a.start:
        return a.start - b.end - 1
    return 0


def relation_for(
    evidence_types: set[str],
    physical_edge_types: set[str],
    context_chunk_types: set[str],
) -> str:
    if "state_competition" in evidence_types:
        return "competing_local_explanations"
    if context_chunk_types:
        return "context_imprint_bias_candidate"
    if physical_edge_types:
        return "stabilizing_physical_constraint"
    if "overlap" in evidence_types:
        return "shared_local_state_constraint"
    if "sequence_proximity" in evidence_types:
        return "neighbor_state_coupling"
    return "weak_coupling"


def add_pair(
    accumulator: dict[tuple[str, str], dict[str, object]],
    node_a: ChunkNode,
    node_b: ChunkNode,
    *,
    evidence_type: str,
    score: float,
    shared_residue_count: int = 0,
    jaccard: float = 0.0,
    min_sequence_gap: int | None = None,
    physical_edge_type: str = "",
) -> None:
    if node_a.uid == node_b.uid:
        return
    uid_a, uid_b = sorted_pair(node_a.uid, node_b.uid)
    if uid_a == node_a.uid:
        first, second = node_a, node_b
    else:
        first, second = node_b, node_a

    key = (uid_a, uid_b)
    item = accumulator.get(key)
    if item is None:
        item = {
            "source_dataset": first.source_dataset,
            "source_record_id": first.source_record_id,
            "chunk_uid_a": uid_a,
            "chunk_uid_b": uid_b,
            "chunk_type_a": first.chunk_type,
            "chunk_type_b": second.chunk_type,
            "evidence_types": set(),
            "physical_edge_types": set(),
            "context_chunk_types": set(),
            "coupling_score": 0.0,
            "shared_residue_count": 0,
            "jaccard": 0.0,
            "min_sequence_gap": "",
        }
        accumulator[key] = item

    item["evidence_types"].add(evidence_type)  # type: ignore[union-attr]
    if physical_edge_type:
        item["physical_edge_types"].add(physical_edge_type)  # type: ignore[union-attr]
    if first.is_context:
        item["context_chunk_types"].add(first.chunk_type)  # type: ignore[union-attr]
    if second.is_context:
        item["context_chunk_types"].add(second.chunk_type)  # type: ignore[union-attr]

    if frozenset((first.chunk_type, second.chunk_type)) in COMPETING_TYPES:
        item["evidence_types"].add("state_competition")  # type: ignore[union-attr]
        score += 0.75
    if first.is_context or second.is_context:
        score += 0.75
    if physical_edge_type:
        score += 1.25

    item["coupling_score"] = row_float(item["coupling_score"]) + score
    item["shared_residue_count"] = max(row_int(item["shared_residue_count"]), shared_residue_count)
    item["jaccard"] = max(row_float(item["jaccard"]), jaccard)
    if min_sequence_gap is not None:
        current = item["min_sequence_gap"]
        item["min_sequence_gap"] = min(row_int(current, default=min_sequence_gap), min_sequence_gap) if current != "" else min_sequence_gap


def build_record_couplings(
    nodes: list[ChunkNode],
    edge_rows: list[dict[str, str]],
    *,
    min_overlap_residues: int = 2,
    min_overlap_jaccard: float = 0.18,
    max_sequence_gap: int = 3,
    max_edges_per_chunk: int = 16,
    max_physical_expansion: int = 80,
) -> list[dict[str, object]]:
    by_uid = {node.uid: node for node in nodes}
    residue_to_nodes: dict[int, list[ChunkNode]] = defaultdict(list)
    for node in nodes:
        for offset in node.offsets:
            residue_to_nodes[offset].append(node)

    accumulator: dict[tuple[str, str], dict[str, object]] = {}

    pair_shared: Counter[tuple[str, str]] = Counter()
    for member_nodes in residue_to_nodes.values():
        if len(member_nodes) < 2:
            continue
        ordered = sorted(member_nodes, key=lambda item: (-node_priority(item), item.uid))
        for node_a, node_b in combinations(ordered, 2):
            pair_shared[sorted_pair(node_a.uid, node_b.uid)] += 1

    for (uid_a, uid_b), shared_count in pair_shared.items():
        node_a = by_uid[uid_a]
        node_b = by_uid[uid_b]
        union_count = len(node_a.offsets | node_b.offsets)
        jaccard = shared_count / union_count if union_count else 0.0
        if shared_count < min_overlap_residues and jaccard < min_overlap_jaccard:
            continue
        containment = shared_count / max(1, min(len(node_a.offsets), len(node_b.offsets)))
        add_pair(
            accumulator,
            node_a,
            node_b,
            evidence_type="overlap",
            score=0.5 + containment + jaccard,
            shared_residue_count=shared_count,
            jaccard=jaccard,
            min_sequence_gap=sequence_gap(node_a, node_b),
        )

    sorted_nodes = sorted(nodes, key=lambda item: (item.start, item.end, item.uid))
    for index, node_a in enumerate(sorted_nodes):
        seen = 0
        for node_b in sorted_nodes[index + 1 :]:
            if node_b.start > node_a.end + max_sequence_gap + 1:
                break
            if node_a.offsets & node_b.offsets:
                continue
            gap = sequence_gap(node_a, node_b)
            if gap <= max_sequence_gap:
                add_pair(
                    accumulator,
                    node_a,
                    node_b,
                    evidence_type="sequence_proximity",
                    score=max(0.1, (max_sequence_gap + 1 - gap) / (max_sequence_gap + 1)),
                    min_sequence_gap=gap,
                )
                seen += 1
            if seen >= max_edges_per_chunk:
                break

    for edge in edge_rows:
        uid = edge.get("chunk_uid", "")
        if uid not in by_uid:
            continue
        left = row_int(edge.get("residue_offset_i"), default=-1)
        right = row_int(edge.get("residue_offset_j"), default=-1)
        if left < 0 or right < 0:
            continue
        left_nodes = sorted(residue_to_nodes.get(left, []), key=lambda item: (-node_priority(item), item.uid))
        right_nodes = sorted(residue_to_nodes.get(right, []), key=lambda item: (-node_priority(item), item.uid))
        if len(left_nodes) * len(right_nodes) > max_physical_expansion:
            left_nodes = left_nodes[: max(1, int(max_physical_expansion**0.5))]
            right_nodes = right_nodes[: max(1, int(max_physical_expansion**0.5))]
        for node_a in left_nodes:
            for node_b in right_nodes:
                if node_a.uid == node_b.uid:
                    continue
                add_pair(
                    accumulator,
                    node_a,
                    node_b,
                    evidence_type="physical_residue_edge",
                    score=1.0,
                    min_sequence_gap=sequence_gap(node_a, node_b),
                    physical_edge_type=edge.get("edge_type", ""),
                )

    rows = []
    degree: Counter[str] = Counter()
    for item in sorted(
        accumulator.values(),
        key=lambda edge: (-row_float(edge["coupling_score"]), str(edge["chunk_uid_a"]), str(edge["chunk_uid_b"])),
    ):
        uid_a = str(item["chunk_uid_a"])
        uid_b = str(item["chunk_uid_b"])
        if degree[uid_a] >= max_edges_per_chunk or degree[uid_b] >= max_edges_per_chunk:
            continue
        evidence_types = item["evidence_types"]
        physical_edge_types = item["physical_edge_types"]
        context_chunk_types = item["context_chunk_types"]
        relation = relation_for(evidence_types, physical_edge_types, context_chunk_types)  # type: ignore[arg-type]
        row = {
            **{key: value for key, value in item.items() if key not in {"evidence_types", "physical_edge_types", "context_chunk_types"}},
            "evidence_types": ";".join(sorted(evidence_types)),  # type: ignore[arg-type]
            "physical_edge_types": ";".join(sorted(physical_edge_types)),  # type: ignore[arg-type]
            "context_chunk_types": ";".join(sorted(context_chunk_types)),  # type: ignore[arg-type]
            "ramapath_relation": relation,
        }
        rows.append(row)
        degree[uid_a] += 1
        degree[uid_b] += 1
    return rows


def group_rows_by_record(rows: list[dict[str, str]]) -> dict[tuple[str, str], list[dict[str, str]]]:
    grouped: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[(row.get("source_dataset", ""), row.get("source_record_id", ""))].append(row)
    return grouped


def node_rows(nodes: list[ChunkNode]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for node in nodes:
        rows.append(
            {
                "source_dataset": node.source_dataset,
                "source_record_id": node.source_record_id,
                "chunk_uid": node.uid,
                "chunk_type": node.chunk_type,
                "node_class": node.node_class,
                "ramapath_modes": node.ramapath_modes,
                "murugan_candidate": "murugan_candidate" in node.ramapath_modes,
                "residue_count": node.residue_count,
                "start_offset": node.start,
                "end_offset": node.end,
                "pdb_id": node.row.get("pdb_id", ""),
                "chain_id": node.row.get("chain_id", ""),
                "accession": node.row.get("accession", ""),
                "gene_name": node.row.get("gene_name", ""),
                "context_scope": node.row.get("context_scope", ""),
            }
        )
    return rows


def summarize_edges(edges: list[dict[str, object]]) -> list[dict[str, object]]:
    counts: Counter[tuple[str, str]] = Counter()
    relation_counts: Counter[str] = Counter()
    for edge in edges:
        counts[(str(edge.get("source_dataset", "")), str(edge.get("ramapath_relation", "")))] += 1
        relation_counts[str(edge.get("ramapath_relation", ""))] += 1
    rows = [
        {
            "source_dataset": source_dataset,
            "ramapath_relation": relation,
            "edge_count": count,
        }
        for (source_dataset, relation), count in sorted(counts.items())
    ]
    rows.append(
        {
            "source_dataset": "ALL",
            "ramapath_relation": "total",
            "edge_count": sum(relation_counts.values()),
        }
    )
    return rows


def build_coupling_graph(
    chunk_registry_path: str | Path,
    chunk_edges_path: str | Path,
    *,
    limit_records: int | None = None,
    max_edges_per_chunk: int = 16,
    min_overlap_residues: int = 2,
    min_overlap_jaccard: float = 0.18,
    max_sequence_gap: int = 3,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    chunk_rows = read_csv(chunk_registry_path)
    edge_rows = read_csv(chunk_edges_path)
    chunks_by_record = group_rows_by_record(chunk_rows)
    edges_by_record = group_rows_by_record(edge_rows)

    all_nodes: list[dict[str, object]] = []
    all_edges: list[dict[str, object]] = []
    record_items = sorted(chunks_by_record.items())
    if limit_records is not None:
        record_items = record_items[:limit_records]

    for record_key, rows in record_items:
        nodes = make_nodes(rows)
        all_nodes.extend(node_rows(nodes))
        all_edges.extend(
            build_record_couplings(
                nodes,
                edges_by_record.get(record_key, []),
                min_overlap_residues=min_overlap_residues,
                min_overlap_jaccard=min_overlap_jaccard,
                max_sequence_gap=max_sequence_gap,
                max_edges_per_chunk=max_edges_per_chunk,
            )
        )
    return all_nodes, all_edges


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build a higher-order chunk coupling graph from a Psibelius chunk registry.")
    parser.add_argument("--chunk-registry", type=Path, default=Path("data/psibelius_chunks_experimental_priority_lite/chunk_registry.csv"))
    parser.add_argument("--chunk-edges", type=Path, default=Path("data/psibelius_chunks_experimental_priority_lite/chunk_edges.csv"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/psibelius_chunk_couplings_lite"))
    parser.add_argument("--limit-records", type=int, default=None)
    parser.add_argument("--max-edges-per-chunk", type=int, default=16)
    parser.add_argument("--min-overlap-residues", type=int, default=2)
    parser.add_argument("--min-overlap-jaccard", type=float, default=0.18)
    parser.add_argument("--max-sequence-gap", type=int, default=3)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    nodes, edges = build_coupling_graph(
        args.chunk_registry,
        args.chunk_edges,
        limit_records=args.limit_records,
        max_edges_per_chunk=args.max_edges_per_chunk,
        min_overlap_residues=args.min_overlap_residues,
        min_overlap_jaccard=args.min_overlap_jaccard,
        max_sequence_gap=args.max_sequence_gap,
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.out_dir / "chunk_coupling_nodes.csv", nodes)
    write_csv(args.out_dir / "chunk_coupling_edges.csv", edges)
    write_csv(args.out_dir / "chunk_coupling_summary.csv", summarize_edges(edges))
    metadata = {
        "node_count": len(nodes),
        "edge_count": len(edges),
        "chunk_registry": str(args.chunk_registry),
        "chunk_edges": str(args.chunk_edges),
        "limit_records": args.limit_records,
        "max_edges_per_chunk": args.max_edges_per_chunk,
        "min_overlap_residues": args.min_overlap_residues,
        "min_overlap_jaccard": args.min_overlap_jaccard,
        "max_sequence_gap": args.max_sequence_gap,
        "note": "Chunk nodes are local explanations; edges are capped coupling evidence for hierarchical Psibelius message passing.",
    }
    (args.out_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")
    print(f"Done: {len(nodes)} chunk nodes, {len(edges)} coupling edges. Output: {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
