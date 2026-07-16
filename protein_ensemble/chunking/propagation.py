from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path

from protein_ensemble.chunking.registry import row_float, row_int, write_csv


CONTEXT_SCENARIOS = {
    "baseline": set(),
    "interface_removed": {"interface_context_segment"},
    "ligand_removed": {"hetero_context_segment"},
    "metal_removed": {"metal_context_segment", "zinc_context_segment"},
    "water_network_altered": {"dense_packing_context_segment"},
}
CONTEXT_TYPES = set().union(*CONTEXT_SCENARIOS.values())
STRUCTURAL_TYPES = {
    "alpha_helix_torsion_run",
    "beta_strand_torsion_run",
    "loop_boundary_torsion_run",
    "beta_turn_geometry",
    "beta_sheet_hbond_pair",
    "backbone_hbond_motif",
    "cysteine_pair_backbone_candidate",
    "sequence_window",
}
RELATION_MULTIPLIER = {
    "stabilizing_physical_constraint": 1.0,
    "context_imprint_bias_candidate": 0.92,
    "competing_local_explanations": 0.85,
    "shared_local_state_constraint": 0.78,
    "neighbor_state_coupling": 0.55,
    "weak_coupling": 0.35,
}


@dataclass
class ChunkNodeState:
    chunk_uid: str
    source_record_id: str
    source_dataset: str
    chunk_type: str
    node_class: str
    start_offset: int
    end_offset: int
    residue_count: int
    gene_name: str = ""
    accession: str = ""
    pdb_id: str = ""
    chain_id: str = ""
    context_scope: str = ""
    residue_offsets: set[int] = field(default_factory=set)
    uniprot_positions: set[int] = field(default_factory=set)
    basin_counts: Counter[str] = field(default_factory=Counter)
    mean_torsion_displacement_deg: float = 0.0
    max_torsion_displacement_deg: float = 0.0
    high_torsion_fraction: float = 0.0
    mean_context_change_score: float = 0.0
    max_context_change_score: float = 0.0
    abs_interface_delta: float = 0.0
    abs_ligand_delta: float = 0.0
    abs_ion_delta: float = 0.0
    abs_zinc_delta: float = 0.0
    degree: int = 0
    weighted_degree: float = 0.0
    relation_diversity: int = 0
    nucleation_score: float = 0.0
    evidence: str = ""


@dataclass(frozen=True)
class PairKey:
    chunk_id: str
    accession: str
    gene_name: str
    context_a: str
    context_b: str
    structure_a: str
    structure_b: str

    @property
    def state_pair(self) -> str:
        return f"{self.context_a}->{self.context_b}"

    @property
    def safe_id(self) -> str:
        raw = f"{self.chunk_id}__{self.context_a}__to__{self.context_b}"
        return "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in raw)


def stream_csv(path: str | Path):
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        yield from csv.DictReader(handle)


def read_transition_pairs(path: str | Path, *, accessions: set[str] | None = None) -> dict[PairKey, list[dict[str, str]]]:
    pairs: dict[PairKey, list[dict[str, str]]] = defaultdict(list)
    for row in stream_csv(path):
        accession = row.get("accession", "")
        if accessions and accession not in accessions:
            continue
        context_a = row.get("context_a") or row.get("state_a", "")
        context_b = row.get("context_b") or row.get("state_b", "")
        if not context_a or not context_b:
            continue
        key = PairKey(
            chunk_id=row.get("chunk_id") or row.get("protein_id", ""),
            accession=accession,
            gene_name=row.get("gene_name", ""),
            context_a=context_a,
            context_b=context_b,
            structure_a=row.get("structure_a", ""),
            structure_b=row.get("structure_b", ""),
        )
        pairs[key].append(row)
    return dict(pairs)


def load_nodes(path: str | Path, source_record_ids: set[str]) -> dict[str, dict[str, str]]:
    nodes: dict[str, dict[str, str]] = {}
    for row in stream_csv(path):
        if row.get("source_record_id", "") not in source_record_ids:
            continue
        uid = row.get("chunk_uid", "")
        if uid:
            nodes[uid] = row
    return nodes


def load_edges(path: str | Path, source_record_ids: set[str], node_uids: set[str]) -> dict[str, list[dict[str, str]]]:
    by_record: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in stream_csv(path):
        record_id = row.get("source_record_id", "")
        if record_id not in source_record_ids:
            continue
        if row.get("chunk_uid_a", "") not in node_uids or row.get("chunk_uid_b", "") not in node_uids:
            continue
        by_record[record_id].append(row)
    return by_record


def load_chunk_residues(path: str | Path, source_record_ids: set[str], node_uids: set[str]) -> dict[str, list[dict[str, str]]]:
    by_uid: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in stream_csv(path):
        if row.get("source_record_id", "") not in source_record_ids:
            continue
        uid = row.get("chunk_uid", "")
        if uid in node_uids:
            by_uid[uid].append(row)
    return by_uid


def transition_by_position(rows: list[dict[str, str]]) -> dict[int, dict[str, str]]:
    by_position: dict[int, dict[str, str]] = {}
    for row in rows:
        position = row_int(row.get("uniprot_position") or row.get("residue_index"), default=0)
        if position:
            by_position[position] = row
    return by_position


def build_chunk_states(
    pair: PairKey,
    transition_rows: list[dict[str, str]],
    node_rows: dict[str, dict[str, str]],
    residue_rows_by_uid: dict[str, list[dict[str, str]]],
    edges: list[dict[str, str]],
) -> dict[str, ChunkNodeState]:
    transition = transition_by_position(transition_rows)
    degree: Counter[str] = Counter()
    weighted_degree: Counter[str] = Counter()
    relation_sets: dict[str, set[str]] = defaultdict(set)
    for edge in edges:
        uid_a = edge.get("chunk_uid_a", "")
        uid_b = edge.get("chunk_uid_b", "")
        score = row_float(edge.get("coupling_score"), default=0.0)
        relation = edge.get("ramapath_relation", "")
        for uid in (uid_a, uid_b):
            degree[uid] += 1
            weighted_degree[uid] += score
            if relation:
                relation_sets[uid].add(relation)

    max_weighted_degree = max(weighted_degree.values() or [1.0])
    states: dict[str, ChunkNodeState] = {}
    for uid, row in node_rows.items():
        if row.get("source_record_id", "") != pair.context_a:
            continue
        residues = residue_rows_by_uid.get(uid, [])
        positions: set[int] = set()
        offsets: set[int] = set()
        basin_counts: Counter[str] = Counter()
        torsions: list[float] = []
        context_scores: list[float] = []
        interface_deltas: list[float] = []
        ligand_deltas: list[float] = []
        ion_deltas: list[float] = []
        zinc_deltas: list[float] = []

        for residue in residues:
            offset = row_int(residue.get("residue_offset"), default=-1)
            position = row_int(residue.get("uniprot_position"), default=0)
            if offset >= 0:
                offsets.add(offset)
            if position:
                positions.add(position)
            basin = residue.get("ramachandran_basin", "")
            if basin:
                basin_counts[basin] += 1

            transition_row = transition.get(position)
            if transition_row is None:
                continue
            torsion = row_float(transition_row.get("torsion_displacement_deg"), default=0.0)
            context_change = row_float(transition_row.get("context_change_score"), default=0.0)
            torsions.append(torsion)
            context_scores.append(context_change)
            interface_deltas.append(abs(row_float(transition_row.get("external_contact_delta") or transition_row.get("interface_contact_delta"), default=0.0)))
            ligand_deltas.append(abs(row_float(transition_row.get("ligand_atom_delta_6A"), default=0.0)))
            ion_deltas.append(abs(row_float(transition_row.get("ion_count_delta_6A"), default=0.0)))
            zinc_deltas.append(abs(row_float(transition_row.get("zinc_count_delta_6A"), default=0.0)))

        mean_torsion = sum(torsions) / len(torsions) if torsions else 0.0
        max_torsion = max(torsions or [0.0])
        high_torsion_fraction = sum(1 for value in torsions if value >= 60.0) / len(torsions) if torsions else 0.0
        mean_context = sum(context_scores) / len(context_scores) if context_scores else 0.0
        max_context = max(context_scores or [0.0])
        centrality = math.log1p(weighted_degree[uid]) / max(1e-8, math.log1p(max_weighted_degree))
        relation_diversity = len(relation_sets.get(uid, set()))
        relation_score = min(1.0, relation_diversity / 4.0)
        geometry_score = min(1.0, (mean_torsion / 120.0) * 0.55 + (max_torsion / 180.0) * 0.25 + high_torsion_fraction * 0.20)
        context_score = min(
            1.0,
            (mean_context / 6.0) * 0.55
            + (max_context / 8.0) * 0.20
            + min(1.0, sum(interface_deltas) / max(1.0, 10.0 * max(1, len(interface_deltas)))) * 0.15
            + min(1.0, (sum(ligand_deltas) + sum(ion_deltas) + sum(zinc_deltas)) / max(1.0, 4.0 * max(1, len(ligand_deltas)))) * 0.10,
        )
        type_score = 0.15 if row.get("node_class") == "context_imprint" else 0.10 if row.get("node_class") == "physical_motif" else 0.0
        nucleation_score = min(1.0, 0.46 * geometry_score + 0.28 * context_score + 0.20 * centrality + 0.06 * relation_score + type_score)
        evidence = (
            f"mean_torsion={mean_torsion:.2f};max_torsion={max_torsion:.2f};"
            f"high_torsion_fraction={high_torsion_fraction:.2f};mean_context={mean_context:.2f};"
            f"max_context={max_context:.2f};weighted_degree={weighted_degree[uid]:.2f};"
            f"relation_diversity={relation_diversity}"
        )
        states[uid] = ChunkNodeState(
            chunk_uid=uid,
            source_record_id=row.get("source_record_id", ""),
            source_dataset=row.get("source_dataset", ""),
            chunk_type=row.get("chunk_type", ""),
            node_class=row.get("node_class", ""),
            start_offset=row_int(row.get("start_offset"), default=min(offsets) if offsets else 0),
            end_offset=row_int(row.get("end_offset"), default=max(offsets) if offsets else 0),
            residue_count=row_int(row.get("residue_count"), default=len(offsets)),
            gene_name=row.get("gene_name", pair.gene_name),
            accession=row.get("accession", pair.accession),
            pdb_id=row.get("pdb_id", pair.structure_a),
            chain_id=row.get("chain_id", ""),
            context_scope=row.get("context_scope", ""),
            residue_offsets=offsets,
            uniprot_positions=positions,
            basin_counts=basin_counts,
            mean_torsion_displacement_deg=mean_torsion,
            max_torsion_displacement_deg=max_torsion,
            high_torsion_fraction=high_torsion_fraction,
            mean_context_change_score=mean_context,
            max_context_change_score=max_context,
            abs_interface_delta=sum(interface_deltas),
            abs_ligand_delta=sum(ligand_deltas),
            abs_ion_delta=sum(ion_deltas),
            abs_zinc_delta=sum(zinc_deltas),
            degree=degree[uid],
            weighted_degree=weighted_degree[uid],
            relation_diversity=relation_diversity,
            nucleation_score=nucleation_score,
            evidence=evidence,
        )
    return states


def context_types(edge: dict[str, str]) -> set[str]:
    return {item for item in str(edge.get("context_chunk_types", "")).split(";") if item}


def directed_edges_for_pair(
    states: dict[str, ChunkNodeState],
    edges: list[dict[str, str]],
    *,
    scenario: str = "baseline",
) -> list[dict[str, object]]:
    removed_context_types = CONTEXT_SCENARIOS.get(scenario, set())
    directed: list[dict[str, object]] = []
    for edge in edges:
        uid_a = edge.get("chunk_uid_a", "")
        uid_b = edge.get("chunk_uid_b", "")
        if uid_a not in states or uid_b not in states:
            continue
        state_a = states[uid_a]
        state_b = states[uid_b]
        edge_context_types = context_types(edge)
        context_penalty = 1.0
        if removed_context_types & edge_context_types:
            context_penalty = 0.18
        elif removed_context_types and (
            state_a.chunk_type in removed_context_types or state_b.chunk_type in removed_context_types
        ):
            context_penalty = 0.25

        if state_a.chunk_type in CONTEXT_TYPES and state_b.chunk_type not in CONTEXT_TYPES:
            source, target = state_a, state_b
            direction_rule = "context_to_structure"
        elif state_b.chunk_type in CONTEXT_TYPES and state_a.chunk_type not in CONTEXT_TYPES:
            source, target = state_b, state_a
            direction_rule = "context_to_structure"
        elif state_a.nucleation_score >= state_b.nucleation_score:
            source, target = state_a, state_b
            direction_rule = "higher_nucleation_score"
        else:
            source, target = state_b, state_a
            direction_rule = "higher_nucleation_score"

        relation = edge.get("ramapath_relation", "weak_coupling")
        relation_multiplier = RELATION_MULTIPLIER.get(relation, 0.5)
        raw_score = row_float(edge.get("coupling_score"), default=0.0)
        coupling_strength = min(1.0, math.log1p(raw_score) / math.log1p(55.0))
        influence_weight = min(
            1.0,
            (0.35 + 0.65 * source.nucleation_score) * coupling_strength * relation_multiplier * context_penalty,
        )
        if influence_weight <= 0:
            continue
        directed.append(
            {
                "source_chunk": source.chunk_uid,
                "target_chunk": target.chunk_uid,
                "source_chunk_type": source.chunk_type,
                "target_chunk_type": target.chunk_type,
                "direction_rule": direction_rule,
                "ramapath_relation": relation,
                "influence_weight": influence_weight,
                "source_nucleation_score": source.nucleation_score,
                "target_nucleation_score": target.nucleation_score,
                "context_scenario": scenario,
                "context_penalty": context_penalty,
                "evidence_types": edge.get("evidence_types", ""),
                "physical_edge_types": edge.get("physical_edge_types", ""),
                "context_chunk_types": edge.get("context_chunk_types", ""),
            }
        )
    directed.sort(key=lambda row: (-row_float(row["influence_weight"]), str(row["source_chunk"]), str(row["target_chunk"])))
    return directed


def simulate_propagation(
    states: dict[str, ChunkNodeState],
    directed_edges: list[dict[str, object]],
    seed_uid: str,
    *,
    max_steps: int = 24,
    activation_threshold: float = 0.08,
    decay: float = 0.82,
) -> list[dict[str, object]]:
    outgoing: dict[str, list[dict[str, object]]] = defaultdict(list)
    for edge in directed_edges:
        outgoing[str(edge["source_chunk"])].append(edge)

    activation: dict[str, float] = {seed_uid: states[seed_uid].nucleation_score}
    parent: dict[str, str] = {seed_uid: ""}
    order: list[str] = []
    queue: deque[str] = deque([seed_uid])

    while queue and len(order) < max_steps:
        uid = queue.popleft()
        if uid in order:
            continue
        order.append(uid)
        source_activation = activation[uid]
        for edge in outgoing.get(uid, []):
            target = str(edge["target_chunk"])
            candidate = source_activation * row_float(edge["influence_weight"]) * decay
            if candidate < activation_threshold or candidate <= activation.get(target, 0.0):
                continue
            activation[target] = candidate
            parent[target] = uid
            queue.append(target)

    affected_positions: set[int] = set()
    rows: list[dict[str, object]] = []
    cumulative_torsion = 0.0
    cumulative_context = 0.0
    for step, uid in enumerate(order):
        state = states[uid]
        affected_positions.update(state.uniprot_positions or state.residue_offsets)
        cumulative_torsion += state.mean_torsion_displacement_deg
        cumulative_context += state.mean_context_change_score
        rows.append(
            {
                "propagation_order": step,
                "chunk_uid": uid,
                "parent_chunk": parent.get(uid, ""),
                "chunk_type": state.chunk_type,
                "node_class": state.node_class,
                "activation": activation.get(uid, 0.0),
                "nucleation_score": state.nucleation_score,
                "mean_torsion_displacement_deg": state.mean_torsion_displacement_deg,
                "mean_context_change_score": state.mean_context_change_score,
                "affected_residue_count": len(affected_positions),
                "cumulative_ramapath_shift": cumulative_torsion,
                "cumulative_context_change": cumulative_context,
                "basin_summary": ";".join(f"{key}:{value}" for key, value in sorted(state.basin_counts.items())),
                "residue_positions": compact_positions(state.uniprot_positions or state.residue_offsets),
            }
        )
    return rows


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


def top_nucleation_rows(pair: PairKey, states: dict[str, ChunkNodeState], top_n: int) -> list[dict[str, object]]:
    ordered = sorted(states.values(), key=lambda item: (-item.nucleation_score, -item.max_torsion_displacement_deg, item.chunk_uid))
    rows: list[dict[str, object]] = []
    for rank, state in enumerate(ordered[:top_n], start=1):
        rows.append(
            {
                "protein": pair.gene_name or pair.accession or pair.chunk_id,
                "chunk_id": pair.chunk_id,
                "accession": pair.accession,
                "state_pair": pair.state_pair,
                "state_a": pair.context_a,
                "state_b": pair.context_b,
                "rank": rank,
                "chunk_uid": state.chunk_uid,
                "chunk_type": state.chunk_type,
                "node_class": state.node_class,
                "nucleation_score": state.nucleation_score,
                "mean_torsion_displacement_deg": state.mean_torsion_displacement_deg,
                "max_torsion_displacement_deg": state.max_torsion_displacement_deg,
                "mean_context_change_score": state.mean_context_change_score,
                "weighted_degree": state.weighted_degree,
                "affected_positions": compact_positions(state.uniprot_positions or state.residue_offsets),
                "evidence": state.evidence,
            }
        )
    return rows


def write_pair_artifacts(
    pair: PairKey,
    directed_edges: list[dict[str, object]],
    cascade_rows: list[dict[str, object]],
    out_dir: Path,
) -> tuple[Path, Path, Path]:
    graph_dir = out_dir / "propagation_graphs"
    map_dir = out_dir / "ramapath_propagation_maps"
    diagram_dir = out_dir / "propagation_diagrams"
    graph_dir.mkdir(parents=True, exist_ok=True)
    map_dir.mkdir(parents=True, exist_ok=True)
    diagram_dir.mkdir(parents=True, exist_ok=True)
    graph_path = graph_dir / f"{pair.safe_id}_directed_edges.csv"
    map_path = map_dir / f"{pair.safe_id}_ramapath_map.csv"
    diagram_path = diagram_dir / f"{pair.safe_id}.txt"
    write_csv(graph_path, directed_edges)
    write_csv(map_path, cascade_rows)
    diagram_lines = [f"{pair.gene_name or pair.accession} {pair.state_pair}"]
    for row in cascade_rows[:20]:
        prefix = "  " * min(row_int(row["propagation_order"]), 8)
        diagram_lines.append(
            f"{prefix}{row['propagation_order']}: {row['chunk_type']} "
            f"activation={row_float(row['activation']):.3f} "
            f"torsion={row_float(row['mean_torsion_displacement_deg']):.1f}"
        )
    diagram_path.write_text("\n".join(diagram_lines) + "\n", encoding="utf-8")
    return graph_path, map_path, diagram_path


def scenario_summary(
    pair: PairKey,
    states: dict[str, ChunkNodeState],
    edges: list[dict[str, str]],
    seed_uid: str,
    *,
    baseline_affected: int,
    max_steps: int,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for scenario in CONTEXT_SCENARIOS:
        directed = directed_edges_for_pair(states, edges, scenario=scenario)
        cascade = simulate_propagation(states, directed, seed_uid, max_steps=max_steps)
        affected = row_int(cascade[-1]["affected_residue_count"], default=0) if cascade else 0
        mean_activation = (
            sum(row_float(row["activation"]) for row in cascade) / len(cascade)
            if cascade
            else 0.0
        )
        rows.append(
            {
                "protein": pair.gene_name or pair.accession or pair.chunk_id,
                "chunk_id": pair.chunk_id,
                "accession": pair.accession,
                "state_pair": pair.state_pair,
                "scenario": scenario,
                "seed_chunk": seed_uid,
                "cascade_length": len(cascade),
                "affected_residue_count": affected,
                "affected_residue_delta_vs_baseline": affected - baseline_affected,
                "mean_activation": mean_activation,
                "endpoint_chunk": cascade[-1]["chunk_uid"] if cascade else "",
                "endpoint_basin_summary": cascade[-1]["basin_summary"] if cascade else "",
            }
        )
    return rows


def occupancy_row(pair: PairKey, cascade_rows: list[dict[str, object]], seed_score: float) -> dict[str, object]:
    affected = row_int(cascade_rows[-1]["affected_residue_count"], default=0) if cascade_rows else 0
    cumulative_shift = row_float(cascade_rows[-1]["cumulative_ramapath_shift"], default=0.0) if cascade_rows else 0.0
    cumulative_context = row_float(cascade_rows[-1]["cumulative_context_change"], default=0.0) if cascade_rows else 0.0
    switch_logit = seed_score * 2.2 + min(2.0, cumulative_shift / 600.0) + min(1.5, cumulative_context / 25.0) + min(1.0, affected / 80.0) - 2.0
    basin_b = 1.0 / (1.0 + math.exp(-switch_logit))
    return {
        "protein": pair.gene_name or pair.accession or pair.chunk_id,
        "chunk_id": pair.chunk_id,
        "accession": pair.accession,
        "state_pair": pair.state_pair,
        "basin_a_probability": 1.0 - basin_b,
        "basin_b_probability": basin_b,
        "affected_residue_count": affected,
        "cumulative_ramapath_shift": cumulative_shift,
        "cumulative_context_change": cumulative_context,
        "note": "Coarse graph-statistical estimate; not an MD free energy.",
    }


def build_propagation_layer(
    *,
    coupling_nodes_path: Path,
    coupling_edges_path: Path,
    chunk_residues_path: Path,
    transition_comparisons_path: Path,
    out_dir: Path,
    accessions: set[str] | None = None,
    max_pairs: int | None = None,
    top_nucleation: int = 5,
    max_steps: int = 24,
) -> dict[str, object]:
    pairs = read_transition_pairs(transition_comparisons_path, accessions=accessions)
    ordered_pairs = sorted(pairs.items(), key=lambda item: (item[0].gene_name, item[0].state_pair))
    if max_pairs is not None:
        ordered_pairs = ordered_pairs[:max_pairs]

    source_record_ids = {pair.context_a for pair, _ in ordered_pairs}
    node_rows = load_nodes(coupling_nodes_path, source_record_ids)
    edge_rows_by_record = load_edges(coupling_edges_path, source_record_ids, set(node_rows))
    residue_rows_by_uid = load_chunk_residues(chunk_residues_path, source_record_ids, set(node_rows))

    out_dir.mkdir(parents=True, exist_ok=True)
    nucleation_rows: list[dict[str, object]] = []
    cascade_summary_rows: list[dict[str, object]] = []
    context_perturbation_rows: list[dict[str, object]] = []
    occupancy_rows: list[dict[str, object]] = []
    processed_pair_count = 0
    skipped_pair_count = 0

    for pair, transition_rows in ordered_pairs:
        pair_nodes = {uid: row for uid, row in node_rows.items() if row.get("source_record_id", "") == pair.context_a}
        pair_edges = edge_rows_by_record.get(pair.context_a, [])
        if not pair_nodes or not pair_edges:
            skipped_pair_count += 1
            continue

        states = build_chunk_states(pair, transition_rows, pair_nodes, residue_rows_by_uid, pair_edges)
        if not states:
            skipped_pair_count += 1
            continue
        pair_nucleation_rows = top_nucleation_rows(pair, states, top_nucleation)
        nucleation_rows.extend(pair_nucleation_rows)
        seed_uid = str(pair_nucleation_rows[0]["chunk_uid"])
        directed = directed_edges_for_pair(states, pair_edges, scenario="baseline")
        cascade = simulate_propagation(states, directed, seed_uid, max_steps=max_steps)
        write_pair_artifacts(pair, directed, decorate_cascade(pair, cascade), out_dir)

        baseline_affected = row_int(cascade[-1]["affected_residue_count"], default=0) if cascade else 0
        context_perturbation_rows.extend(
            scenario_summary(
                pair,
                states,
                pair_edges,
                seed_uid,
                baseline_affected=baseline_affected,
                max_steps=max_steps,
            )
        )
        occupancy_rows.append(occupancy_row(pair, cascade, row_float(pair_nucleation_rows[0]["nucleation_score"])))
        cascade_summary_rows.append(
            {
                "protein": pair.gene_name or pair.accession or pair.chunk_id,
                "chunk_id": pair.chunk_id,
                "accession": pair.accession,
                "state_pair": pair.state_pair,
                "state_a": pair.context_a,
                "state_b": pair.context_b,
                "nucleation_chunk": seed_uid,
                "nucleation_score": pair_nucleation_rows[0]["nucleation_score"],
                "propagation_sequence": " -> ".join(str(row["chunk_uid"]) for row in cascade[:12]),
                "cascade_length": len(cascade),
                "affected_residue_count": baseline_affected,
                "endpoint_chunk": cascade[-1]["chunk_uid"] if cascade else "",
                "endpoint_basin": cascade[-1]["basin_summary"] if cascade else "",
                "graph_path": str(out_dir / "propagation_graphs" / f"{pair.safe_id}_directed_edges.csv"),
                "ramapath_map_path": str(out_dir / "ramapath_propagation_maps" / f"{pair.safe_id}_ramapath_map.csv"),
            }
        )
        processed_pair_count += 1

    write_csv(out_dir / "nucleation_chunks.csv", nucleation_rows)
    write_csv(out_dir / "fold_switch_cascades.csv", cascade_summary_rows)
    write_csv(out_dir / "context_perturbation_analysis.csv", context_perturbation_rows)
    write_csv(out_dir / "basin_occupancy_estimates.csv", occupancy_rows)
    metadata = {
        "processed_pair_count": processed_pair_count,
        "skipped_pair_count": skipped_pair_count,
        "nucleation_row_count": len(nucleation_rows),
        "cascade_count": len(cascade_summary_rows),
        "context_perturbation_row_count": len(context_perturbation_rows),
        "coupling_nodes": str(coupling_nodes_path),
        "coupling_edges": str(coupling_edges_path),
        "chunk_residues": str(chunk_residues_path),
        "transition_comparisons": str(transition_comparisons_path),
        "top_nucleation": top_nucleation,
        "max_steps": max_steps,
        "note": "Graph-based propagation only; no MD performed.",
    }
    (out_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")
    return metadata


def decorate_cascade(pair: PairKey, cascade: list[dict[str, object]]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for row in cascade:
        rows.append(
            {
                "protein": pair.gene_name or pair.accession or pair.chunk_id,
                "chunk_id": pair.chunk_id,
                "accession": pair.accession,
                "state_pair": pair.state_pair,
                **row,
            }
        )
    return rows


def parse_set(values: list[str] | None) -> set[str] | None:
    if not values:
        return None
    parsed = {item.strip() for value in values for item in value.split(",") if item.strip()}
    return parsed or None


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build graph-based chunk propagation cascades for Psibelius.")
    parser.add_argument("--coupling-nodes", type=Path, default=Path("data/psibelius_chunk_couplings_lite/chunk_coupling_nodes.csv"))
    parser.add_argument("--coupling-edges", type=Path, default=Path("data/psibelius_chunk_couplings_lite/chunk_coupling_edges.csv"))
    parser.add_argument("--chunk-residues", type=Path, default=Path("data/psibelius_chunks_experimental_priority_lite/chunk_residues.csv"))
    parser.add_argument("--transition-comparisons", type=Path, default=Path("data/human_candidate_context_experimental_expanded/context_source_comparisons.csv"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/psibelius_chunk_propagation"))
    parser.add_argument("--accession", action="append", default=None)
    parser.add_argument("--max-pairs", type=int, default=None)
    parser.add_argument("--top-nucleation", type=int, default=5)
    parser.add_argument("--max-steps", type=int, default=24)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    metadata = build_propagation_layer(
        coupling_nodes_path=args.coupling_nodes,
        coupling_edges_path=args.coupling_edges,
        chunk_residues_path=args.chunk_residues,
        transition_comparisons_path=args.transition_comparisons,
        out_dir=args.out_dir,
        accessions=parse_set(args.accession),
        max_pairs=args.max_pairs,
        top_nucleation=args.top_nucleation,
        max_steps=args.max_steps,
    )
    print(
        f"Done: {metadata['processed_pair_count']} propagation pairs, "
        f"{metadata['nucleation_row_count']} nucleation rows. Output: {args.out_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
