from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from protein_ensemble.benchmarks.context_layer import row_float, unique_join
from protein_ensemble.proteome.resolve_structures import safe_id


DEFAULT_RADII = (4.0, 6.0, 8.0, 12.0)
METAL_COORDINATING_AA = set("CHDE")
DEFAULT_ELEMENT_CHARGE = {
    "ZN": 2.0,
    "MG": 2.0,
    "CA": 2.0,
    "MN": 2.0,
    "FE": 2.0,
    "CU": 2.0,
    "NA": 1.0,
    "K": 1.0,
    "CL": -1.0,
}


@dataclass(frozen=True)
class PerturbationScenario:
    scenario_id: str
    context_id: str
    chunk_id: str
    accession: str
    gene_name: str
    source: str
    structure_id: str
    uniprot_position: int
    anchor_aa: str
    element: str
    residue_name: str
    charge: float
    placement_distance: float
    offset_x: float
    offset_y: float
    offset_z: float
    note: str = ""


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


def _to_int(value: object, default: int = 0) -> int:
    try:
        return int(str(value))
    except (TypeError, ValueError):
        return default


def _to_float(value: object, default: float = 0.0) -> float:
    try:
        parsed = float(str(value))
    except (TypeError, ValueError):
        return default
    if math.isnan(parsed):
        return default
    return parsed


def normalize_element(element: str) -> str:
    clean = "".join(ch for ch in element.upper().strip() if ch.isalpha())
    return clean or "ZN"


def scenario_id_for(
    context_id: str,
    uniprot_position: int,
    residue_name: str,
    *,
    prefix: str = "whatif",
) -> str:
    return safe_id(f"{prefix}_{context_id}_{residue_name}_{uniprot_position}")


def load_residue_rows(context_dir: str | Path) -> list[dict[str, str]]:
    return read_csv(Path(context_dir) / "residue_context_features.csv")


def load_context_manifest(context_dir: str | Path) -> dict[str, dict[str, str]]:
    return {
        row["context_id"]: row
        for row in read_csv(Path(context_dir) / "candidate_context_manifest.csv")
        if row.get("context_id")
    }


def load_graph(context_dir: str | Path, context_id: str) -> dict[str, np.ndarray]:
    path = Path(context_dir) / "context_graphs" / f"{context_id}.npz"
    with np.load(path, allow_pickle=False) as data:
        return {key: np.asarray(data[key]) for key in data.files}


def group_rows_by_context(rows: list[dict[str, str]]) -> dict[str, list[dict[str, str]]]:
    grouped: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        grouped.setdefault(row["context_id"], []).append(row)
    for context_rows in grouped.values():
        context_rows.sort(key=lambda row: _to_int(row.get("uniprot_position")))
    return grouped


def build_scenarios_from_csv(path: str | Path, rows_by_context: dict[str, list[dict[str, str]]]) -> list[PerturbationScenario]:
    scenarios: list[PerturbationScenario] = []
    for raw in read_csv(path):
        context_id = raw.get("context_id", "")
        position = _to_int(raw.get("uniprot_position"))
        if not context_id or position <= 0 or context_id not in rows_by_context:
            continue
        anchor = next(
            (row for row in rows_by_context[context_id] if _to_int(row.get("uniprot_position")) == position),
            None,
        )
        if anchor is None:
            continue
        element = normalize_element(raw.get("element", "ZN"))
        residue_name = normalize_element(raw.get("residue_name", element))
        scenario_id = raw.get("scenario_id") or scenario_id_for(context_id, position, residue_name)
        scenarios.append(
            PerturbationScenario(
                scenario_id=scenario_id,
                context_id=context_id,
                chunk_id=anchor.get("chunk_id", ""),
                accession=anchor.get("accession", ""),
                gene_name=anchor.get("gene_name", ""),
                source=anchor.get("source", ""),
                structure_id=anchor.get("structure_id", ""),
                uniprot_position=position,
                anchor_aa=anchor.get("aa", ""),
                element=element,
                residue_name=residue_name,
                charge=_to_float(raw.get("charge"), DEFAULT_ELEMENT_CHARGE.get(element, 0.0)),
                placement_distance=_to_float(raw.get("placement_distance"), 2.3),
                offset_x=_to_float(raw.get("offset_x"), 1.0),
                offset_y=_to_float(raw.get("offset_y"), 0.0),
                offset_z=_to_float(raw.get("offset_z"), 0.0),
                note=raw.get("note", ""),
            )
        )
    return scenarios


def build_auto_zinc_scenarios(
    rows: list[dict[str, str]],
    *,
    accessions: set[str] | None = None,
    chunks: set[str] | None = None,
    context_ids: set[str] | None = None,
    source: str | None = None,
    max_scenarios: int = 200,
) -> list[PerturbationScenario]:
    scenarios: list[PerturbationScenario] = []
    seen: set[tuple[str, int]] = set()
    sorted_rows = sorted(
        rows,
        key=lambda row: (
            0 if row.get("source") == "experimental_pdb" else 1,
            -row_float(row.get("protein_packing_density_8A"), 0.0),
            row.get("gene_name", ""),
            row.get("context_id", ""),
            _to_int(row.get("uniprot_position")),
        ),
    )
    for row in sorted_rows:
        if accessions and row.get("accession") not in accessions:
            continue
        if chunks and row.get("chunk_id") not in chunks:
            continue
        if context_ids and row.get("context_id") not in context_ids:
            continue
        if source and row.get("source") != source:
            continue
        if row.get("aa") not in METAL_COORDINATING_AA:
            continue
        if str(row.get("zinc_context_flag", "")).lower() == "true":
            continue
        context_id = row["context_id"]
        position = _to_int(row.get("uniprot_position"))
        key = (context_id, position)
        if key in seen or position <= 0:
            continue
        seen.add(key)
        scenarios.append(
            PerturbationScenario(
                scenario_id=scenario_id_for(context_id, position, "ZN", prefix="auto_zinc"),
                context_id=context_id,
                chunk_id=row.get("chunk_id", ""),
                accession=row.get("accession", ""),
                gene_name=row.get("gene_name", ""),
                source=row.get("source", ""),
                structure_id=row.get("structure_id", ""),
                uniprot_position=position,
                anchor_aa=row.get("aa", ""),
                element="ZN",
                residue_name="ZN",
                charge=2.0,
                placement_distance=2.3,
                offset_x=1.0,
                offset_y=0.0,
                offset_z=0.0,
                note="auto_zinc_scan_on_CHDE_residue",
            )
        )
        if len(scenarios) >= max_scenarios:
            break
    return scenarios


def target_centroids_for_context(
    graph: dict[str, np.ndarray],
    context_rows: list[dict[str, str]],
) -> dict[int, np.ndarray]:
    node_type = graph["node_type"].astype(str)
    target_index = graph["target_residue_index"].astype(int)
    centroid = np.asarray(graph["centroid"], dtype=np.float32)
    start = min(_to_int(row.get("uniprot_position")) for row in context_rows)
    mapping: dict[int, np.ndarray] = {}
    for node_i, node_kind in enumerate(node_type):
        if node_kind != "target_residue":
            continue
        residue_index = int(target_index[node_i])
        if residue_index <= 0:
            continue
        mapping[start + residue_index - 1] = centroid[node_i]
    return mapping


def placement_direction(
    anchor_position: int,
    centroids_by_position: dict[int, np.ndarray],
    raw_offset: np.ndarray,
) -> np.ndarray:
    norm = float(np.linalg.norm(raw_offset))
    if norm > 1e-6:
        return raw_offset / norm
    anchor = centroids_by_position[anchor_position]
    for neighbor_position in (anchor_position + 1, anchor_position - 1):
        if neighbor_position in centroids_by_position:
            vec = centroids_by_position[neighbor_position] - anchor
            vec_norm = float(np.linalg.norm(vec))
            if vec_norm > 1e-6:
                return vec / vec_norm
    return np.asarray([1.0, 0.0, 0.0], dtype=np.float32)


def hypothetical_coord(
    scenario: PerturbationScenario,
    centroids_by_position: dict[int, np.ndarray],
) -> np.ndarray:
    anchor = centroids_by_position[scenario.uniprot_position]
    raw_offset = np.asarray([scenario.offset_x, scenario.offset_y, scenario.offset_z], dtype=np.float32)
    direction = placement_direction(scenario.uniprot_position, centroids_by_position, raw_offset)
    return anchor + direction.astype(np.float32) * np.float32(scenario.placement_distance)


def perturbed_distance_score(distance: float, charge: float) -> float:
    if math.isinf(distance):
        return 0.0
    return charge / max(distance, 1.0)


def perturbation_score(row: dict[str, str], distance: float, scenario: PerturbationScenario) -> float:
    score = 0.0
    if distance <= 6.0 and row_float(row.get("nearby_ion_count_6A"), 0.0) == 0.0:
        score += 1.0
    if scenario.element == "ZN" and distance <= 6.0 and row_float(row.get("nearby_zinc_count_6A"), 0.0) == 0.0:
        score += 1.0
    if distance <= 3.2 and row.get("aa") in METAL_COORDINATING_AA:
        score += 1.5
    if distance <= 4.0:
        score += 1.0
    score += min(abs(perturbed_distance_score(distance, scenario.charge)), 2.0)
    return float(score)


def apply_scenario(
    scenario: PerturbationScenario,
    context_rows: list[dict[str, str]],
    centroids_by_position: dict[int, np.ndarray],
    *,
    radii: tuple[float, ...],
) -> tuple[list[dict[str, object]], dict[str, object], np.ndarray]:
    if scenario.uniprot_position not in centroids_by_position:
        raise ValueError(
            f"Anchor position {scenario.uniprot_position} not found in context {scenario.context_id}"
        )
    ion_coord = hypothetical_coord(scenario, centroids_by_position)
    residue_rows: list[dict[str, object]] = []
    distances: dict[int, float] = {}
    scores: list[float] = []
    coordinating: list[str] = []

    for row in context_rows:
        position = _to_int(row.get("uniprot_position"))
        coord = centroids_by_position.get(position)
        if coord is None:
            continue
        distance = float(np.linalg.norm(coord - ion_coord))
        distances[position] = distance
        score = perturbation_score(row, distance, scenario)
        scores.append(score)
        affected_by_6a = distance <= 6.0
        coordination_candidate = row.get("aa") in METAL_COORDINATING_AA and distance <= 3.2
        if coordination_candidate:
            coordinating.append(f"{row.get('aa')}{position}:{distance:.2f}")

        out: dict[str, object] = {
            "scenario_id": scenario.scenario_id,
            "context_id": scenario.context_id,
            "chunk_id": scenario.chunk_id,
            "accession": scenario.accession,
            "gene_name": scenario.gene_name,
            "source": scenario.source,
            "structure_id": scenario.structure_id,
            "perturbation_element": scenario.element,
            "perturbation_residue_name": scenario.residue_name,
            "perturbation_charge": scenario.charge,
            "anchor_uniprot_position": scenario.uniprot_position,
            "anchor_aa": scenario.anchor_aa,
            "uniprot_position": position,
            "aa": row.get("aa", ""),
            "distance_to_hypothetical_atom": f"{distance:.3f}",
            "affected_by_6A": affected_by_6a,
            "coordination_candidate_3p2A": coordination_candidate,
            "baseline_nearby_ion_count_6A": row_float(row.get("nearby_ion_count_6A"), 0.0),
            "perturbed_nearby_ion_count_6A": row_float(row.get("nearby_ion_count_6A"), 0.0)
            + int(distance <= 6.0),
            "baseline_nearby_zinc_count_6A": row_float(row.get("nearby_zinc_count_6A"), 0.0),
            "perturbed_nearby_zinc_count_6A": row_float(row.get("nearby_zinc_count_6A"), 0.0)
            + int(scenario.element == "ZN" and distance <= 6.0),
            "baseline_min_distance_to_ion": row.get("min_distance_to_ion", ""),
            "perturbed_min_distance_to_ion": f"{min(row_float(row.get('min_distance_to_ion'), math.inf), distance):.3f}",
            "baseline_min_distance_to_zinc": row.get("min_distance_to_zinc", ""),
            "perturbed_min_distance_to_zinc": ""
            if scenario.element != "ZN"
            else f"{min(row_float(row.get('min_distance_to_zinc'), math.inf), distance):.3f}",
            "baseline_metal_context_flag": row.get("metal_context_flag", ""),
            "perturbed_metal_context_flag": str(
                str(row.get("metal_context_flag", "")).lower() == "true" or distance <= 6.0
            ),
            "baseline_zinc_context_flag": row.get("zinc_context_flag", ""),
            "perturbed_zinc_context_flag": str(
                str(row.get("zinc_context_flag", "")).lower() == "true"
                or (scenario.element == "ZN" and distance <= 6.0)
            ),
            "hypothetical_charge_field": f"{perturbed_distance_score(distance, scenario.charge):.6f}",
            "perturbation_context_delta_score": f"{score:.6f}",
        }
        for radius in radii:
            suffix = f"{radius:g}A"
            out[f"hypothetical_atom_within_{suffix}"] = distance <= radius
        residue_rows.append(out)

    score_array = np.asarray(scores, dtype=np.float32)
    affected_by_radius = {
        f"affected_residue_count_{radius:g}A": sum(dist <= radius for dist in distances.values())
        for radius in radii
    }
    nearest = sorted(distances.items(), key=lambda item: item[1])[:12]
    summary = {
        "scenario_id": scenario.scenario_id,
        "context_id": scenario.context_id,
        "chunk_id": scenario.chunk_id,
        "accession": scenario.accession,
        "gene_name": scenario.gene_name,
        "source": scenario.source,
        "structure_id": scenario.structure_id,
        "perturbation_element": scenario.element,
        "perturbation_residue_name": scenario.residue_name,
        "perturbation_charge": scenario.charge,
        "anchor_uniprot_position": scenario.uniprot_position,
        "anchor_aa": scenario.anchor_aa,
        "anchor_is_metal_coordination_residue": scenario.anchor_aa in METAL_COORDINATING_AA,
        "placement_distance": scenario.placement_distance,
        "hypothetical_x": float(ion_coord[0]),
        "hypothetical_y": float(ion_coord[1]),
        "hypothetical_z": float(ion_coord[2]),
        "mean_perturbation_delta_score": float(np.mean(score_array)) if len(score_array) else 0.0,
        "max_perturbation_delta_score": float(np.max(score_array)) if len(score_array) else 0.0,
        "coordination_candidate_count_3p2A": len(coordinating),
        "coordination_candidates_3p2A": ";".join(coordinating[:20]),
        "nearest_residues": ";".join(f"{position}:{distance:.2f}" for position, distance in nearest),
        "note": scenario.note,
        **affected_by_radius,
    }
    return residue_rows, summary, ion_coord


def write_perturbed_graph(
    context_dir: str | Path,
    out_dir: str | Path,
    scenario: PerturbationScenario,
    ion_coord: np.ndarray,
    *,
    graph_radius: float,
) -> None:
    graph = load_graph(context_dir, scenario.context_id)
    node_id = graph["node_id"].astype(str).tolist()
    node_type = graph["node_type"].astype(str).tolist()
    chain_id = graph["chain_id"].astype(str).tolist()
    residue_name = graph["residue_name"].astype(str).tolist()
    residue_number = graph["residue_number"].astype(np.int32).tolist()
    aa = graph["aa"].astype(str).tolist()
    centroid = np.asarray(graph["centroid"], dtype=np.float32)
    target_residue_index = graph["target_residue_index"].astype(np.int32).tolist()
    context_min_distance = graph["context_min_distance"].astype(np.float32).tolist()

    new_index = len(node_id)
    node_id.append(f"{scenario.scenario_id}:{scenario.residue_name}")
    node_type.append("hypothetical_ion" if scenario.element in DEFAULT_ELEMENT_CHARGE else "hypothetical_context")
    chain_id.append("WHATIF")
    residue_name.append(scenario.residue_name)
    residue_number.append(scenario.uniprot_position)
    aa.append("")
    target_residue_index.append(-1)
    context_min_distance.append(0.0)
    centroid = np.vstack([centroid, ion_coord.reshape(1, 3).astype(np.float32)])

    edge_index = np.asarray(graph["edge_index"], dtype=np.int64)
    edge_distance = np.asarray(graph["edge_distance"], dtype=np.float32)
    edge_kind = np.asarray(graph["edge_kind"], dtype=np.uint8)
    target_mask = graph["node_type"].astype(str) == "target_residue"
    target_centroids = np.asarray(graph["centroid"], dtype=np.float32)
    new_edges_src: list[int] = []
    new_edges_dst: list[int] = []
    new_edge_distance: list[float] = []
    new_edge_kind: list[int] = []
    for node_i, is_target in enumerate(target_mask):
        if not is_target:
            continue
        distance = float(np.linalg.norm(target_centroids[node_i] - ion_coord))
        if distance <= graph_radius:
            new_edges_src.extend([node_i, new_index])
            new_edges_dst.extend([new_index, node_i])
            new_edge_distance.extend([distance, distance])
            new_edge_kind.extend([9, 9])

    if new_edges_src:
        edge_index = np.hstack([edge_index, np.asarray([new_edges_src, new_edges_dst], dtype=np.int64)])
        edge_distance = np.concatenate([edge_distance, np.asarray(new_edge_distance, dtype=np.float32)])
        edge_kind = np.concatenate([edge_kind, np.asarray(new_edge_kind, dtype=np.uint8)])

    out_path = Path(out_dir) / "perturbed_graphs" / f"{scenario.scenario_id}.npz"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        context_id=np.asarray(scenario.context_id),
        scenario_id=np.asarray(scenario.scenario_id),
        chunk_id=np.asarray(scenario.chunk_id),
        accession=np.asarray(scenario.accession),
        node_id=np.asarray(node_id),
        node_type=np.asarray(node_type),
        chain_id=np.asarray(chain_id),
        residue_name=np.asarray(residue_name),
        residue_number=np.asarray(residue_number, dtype=np.int32),
        aa=np.asarray(aa),
        centroid=centroid,
        target_residue_index=np.asarray(target_residue_index, dtype=np.int32),
        context_min_distance=np.asarray(context_min_distance, dtype=np.float32),
        edge_index=edge_index,
        edge_distance=edge_distance,
        edge_kind=edge_kind,
        graph_radius=np.asarray(graph_radius, dtype=np.float32),
        perturbation_metadata_json=np.asarray(json.dumps(scenario.__dict__, sort_keys=True)),
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Apply hypothetical context perturbations, such as adding zinc, to candidate context graphs."
    )
    parser.add_argument("--context-dir", type=Path, default=Path("data/human_candidate_context"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/human_candidate_context_perturbations"))
    parser.add_argument("--scenario-csv", type=Path, default=None)
    parser.add_argument("--accession", action="append", default=[])
    parser.add_argument("--chunk-id", action="append", default=[])
    parser.add_argument("--context-id", action="append", default=[])
    parser.add_argument("--source", choices=["alphafold", "experimental_pdb"], default=None)
    parser.add_argument("--element", default="ZN")
    parser.add_argument("--residue-name", default=None)
    parser.add_argument("--position", type=int, action="append", default=[])
    parser.add_argument("--max-scenarios", type=int, default=200)
    parser.add_argument("--placement-distance", type=float, default=2.3)
    parser.add_argument("--graph-radius", type=float, default=8.0)
    parser.add_argument("--radii", nargs="+", type=float, default=list(DEFAULT_RADII))
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows = load_residue_rows(args.context_dir)
    rows_by_context = group_rows_by_context(rows)
    context_manifest = load_context_manifest(args.context_dir)

    if args.scenario_csv:
        scenarios = build_scenarios_from_csv(args.scenario_csv, rows_by_context)
    elif args.position:
        element = normalize_element(args.element)
        residue_name = normalize_element(args.residue_name or element)
        scenarios = []
        for row in rows:
            if args.accession and row.get("accession") not in set(args.accession):
                continue
            if args.chunk_id and row.get("chunk_id") not in set(args.chunk_id):
                continue
            if args.context_id and row.get("context_id") not in set(args.context_id):
                continue
            if args.source and row.get("source") != args.source:
                continue
            position = _to_int(row.get("uniprot_position"))
            if position not in set(args.position):
                continue
            scenarios.append(
                PerturbationScenario(
                    scenario_id=scenario_id_for(row["context_id"], position, residue_name),
                    context_id=row["context_id"],
                    chunk_id=row.get("chunk_id", ""),
                    accession=row.get("accession", ""),
                    gene_name=row.get("gene_name", ""),
                    source=row.get("source", ""),
                    structure_id=row.get("structure_id", ""),
                    uniprot_position=position,
                    anchor_aa=row.get("aa", ""),
                    element=element,
                    residue_name=residue_name,
                    charge=DEFAULT_ELEMENT_CHARGE.get(element, 0.0),
                    placement_distance=args.placement_distance,
                    offset_x=1.0,
                    offset_y=0.0,
                    offset_z=0.0,
                    note="explicit_position",
                )
            )
    else:
        scenarios = build_auto_zinc_scenarios(
            rows,
            accessions=set(args.accession) if args.accession else None,
            chunks=set(args.chunk_id) if args.chunk_id else None,
            context_ids=set(args.context_id) if args.context_id else None,
            source=args.source,
            max_scenarios=args.max_scenarios,
        )

    scenarios = scenarios[: args.max_scenarios]
    residue_output: list[dict[str, object]] = []
    summary_output: list[dict[str, object]] = []
    run_rows: list[dict[str, object]] = []

    for index, scenario in enumerate(scenarios, start=1):
        try:
            context_rows = rows_by_context[scenario.context_id]
            graph = load_graph(args.context_dir, scenario.context_id)
            centroids_by_position = target_centroids_for_context(graph, context_rows)
            residue_rows, summary, ion_coord = apply_scenario(
                scenario,
                context_rows,
                centroids_by_position,
                radii=tuple(float(radius) for radius in args.radii),
            )
            context_meta = context_manifest.get(scenario.context_id, {})
            summary["baseline_context_scope"] = context_meta.get("context_scope", "")
            summary["baseline_nearby_ions_6A"] = context_meta.get("nearby_ions_6A", "")
            summary["baseline_nearby_ligands_6A"] = context_meta.get("nearby_ligands_6A", "")
            summary["baseline_source_ion_types"] = context_meta.get("source_ion_types", "")
            write_perturbed_graph(
                args.context_dir,
                args.out_dir,
                scenario,
                ion_coord,
                graph_radius=args.graph_radius,
            )
            residue_output.extend(residue_rows)
            summary_output.append(summary)
            run_rows.append(
                {
                    "scenario_id": scenario.scenario_id,
                    "context_id": scenario.context_id,
                    "status": "success",
                    "residue_count": len(residue_rows),
                }
            )
            print(f"[{index}/{len(scenarios)}] {scenario.scenario_id} success")
        except Exception as exc:  # noqa: BLE001 - keep scenario batches moving.
            run_rows.append(
                {
                    "scenario_id": scenario.scenario_id,
                    "context_id": scenario.context_id,
                    "status": "failed",
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }
            )
            print(f"[{index}/{len(scenarios)}] {scenario.scenario_id} failed: {exc}")

    write_csv(args.out_dir / "perturbation_scenarios.csv", [scenario.__dict__ for scenario in scenarios])
    write_csv(args.out_dir / "perturbation_summary.csv", summary_output)
    write_csv(args.out_dir / "perturbation_residue_features.csv", residue_output)
    write_csv(args.out_dir / "run_manifest.csv", run_rows)
    (args.out_dir / "run_metadata.json").write_text(
        json.dumps(
            {
                "context_dir": str(args.context_dir),
                "scenario_count": len(scenarios),
                "success_count": sum(row["status"] == "success" for row in run_rows),
                "failed_count": sum(row["status"] == "failed" for row in run_rows),
                "residue_feature_count": len(residue_output),
                "graph_radius": args.graph_radius,
                "radii": list(args.radii),
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    failed = sum(row["status"] == "failed" for row in run_rows)
    print(
        "Done: "
        f"{len(scenarios) - failed} success, {failed} failed, "
        f"{len(residue_output)} residue perturbation rows. Output: {args.out_dir}"
    )
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
