from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np


N_IDX, CA_IDX, C_IDX, O_IDX = range(4)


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


def read_jsonl(path: str | Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    path = Path(path)
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def row_int(value: object, default: int = 0) -> int:
    try:
        return int(float(str(value)))
    except (TypeError, ValueError):
        return default


def row_float(value: object, default: float = 0.0) -> float:
    if value is None or value == "":
        return default
    try:
        value = float(str(value))
    except (TypeError, ValueError):
        return default
    if math.isnan(value):
        return default
    return value


def row_bool(value: object) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def split_semicolon(value: object) -> list[str]:
    return [item.strip() for item in str(value or "").split(";") if item.strip()]


def range_chunks(mask: np.ndarray, *, min_len: int = 1) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    start: int | None = None
    for index, value in enumerate(mask.tolist()):
        if value and start is None:
            start = index
        elif not value and start is not None:
            if index - start >= min_len:
                spans.append((start, index))
            start = None
    if start is not None and len(mask) - start >= min_len:
        spans.append((start, len(mask)))
    return spans


def compact_offsets(offsets: list[int]) -> str:
    if not offsets:
        return ""
    offsets = sorted(set(offsets))
    spans: list[str] = []
    start = prev = offsets[0]
    for value in offsets[1:]:
        if value == prev + 1:
            prev = value
            continue
        spans.append(str(start) if start == prev else f"{start}-{prev}")
        start = prev = value
    spans.append(str(start) if start == prev else f"{start}-{prev}")
    return ";".join(spans)


@dataclass(frozen=True)
class GeometryRecord:
    source_dataset: str
    record_id: str
    geometry_path: Path
    sequence: str
    coords: np.ndarray
    torsion_angles: np.ndarray
    torsion_mask: np.ndarray
    metadata: dict[str, object]
    context_manifest: dict[str, str] | None = None
    context_features: tuple[dict[str, str], ...] = ()

    @property
    def length(self) -> int:
        return len(self.sequence)


@dataclass(frozen=True)
class BackboneHBond:
    acceptor_offset: int
    donor_offset: int
    distance: float


@dataclass(frozen=True)
class ChunkSpec:
    chunk_type: str
    selection_rule: str
    offsets: tuple[int, ...]
    ramapath_modes: str
    roles: dict[int, str]
    edges: tuple[dict[str, object], ...] = ()
    notes: str = ""


def load_geometry_record(
    geometry_path: str | Path,
    *,
    source_dataset: str,
    record_id: str,
    context_manifest: dict[str, str] | None = None,
    context_features: tuple[dict[str, str], ...] = (),
) -> GeometryRecord | None:
    geometry_path = Path(geometry_path)
    if not geometry_path.exists():
        return None
    data = np.load(geometry_path, allow_pickle=True)
    sequence = str(np.asarray(data["sequence"]).item())
    metadata: dict[str, object] = {}
    if "metadata_json" in data.files:
        metadata = json.loads(str(np.asarray(data["metadata_json"]).item()))
    return GeometryRecord(
        source_dataset=source_dataset,
        record_id=record_id,
        geometry_path=geometry_path,
        sequence=sequence,
        coords=np.asarray(data["coords"], dtype=np.float32),
        torsion_angles=np.asarray(data["torsion_angles"], dtype=np.float32),
        torsion_mask=np.asarray(data["torsion_mask"], dtype=bool),
        metadata=metadata,
        context_manifest=context_manifest,
        context_features=context_features,
    )


def ramachandran_basin(phi_rad: float, psi_rad: float, aa: str = "") -> str:
    """Coarse empirical basin labels for chunking, not final validation."""

    if np.isnan(phi_rad) or np.isnan(psi_rad):
        return "unknown"
    phi = math.degrees(float(phi_rad))
    psi = math.degrees(float(psi_rad))
    aa = aa.upper()

    if -95.0 <= phi <= -35.0 and -80.0 <= psi <= -5.0:
        return "alpha_right"
    if -180.0 <= phi <= -40.0 and (45.0 <= psi <= 180.0 or -180.0 <= psi <= -130.0):
        return "beta_extended"
    if 20.0 <= phi <= 100.0 and -20.0 <= psi <= 120.0:
        return "alpha_left"
    if -110.0 <= phi <= -35.0 and -5.0 < psi < 45.0:
        return "turn_bridge"
    if aa == "G" and -180.0 <= phi <= 180.0 and -180.0 <= psi <= 180.0:
        return "gly_flexible"
    return "loop_or_boundary"


def basin_labels(record: GeometryRecord) -> list[str]:
    labels: list[str] = []
    for index, aa in enumerate(record.sequence):
        if index >= record.torsion_angles.shape[0] or not (record.torsion_mask[index, 0] and record.torsion_mask[index, 1]):
            labels.append("unknown")
            continue
        labels.append(ramachandran_basin(record.torsion_angles[index, 0], record.torsion_angles[index, 1], aa))
    return labels


def detect_backbone_hbonds(record: GeometryRecord, *, max_distance: float = 3.5, min_sequence_sep: int = 3) -> list[BackboneHBond]:
    coords = record.coords
    if coords.ndim != 3 or coords.shape[1] < 4:
        return []
    length = coords.shape[0]
    if length < min_sequence_sep + 1:
        return []

    oxygens = coords[:, O_IDX]
    nitrogens = coords[:, N_IDX]
    deltas = oxygens[:, None, :] - nitrogens[None, :, :]
    distances = np.linalg.norm(deltas, axis=-1)
    sequence_seps = np.abs(np.arange(length)[:, None] - np.arange(length)[None, :])
    mask = (distances <= max_distance) & (sequence_seps >= min_sequence_sep)
    acceptors, donors = np.where(mask)
    hbonds = [
        BackboneHBond(int(acceptor), int(donor), float(distances[acceptor, donor]))
        for acceptor, donor in zip(acceptors.tolist(), donors.tolist())
    ]
    hbonds.sort(key=lambda item: (item.acceptor_offset, item.donor_offset, item.distance))
    return hbonds


def sequence_window_chunks(record: GeometryRecord, *, window: int = 24, stride: int = 12) -> list[ChunkSpec]:
    chunks: list[ChunkSpec] = []
    length = record.length
    if length == 0:
        return chunks
    if length <= window:
        offsets = tuple(range(length))
        return [
            ChunkSpec(
                chunk_type="sequence_window",
                selection_rule=f"full_record_length_le_{window}",
                offsets=offsets,
                ramapath_modes="ganesha",
                roles={offset: "window" for offset in offsets},
            )
        ]
    starts = list(range(0, max(length - window + 1, 1), stride))
    final_start = max(0, length - window)
    if starts[-1] != final_start:
        starts.append(final_start)
    for start in starts:
        offsets = tuple(range(start, min(start + window, length)))
        chunks.append(
            ChunkSpec(
                chunk_type="sequence_window",
                selection_rule=f"sliding_window_{window}_stride_{stride}",
                offsets=offsets,
                ramapath_modes="ganesha",
                roles={offset: "window" for offset in offsets},
            )
        )
    return chunks


def secondary_basin_chunks(record: GeometryRecord, labels: list[str]) -> list[ChunkSpec]:
    chunks: list[ChunkSpec] = []
    alpha_mask = np.asarray([label == "alpha_right" for label in labels], dtype=bool)
    beta_mask = np.asarray([label == "beta_extended" for label in labels], dtype=bool)
    boundary_mask = np.asarray([label in {"turn_bridge", "loop_or_boundary", "gly_flexible"} for label in labels], dtype=bool)

    for start, end in range_chunks(alpha_mask, min_len=4):
        offsets = tuple(range(start, end))
        chunks.append(
            ChunkSpec(
                chunk_type="alpha_helix_torsion_run",
                selection_rule="contiguous_alpha_right_phi_psi_min4",
                offsets=offsets,
                ramapath_modes="ganesha",
                roles={offset: "alpha_torsion" for offset in offsets},
            )
        )
    for start, end in range_chunks(beta_mask, min_len=3):
        offsets = tuple(range(start, end))
        chunks.append(
            ChunkSpec(
                chunk_type="beta_strand_torsion_run",
                selection_rule="contiguous_beta_extended_phi_psi_min3",
                offsets=offsets,
                ramapath_modes="ganesha",
                roles={offset: "beta_torsion" for offset in offsets},
            )
        )
    for start, end in range_chunks(boundary_mask, min_len=4):
        if end - start > 12:
            continue
        offsets = tuple(range(start, end))
        chunks.append(
            ChunkSpec(
                chunk_type="loop_boundary_torsion_run",
                selection_rule="short_contiguous_loop_or_turn_or_gly_run",
                offsets=offsets,
                ramapath_modes="ganesha",
                roles={offset: "loop_boundary" for offset in offsets},
            )
        )
    return chunks


def beta_turn_chunks(record: GeometryRecord) -> list[ChunkSpec]:
    chunks: list[ChunkSpec] = []
    ca = record.coords[:, CA_IDX]
    for start in range(max(0, record.length - 3)):
        end = start + 4
        distance = float(np.linalg.norm(ca[start] - ca[start + 3]))
        if distance > 7.0:
            continue
        offsets = tuple(range(start, end))
        chunks.append(
            ChunkSpec(
                chunk_type="beta_turn_geometry",
                selection_rule="four_residue_ca_i_i3_distance_le_7A",
                offsets=offsets,
                ramapath_modes="ganesha",
                roles={offset: "turn_residue" for offset in offsets},
                edges=(
                    {
                        "edge_type": "turn_i_i3_ca_proxy",
                        "residue_offset_i": start,
                        "residue_offset_j": start + 3,
                        "distance": distance,
                    },
                ),
            )
        )
    return chunks


def hbond_chunks(record: GeometryRecord, hbonds: list[BackboneHBond]) -> list[ChunkSpec]:
    chunks: list[ChunkSpec] = []
    for hbond in hbonds:
        offsets = sorted(
            {
                offset
                for center in (hbond.acceptor_offset, hbond.donor_offset)
                for offset in range(max(0, center - 1), min(record.length, center + 2))
            }
        )
        roles = {offset: "hbond_flank" for offset in offsets}
        roles[hbond.acceptor_offset] = "backbone_acceptor_O"
        roles[hbond.donor_offset] = "backbone_donor_N"
        chunks.append(
            ChunkSpec(
                chunk_type="backbone_hbond_motif",
                selection_rule="backbone_O_to_N_distance_le_3p5A_with_flanks",
                offsets=tuple(offsets),
                ramapath_modes="ganesha;murugan_candidate",
                roles=roles,
                edges=(
                    {
                        "edge_type": "backbone_hbond_proxy",
                        "residue_offset_i": hbond.acceptor_offset,
                        "residue_offset_j": hbond.donor_offset,
                        "distance": hbond.distance,
                    },
                ),
            )
        )
    return chunks


def beta_sheet_pair_chunks(record: GeometryRecord, labels: list[str], hbonds: list[BackboneHBond]) -> list[ChunkSpec]:
    chunks: list[ChunkSpec] = []
    beta_offsets = {index for index, label in enumerate(labels) if label == "beta_extended"}
    used_pairs: set[tuple[int, int]] = set()
    for hbond in hbonds:
        if hbond.acceptor_offset not in beta_offsets or hbond.donor_offset not in beta_offsets:
            continue
        left = min(hbond.acceptor_offset, hbond.donor_offset)
        right = max(hbond.acceptor_offset, hbond.donor_offset)
        pair_key = (left, right)
        if pair_key in used_pairs:
            continue
        used_pairs.add(pair_key)
        offsets = sorted(
            {
                offset
                for center in (left, right)
                for offset in range(max(0, center - 2), min(record.length, center + 3))
            }
        )
        roles = {offset: "sheet_context" for offset in offsets}
        roles[left] = "beta_hbond_partner"
        roles[right] = "beta_hbond_partner"
        chunks.append(
            ChunkSpec(
                chunk_type="beta_sheet_hbond_pair",
                selection_rule="beta_extended_residues_connected_by_backbone_hbond_proxy",
                offsets=tuple(offsets),
                ramapath_modes="ganesha;murugan_candidate",
                roles=roles,
                edges=(
                    {
                        "edge_type": "beta_sheet_hbond_proxy",
                        "residue_offset_i": hbond.acceptor_offset,
                        "residue_offset_j": hbond.donor_offset,
                        "distance": hbond.distance,
                    },
                ),
            )
        )
    return chunks


def cysteine_pair_chunks(record: GeometryRecord, *, ca_distance: float = 7.5) -> list[ChunkSpec]:
    cys_offsets = [index for index, aa in enumerate(record.sequence) if aa == "C"]
    chunks: list[ChunkSpec] = []
    ca = record.coords[:, CA_IDX]
    for i, left in enumerate(cys_offsets):
        for right in cys_offsets[i + 1 :]:
            if abs(left - right) <= 2:
                continue
            distance = float(np.linalg.norm(ca[left] - ca[right]))
            if distance > ca_distance:
                continue
            offsets = sorted(
                {
                    offset
                    for center in (left, right)
                    for offset in range(max(0, center - 1), min(record.length, center + 2))
                }
            )
            roles = {offset: "cysteine_pair_context" for offset in offsets}
            roles[left] = "cysteine_candidate"
            roles[right] = "cysteine_candidate"
            chunks.append(
                ChunkSpec(
                    chunk_type="cysteine_pair_backbone_candidate",
                    selection_rule=f"two_cys_ca_distance_le_{str(ca_distance).replace('.', 'p')}A",
                    offsets=tuple(offsets),
                    ramapath_modes="ganesha;murugan_candidate",
                    roles=roles,
                    edges=(
                        {
                            "edge_type": "cysteine_pair_ca_proxy",
                            "residue_offset_i": left,
                            "residue_offset_j": right,
                            "distance": distance,
                        },
                    ),
                    notes="Backbone-only candidate; confirm disulfide with sulfur atoms in mmCIF before simulation.",
                )
            )
    return chunks


def _context_flag_mask(rows: tuple[dict[str, str], ...], field: str) -> np.ndarray:
    if not rows:
        return np.zeros((0,), dtype=bool)
    return np.asarray([row_bool(row.get(field, "")) for row in rows], dtype=bool)


def context_chunks(record: GeometryRecord) -> list[ChunkSpec]:
    rows = sorted(record.context_features, key=lambda row: row_int(row.get("residue_offset")))
    if not rows:
        return []

    chunks: list[ChunkSpec] = []
    flag_specs = [
        ("interface_context_segment", "external_interface_flag", "contiguous_external_interface_residues", "interface_residue"),
        ("hetero_context_segment", "hetero_context_flag", "contiguous_near_hetero_residues", "hetero_nearby_residue"),
        ("metal_context_segment", "metal_context_flag", "contiguous_near_metal_or_ion_residues", "metal_nearby_residue"),
        ("zinc_context_segment", "zinc_context_flag", "contiguous_near_zinc_residues", "zinc_nearby_residue"),
    ]
    for chunk_type, field, rule, role in flag_specs:
        mask = _context_flag_mask(tuple(rows), field)
        for start, end in range_chunks(mask, min_len=1):
            offsets = tuple(row_int(row.get("residue_offset")) for row in rows[start:end])
            chunks.append(
                ChunkSpec(
                    chunk_type=chunk_type,
                    selection_rule=rule,
                    offsets=offsets,
                    ramapath_modes="ganesha;murugan_candidate",
                    roles={offset: role for offset in offsets},
                )
            )

    dense_mask = np.asarray(
        [row_float(row.get("protein_packing_density_8A")) >= 24.0 for row in rows],
        dtype=bool,
    )
    for start, end in range_chunks(dense_mask, min_len=3):
        offsets = tuple(row_int(row.get("residue_offset")) for row in rows[start:end])
        chunks.append(
            ChunkSpec(
                chunk_type="dense_packing_context_segment",
                selection_rule="contiguous_protein_packing_density_8A_ge_24_min3",
                offsets=offsets,
                ramapath_modes="ganesha;murugan_candidate",
                roles={offset: "dense_packing_residue" for offset in offsets},
            )
        )
    return chunks


def chunk_specs_for_record(
    record: GeometryRecord,
    *,
    sequence_window: int,
    sequence_stride: int,
    include_hbond_motifs: bool,
) -> list[ChunkSpec]:
    labels = basin_labels(record)
    hbonds = detect_backbone_hbonds(record)
    chunks: list[ChunkSpec] = []
    chunks.extend(sequence_window_chunks(record, window=sequence_window, stride=sequence_stride))
    chunks.extend(secondary_basin_chunks(record, labels))
    chunks.extend(beta_turn_chunks(record))
    if include_hbond_motifs:
        chunks.extend(hbond_chunks(record, hbonds))
    chunks.extend(beta_sheet_pair_chunks(record, labels, hbonds))
    chunks.extend(cysteine_pair_chunks(record))
    chunks.extend(context_chunks(record))
    return chunks


def record_base_fields(record: GeometryRecord) -> dict[str, object]:
    metadata = record.metadata
    context = record.context_manifest or {}
    return {
        "source_dataset": record.source_dataset,
        "source_record_id": record.record_id,
        "geometry_npz": str(record.geometry_path),
        "pdb_id": context.get("structure_id") or metadata.get("pdb_id") or metadata.get("structure_id") or "",
        "chain_id": context.get("chain_id") or metadata.get("chain_id") or "",
        "chunk_id": context.get("chunk_id") or metadata.get("chunk_id") or "",
        "accession": context.get("accession") or metadata.get("accession") or "",
        "gene_name": context.get("gene_name") or metadata.get("gene_name") or "",
        "protein_name": context.get("protein_name") or metadata.get("protein_name") or "",
        "context_scope": context.get("context_scope", ""),
        "source": context.get("source") or metadata.get("source") or record.source_dataset,
        "resolved_start_1based": context.get("resolved_uniprot_start") or metadata.get("resolved_uniprot_start") or "",
        "resolved_end_1based": context.get("resolved_uniprot_end") or metadata.get("resolved_uniprot_end") or "",
    }


def chunk_to_rows(
    record: GeometryRecord,
    spec: ChunkSpec,
    *,
    chunk_index: int,
    labels: list[str],
) -> tuple[dict[str, object], list[dict[str, object]], list[dict[str, object]]]:
    offsets = sorted(set(spec.offsets))
    sequence = "".join(record.sequence[offset] for offset in offsets if 0 <= offset < record.length)
    basin_counts = Counter(labels[offset] for offset in offsets if offset < len(labels))
    context = record.context_manifest or {}
    resolved_start = row_int(context.get("resolved_uniprot_start") or record.metadata.get("resolved_uniprot_start"), default=0)
    uniprot_offsets = [resolved_start + offset for offset in offsets] if resolved_start else []
    base = record_base_fields(record)
    chunk_uid = f"{record.source_dataset}:{record.record_id}:{spec.chunk_type}:{chunk_index:05d}"
    chunk_row: dict[str, object] = {
        **base,
        "chunk_uid": chunk_uid,
        "chunk_type": spec.chunk_type,
        "selection_rule": spec.selection_rule,
        "ramapath_modes": spec.ramapath_modes,
        "residue_count": len(offsets),
        "start_offset": offsets[0] if offsets else "",
        "end_offset": offsets[-1] if offsets else "",
        "residue_offsets": compact_offsets(offsets),
        "uniprot_positions": compact_offsets(uniprot_offsets),
        "sequence": sequence,
        "basin_summary": ";".join(f"{key}:{value}" for key, value in sorted(basin_counts.items())),
        "edge_count": len(spec.edges),
        "notes": spec.notes,
    }

    residue_rows: list[dict[str, object]] = []
    context_by_offset = {
        row_int(row.get("residue_offset")): row for row in record.context_features
    }
    for offset in offsets:
        context_row = context_by_offset.get(offset, {})
        phi = record.torsion_angles[offset, 0] if offset < record.torsion_angles.shape[0] else np.nan
        psi = record.torsion_angles[offset, 1] if offset < record.torsion_angles.shape[0] else np.nan
        residue_rows.append(
            {
                "chunk_uid": chunk_uid,
                "source_dataset": record.source_dataset,
                "source_record_id": record.record_id,
                "chunk_type": spec.chunk_type,
                "residue_offset": offset,
                "uniprot_position": row_int(context_row.get("uniprot_position"), default=(resolved_start + offset if resolved_start else 0)) or "",
                "aa": record.sequence[offset] if offset < record.length else "",
                "role": spec.roles.get(offset, "member"),
                "ramachandran_basin": labels[offset] if offset < len(labels) else "unknown",
                "phi_deg": math.degrees(float(phi)) if not np.isnan(phi) else "",
                "psi_deg": math.degrees(float(psi)) if not np.isnan(psi) else "",
                "external_interface_flag": context_row.get("external_interface_flag", ""),
                "hetero_context_flag": context_row.get("hetero_context_flag", ""),
                "metal_context_flag": context_row.get("metal_context_flag", ""),
                "zinc_context_flag": context_row.get("zinc_context_flag", ""),
            }
        )

    edge_rows = [
        {
            "chunk_uid": chunk_uid,
            "source_dataset": record.source_dataset,
            "source_record_id": record.record_id,
            **edge,
        }
        for edge in spec.edges
    ]
    return chunk_row, residue_rows, edge_rows


def build_registry(
    records: list[GeometryRecord],
    *,
    sequence_window: int = 24,
    sequence_stride: int = 12,
    include_hbond_motifs: bool = True,
) -> tuple[list[dict[str, object]], list[dict[str, object]], list[dict[str, object]]]:
    chunk_rows: list[dict[str, object]] = []
    residue_rows: list[dict[str, object]] = []
    edge_rows: list[dict[str, object]] = []

    for record in records:
        labels = basin_labels(record)
        specs = chunk_specs_for_record(
            record,
            sequence_window=sequence_window,
            sequence_stride=sequence_stride,
            include_hbond_motifs=include_hbond_motifs,
        )
        for index, spec in enumerate(specs):
            chunk_row, chunk_residues, chunk_edges = chunk_to_rows(record, spec, chunk_index=index, labels=labels)
            chunk_rows.append(chunk_row)
            residue_rows.extend(chunk_residues)
            edge_rows.extend(chunk_edges)

    return chunk_rows, residue_rows, edge_rows


def load_pisces_records(manifest_path: str | Path, *, limit: int | None = None) -> list[GeometryRecord]:
    records: list[GeometryRecord] = []
    seen: set[Path] = set()
    for row in read_jsonl(manifest_path):
        out_path = row.get("out_path")
        if not out_path:
            continue
        path = Path(str(out_path))
        if not path.exists() or path in seen:
            continue
        seen.add(path)
        record_id = str(row.get("pdb_chain") or path.stem)
        record = load_geometry_record(path, source_dataset="pisces_geometry", record_id=record_id)
        if record is not None:
            records.append(record)
        if limit is not None and len(records) >= limit:
            break
    return records


def load_context_records(
    context_manifest_path: str | Path,
    *,
    residue_features_path: str | Path | None = None,
    limit: int | None = None,
    experimental_only: bool = True,
) -> list[GeometryRecord]:
    context_rows = read_csv(context_manifest_path)
    features_by_context: dict[str, list[dict[str, str]]] = defaultdict(list)
    if residue_features_path is not None:
        for row in read_csv(residue_features_path):
            context_id = row.get("context_id", "")
            if context_id:
                features_by_context[context_id].append(row)

    records: list[GeometryRecord] = []
    seen: set[str] = set()
    for row in context_rows:
        if experimental_only and row.get("source") != "experimental_pdb":
            continue
        context_id = row.get("context_id", "")
        geometry_npz = row.get("geometry_npz", "")
        if not context_id or not geometry_npz or context_id in seen:
            continue
        seen.add(context_id)
        feature_rows = tuple(sorted(features_by_context.get(context_id, []), key=lambda item: row_int(item.get("residue_offset"))))
        record = load_geometry_record(
            geometry_npz,
            source_dataset="human_experimental_context" if row.get("source") == "experimental_pdb" else "human_context",
            record_id=context_id,
            context_manifest=row,
            context_features=feature_rows,
        )
        if record is not None:
            records.append(record)
        if limit is not None and len(records) >= limit:
            break
    return records


def summarize_chunks(chunk_rows: list[dict[str, object]]) -> list[dict[str, object]]:
    counts: Counter[tuple[str, str]] = Counter()
    for row in chunk_rows:
        counts[(str(row.get("source_dataset", "")), str(row.get("chunk_type", "")))] += 1
    return [
        {"source_dataset": source_dataset, "chunk_type": chunk_type, "chunk_count": count}
        for (source_dataset, chunk_type), count in sorted(counts.items())
    ]


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build overlapping Psibelius chunk registries from geometry/context records.")
    parser.add_argument("--pisces-manifest", type=Path, default=None)
    parser.add_argument("--context-manifest", action="append", type=Path, default=None)
    parser.add_argument("--context-features", action="append", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("data/psibelius_chunks"))
    parser.add_argument("--limit-pisces", type=int, default=None)
    parser.add_argument("--limit-context", type=int, default=None)
    parser.add_argument("--include-alphafold-context", action="store_true")
    parser.add_argument("--sequence-window", type=int, default=24)
    parser.add_argument("--sequence-stride", type=int, default=12)
    parser.add_argument("--skip-hbond-motifs", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    records: list[GeometryRecord] = []
    input_notes: list[str] = []

    if args.pisces_manifest is not None:
        pisces_records = load_pisces_records(args.pisces_manifest, limit=args.limit_pisces)
        records.extend(pisces_records)
        input_notes.append(f"pisces={len(pisces_records)}")

    context_manifests = args.context_manifest or []
    context_features = args.context_features or []
    for index, manifest in enumerate(context_manifests):
        features = context_features[index] if index < len(context_features) else None
        context_records = load_context_records(
            manifest,
            residue_features_path=features,
            limit=args.limit_context,
            experimental_only=not args.include_alphafold_context,
        )
        records.extend(context_records)
        input_notes.append(f"{manifest}={len(context_records)}")

    chunk_rows, residue_rows, edge_rows = build_registry(
        records,
        sequence_window=args.sequence_window,
        sequence_stride=args.sequence_stride,
        include_hbond_motifs=not args.skip_hbond_motifs,
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.out_dir / "chunk_registry.csv", chunk_rows)
    write_csv(args.out_dir / "chunk_residues.csv", residue_rows)
    write_csv(args.out_dir / "chunk_edges.csv", edge_rows)
    write_csv(args.out_dir / "chunk_summary.csv", summarize_chunks(chunk_rows))
    metadata = {
        "record_count": len(records),
        "chunk_count": len(chunk_rows),
        "chunk_residue_membership_count": len(residue_rows),
        "chunk_edge_count": len(edge_rows),
        "inputs": input_notes,
        "sequence_window": args.sequence_window,
        "sequence_stride": args.sequence_stride,
        "include_hbond_motifs": not args.skip_hbond_motifs,
    }
    (args.out_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")
    print(f"Done: {len(records)} records, {len(chunk_rows)} chunks. Output: {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
