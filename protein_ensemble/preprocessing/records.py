from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from protein_ensemble.preprocessing.fasta import PiscesRecord
from protein_ensemble.preprocessing.geometry import (
    ATOM_NAMES,
    TORSION_NAMES,
    build_backbone_graph,
    compute_backbone_torsions,
    compute_residue_frames,
)
from protein_ensemble.preprocessing.structure import extract_backbone_chain


def build_chain_record(
    record: PiscesRecord,
    cif_path: str | Path,
    out_path: str | Path,
    *,
    k_neighbors: int = 16,
) -> dict[str, object]:
    """Build and write one compressed geometric chain record."""

    backbone = extract_backbone_chain(
        cif_path,
        record.pdb_id,
        record.chain_id,
        expected_sequence=record.sequence,
    )
    angles, torsion_sincos, torsion_mask = compute_backbone_torsions(backbone.coords)
    frames, frame_origins = compute_residue_frames(backbone.coords)
    graph = build_backbone_graph(backbone.coords, k_neighbors=k_neighbors)

    length = len(backbone.sequence)
    metadata = {
        "pdb_chain": record.pdb_chain,
        "pdb_id": record.pdb_id,
        "chain_id": record.chain_id,
        "declared_length": record.declared_length,
        "length": length,
        "pisces_sequence": record.sequence,
        "sequence_matches_pisces": backbone.sequence == record.sequence,
        "method": record.method,
        "resolution": record.resolution,
        "r_factor": record.r_factor,
        "free_r_factor": record.free_r_factor,
        "description": record.description,
        "raw_header": record.raw_header,
        "atom_names": ATOM_NAMES,
        "torsion_names": TORSION_NAMES,
        "k_neighbors": k_neighbors,
        "warnings": backbone.warnings,
    }

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        sequence=np.asarray(backbone.sequence),
        residue_names=np.asarray(backbone.residue_names),
        residue_numbers=np.asarray(
            [-1 if value is None else value for value in backbone.residue_numbers],
            dtype=np.int32,
        ),
        insertion_codes=np.asarray(backbone.insertion_codes),
        coords=backbone.coords.astype(np.float32),
        mask=np.ones((length,), dtype=bool),
        torsion_angles=angles.astype(np.float32),
        torsion_sincos=torsion_sincos.astype(np.float32),
        torsion_mask=torsion_mask,
        frames=frames.astype(np.float32),
        frame_origins=frame_origins.astype(np.float32),
        edge_index=graph.edge_index,
        edge_kind=graph.edge_kind,
        edge_distance=graph.edge_distance,
        secondary_structure=np.full((length,), "X"),
        metadata_json=np.asarray(json.dumps(metadata, sort_keys=True)),
    )
    return metadata
