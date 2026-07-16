from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from protein_ensemble.benchmarks.context_layer import (
    AROMATIC_AA,
    DEFAULT_RADII,
    HBOND_ELEMENTS,
    HYDROPHOBIC_AA,
    ION_NAMES,
    NEGATIVE_AA,
    POSITIVE_AA,
    ParsedContext,
    ResidueRecord,
    classify_residue_kind,
    min_distance,
    parse_model_residues,
    protein_records,
    protein_sequence,
    row_float,
    stack_atom_table,
    unique_join,
)
from protein_ensemble.preprocessing.geometry import TORSION_NAMES
from protein_ensemble.proteome.resolve_structures import safe_id, sequence_identity
from protein_ensemble.proteome.search import best_ungapped_window


@dataclass(frozen=True)
class CandidateStructure:
    chunk_id: str
    accession: str
    gene_name: str
    protein_name: str
    source: str
    structure_id: str
    chain_id: str
    cif_path: Path
    geometry_npz: Path
    torsion_csv: Path | None
    chunk_start: int
    chunk_end: int
    resolved_uniprot_start: int
    resolved_uniprot_end: int
    sequence_length: int
    slice_mode: str
    slice_sequence_identity: float
    best_proteome_hit_score: float
    signature_ids: str
    match_classes: str

    @property
    def context_id(self) -> str:
        return safe_id(f"{self.chunk_id}_{self.source}_{self.structure_id}_{self.chain_id}")


@dataclass(frozen=True)
class TargetResolution:
    target_residues: tuple[ResidueRecord, ...]
    all_residues: tuple[ResidueRecord, ...]
    chain_id: str
    mode: str
    sequence_identity: float
    warnings: tuple[str, ...]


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


def load_candidate_structures(
    manifest_paths: list[Path],
    *,
    accessions: set[str] | None = None,
    chunks: set[str] | None = None,
) -> list[CandidateStructure]:
    structures: dict[str, CandidateStructure] = {}
    for manifest_path in manifest_paths:
        for row in read_csv(manifest_path):
            if row.get("status") != "success":
                continue
            accession = row.get("accession", "")
            chunk_id = row.get("chunk_id", "")
            if accessions and accession not in accessions:
                continue
            if chunks and chunk_id not in chunks:
                continue
            cif_path = Path(row.get("cif_path", ""))
            geometry_npz = Path(row.get("geometry_npz", ""))
            if not cif_path.exists() or not geometry_npz.exists():
                continue
            item = CandidateStructure(
                chunk_id=chunk_id,
                accession=accession,
                gene_name=row.get("gene_name", ""),
                protein_name=row.get("protein_name", ""),
                source=row.get("source", ""),
                structure_id=row.get("structure_id", ""),
                chain_id=row.get("chain_id", ""),
                cif_path=cif_path,
                geometry_npz=geometry_npz,
                torsion_csv=Path(row["torsion_csv"]) if row.get("torsion_csv") else None,
                chunk_start=_to_int(row.get("chunk_start_1based")),
                chunk_end=_to_int(row.get("chunk_end_1based")),
                resolved_uniprot_start=_to_int(row.get("resolved_uniprot_start")),
                resolved_uniprot_end=_to_int(row.get("resolved_uniprot_end")),
                sequence_length=_to_int(row.get("sequence_length")),
                slice_mode=row.get("slice_mode", ""),
                slice_sequence_identity=_to_float(row.get("slice_sequence_identity")),
                best_proteome_hit_score=_to_float(row.get("best_proteome_hit_score")),
                signature_ids=row.get("signature_ids", ""),
                match_classes=row.get("match_classes", ""),
            )
            structures[item.context_id] = item
    return sorted(
        structures.values(),
        key=lambda item: (-item.best_proteome_hit_score, item.chunk_id, item.source, item.structure_id),
    )


def load_geometry(path: Path) -> dict[str, object]:
    with np.load(path, allow_pickle=False) as data:
        metadata = json.loads(str(np.asarray(data["metadata_json"]).item()))
        return {
            "sequence": str(np.asarray(data["sequence"]).item()),
            "coords": np.asarray(data["coords"], dtype=np.float32),
            "torsion_angles": np.asarray(data["torsion_angles"], dtype=np.float32),
            "torsion_sincos": np.asarray(data["torsion_sincos"], dtype=np.float32),
            "torsion_mask": np.asarray(data["torsion_mask"]),
            "metadata": metadata,
        }


def mark_target_residues(
    residues: list[ResidueRecord],
    target_records: list[ResidueRecord],
) -> tuple[ResidueRecord, ...]:
    target_ids = {record.node_id: index for index, record in enumerate(target_records)}
    marked: list[ResidueRecord] = []
    for record in residues:
        if record.node_id in target_ids:
            marked.append(
                ResidueRecord(
                    node_id=record.node_id,
                    chain_id=record.chain_id,
                    residue_name=record.residue_name,
                    residue_number=record.residue_number,
                    insertion_code=record.insertion_code,
                    kind=record.kind,
                    aa=record.aa,
                    atoms=record.atoms,
                    is_target_residue=True,
                    target_residue_index=target_ids[record.node_id] + 1,
                )
            )
        else:
            marked.append(record)
    return tuple(marked)


def resolve_target_in_structure(
    structure: CandidateStructure,
    sequence: str,
    *,
    allow_fuzzy: bool = True,
) -> TargetResolution:
    residues, by_chain = parse_model_residues(structure.cif_path)
    warnings: list[str] = []

    if structure.chain_id not in by_chain:
        available = ", ".join(sorted(by_chain))
        raise ValueError(
            f"Chain {structure.chain_id!r} not found in {structure.cif_path}; available chains: {available}"
        )

    chain_proteins = protein_records(by_chain[structure.chain_id])
    chain_sequence = protein_sequence(by_chain[structure.chain_id])
    start = chain_sequence.find(sequence)
    mode = "exact_sequence"
    identity = 1.0
    if start < 0 and allow_fuzzy:
        match = best_ungapped_window(sequence, chain_sequence)
        if match is not None and match.identity >= 0.95:
            start = match.start
            mode = "fuzzy_sequence"
            identity = match.identity

    if start < 0:
        metadata = load_geometry(structure.geometry_npz)["metadata"]
        slice_start = _to_int(metadata.get("slice_start0"), default=-1)
        slice_end = _to_int(metadata.get("slice_end0"), default=-1)
        if 0 <= slice_start < slice_end <= len(chain_proteins):
            candidate = "".join(record.aa for record in chain_proteins[slice_start:slice_end])
            identity = sequence_identity(candidate, sequence) if len(candidate) == len(sequence) else 0.0
            if identity >= 0.80:
                start = slice_start
                mode = "metadata_slice"
                warnings.append(
                    f"Used geometry metadata slice because sequence match failed; identity={identity:.3f}"
                )

    if start < 0:
        raise ValueError(f"Could not locate geometry sequence for {structure.context_id}")

    target_records = chain_proteins[start : start + len(sequence)]
    marked = mark_target_residues(residues, target_records)
    target_ids = {record.node_id for record in target_records}
    marked_targets = tuple(record for record in marked if record.node_id in target_ids)
    return TargetResolution(
        target_residues=marked_targets,
        all_residues=marked,
        chain_id=structure.chain_id,
        mode=mode,
        sequence_identity=identity,
        warnings=tuple(warnings),
    )


def context_scope(structure: CandidateStructure, residues: tuple[ResidueRecord, ...]) -> str:
    if structure.source == "alphafold":
        return "alphafold_full_monomer"
    has_other_chain = any(
        residue.kind == "protein" and residue.chain_id != structure.chain_id
        for residue in residues
    )
    has_hetero = any(residue.kind in {"ligand", "ion", "nucleic_acid", "water"} for residue in residues)
    if has_other_chain and has_hetero:
        return "experimental_complex_with_hetero"
    if has_other_chain:
        return "experimental_multichain"
    if has_hetero:
        return "experimental_monomer_with_hetero"
    return "experimental_monomer"


def metal_coordination_candidate_count(
    target_atom_coords: np.ndarray,
    target_atom_elements: np.ndarray,
    ion_coords: np.ndarray,
    *,
    radius: float = 3.0,
) -> int:
    if len(target_atom_coords) == 0 or len(ion_coords) == 0:
        return 0
    donor_mask = np.isin(target_atom_elements, list(HBOND_ELEMENTS))
    if not np.any(donor_mask):
        return 0
    distances = target_atom_coords[donor_mask][:, None, :] - ion_coords[None, :, :]
    return int(np.sum(np.min(np.linalg.norm(distances, axis=-1), axis=0) <= radius))


def compute_candidate_context_features(
    structure: CandidateStructure,
    target: TargetResolution,
    geometry: dict[str, object],
    *,
    radii: tuple[float, ...],
    contact_radius: float,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    parsed = ParsedContext(
        pdb_id=structure.structure_id,
        source_path=structure.cif_path,
        assembly_label=context_scope(structure, target.all_residues),
        target_chain_id_requested=structure.chain_id,
        target_chain_id_in_structure=target.chain_id,
        residues=target.all_residues,
        target_residues=target.target_residues,
        warnings=target.warnings,
    )
    atoms = stack_atom_table(parsed.residues)
    coords = atoms["coords"]
    residue_indices = atoms["residue_indices"]
    chain_ids = atoms["chain_ids"]
    kinds = atoms["kinds"]
    residue_names = atoms["residue_names"]
    residue_numbers = atoms["residue_numbers"]
    aas = atoms["aas"]
    elements = atoms["elements"]
    node_ids = atoms["node_ids"]
    is_target_atom = atoms["is_target"]

    torsion_angles = np.asarray(geometry["torsion_angles"], dtype=np.float32)
    torsion_mask = np.asarray(geometry["torsion_mask"])

    context_rows: list[dict[str, object]] = []
    all_external_chains: set[str] = set()
    all_ligands: set[str] = set()
    all_ions: set[str] = set()
    all_waters: set[str] = set()
    all_nucleic_chains: set[str] = set()

    residue_kind_by_index = {
        index: residue.kind for index, residue in enumerate(parsed.residues)
    }

    for local_index, residue in enumerate(parsed.target_residues):
        own_atom_mask = np.asarray(node_ids == residue.node_id)
        target_coords = coords[own_atom_mask]
        target_elements = elements[own_atom_mask]
        other_mask = ~own_atom_mask
        context_mask = other_mask & ~is_target_atom
        same_chain_context = context_mask & (chain_ids == parsed.target_chain_id_in_structure)
        external_chain_context = context_mask & (chain_ids != parsed.target_chain_id_in_structure)

        distances = np.full((len(coords),), np.inf, dtype=np.float32)
        if len(target_coords):
            deltas = target_coords[:, None, :] - coords[None, :, :]
            distances = np.min(np.linalg.norm(deltas, axis=-1), axis=0)

        uniprot_position = structure.resolved_uniprot_start + local_index
        row: dict[str, object] = {
            "context_id": structure.context_id,
            "chunk_id": structure.chunk_id,
            "accession": structure.accession,
            "gene_name": structure.gene_name,
            "protein_name": structure.protein_name,
            "source": structure.source,
            "context_scope": parsed.assembly_label,
            "structure_id": structure.structure_id,
            "chain_id": structure.chain_id,
            "cif_path": str(structure.cif_path),
            "geometry_npz": str(structure.geometry_npz),
            "residue_offset": local_index,
            "uniprot_position": uniprot_position,
            "aa": residue.aa,
            "residue_name": residue.residue_name,
            "structure_residue_number": residue.residue_number,
            "resolved_uniprot_start": structure.resolved_uniprot_start,
            "resolved_uniprot_end": structure.resolved_uniprot_end,
            "phi": "",
            "psi": "",
            "omega": "",
            "phi_valid": False,
            "psi_valid": False,
            "omega_valid": False,
        }
        if local_index < len(torsion_angles):
            for torsion_i, torsion_name in enumerate(TORSION_NAMES):
                valid = bool(torsion_mask[local_index, torsion_i])
                row[f"{torsion_name}_valid"] = valid
                row[torsion_name] = (
                    "" if not valid else f"{float(np.degrees(torsion_angles[local_index, torsion_i])):.3f}"
                )

        for radius in radii:
            suffix = f"{radius:g}A"
            within = distances <= radius
            same_protein_mask = within & same_chain_context & (kinds == "protein")
            external_protein_mask = within & external_chain_context & (kinds == "protein")
            ligand_mask = within & context_mask & (kinds == "ligand")
            ion_mask = within & context_mask & (kinds == "ion")
            water_mask = within & context_mask & (kinds == "water")
            nucleic_mask = within & context_mask & (kinds == "nucleic_acid")
            protein_mask = same_protein_mask | external_protein_mask

            same_residue_hits = set(int(index) for index in residue_indices[same_protein_mask])
            external_residue_hits = set(int(index) for index in residue_indices[external_protein_mask])
            hydrophobic_hits = set(
                int(index)
                for index in residue_indices[protein_mask & np.isin(aas, list(HYDROPHOBIC_AA))]
            )
            aromatic_hits = set(
                int(index)
                for index in residue_indices[protein_mask & np.isin(aas, list(AROMATIC_AA))]
            )
            positive_hits = set(
                int(index)
                for index in residue_indices[protein_mask & np.isin(aas, list(POSITIVE_AA))]
            )
            negative_hits = set(
                int(index)
                for index in residue_indices[protein_mask & np.isin(aas, list(NEGATIVE_AA))]
            )
            zinc_mask = ion_mask & np.isin(residue_names, ["ZN"])

            row[f"same_chain_rest_atom_count_{suffix}"] = int(np.sum(same_protein_mask))
            row[f"same_chain_rest_residue_count_{suffix}"] = len(same_residue_hits)
            row[f"external_chain_atom_count_{suffix}"] = int(np.sum(external_protein_mask))
            row[f"external_chain_residue_count_{suffix}"] = len(external_residue_hits)
            row[f"nearby_ligand_atom_count_{suffix}"] = int(np.sum(ligand_mask))
            row[f"nearby_ion_count_{suffix}"] = len(set(node_ids[ion_mask]))
            row[f"nearby_zinc_count_{suffix}"] = len(set(node_ids[zinc_mask]))
            row[f"nearby_water_atom_count_{suffix}"] = int(np.sum(water_mask))
            row[f"nearby_nucleic_acid_atom_count_{suffix}"] = int(np.sum(nucleic_mask))
            row[f"hydrophobic_environment_score_{suffix}"] = len(hydrophobic_hits)
            row[f"aromatic_environment_score_{suffix}"] = len(aromatic_hits)
            row[f"charge_environment_score_{suffix}"] = len(positive_hits) - len(negative_hits)

            if radius == contact_radius:
                external_chains = set(str(value) for value in chain_ids[external_protein_mask])
                ligands = set(str(value) for value in residue_names[ligand_mask])
                ions = set(str(value) for value in residue_names[ion_mask])
                waters = set(str(value) for value in node_ids[water_mask])
                nucleic_chains = set(str(value) for value in chain_ids[nucleic_mask])
                all_external_chains.update(external_chains)
                all_ligands.update(ligands)
                all_ions.update(ions)
                all_waters.update(waters)
                all_nucleic_chains.update(nucleic_chains)
                row["external_chain_ids_6A"] = unique_join(list(external_chains))
                row["nearby_ligand_types_6A"] = unique_join(list(ligands))
                row["nearby_ion_types_6A"] = unique_join(list(ions))

        hetero_mask = context_mask & np.isin(kinds, ["ligand", "ion"])
        ligand_mask_all = context_mask & (kinds == "ligand")
        ion_mask_all = context_mask & (kinds == "ion")
        zinc_mask_all = ion_mask_all & np.isin(residue_names, ["ZN"])
        water_mask_all = context_mask & (kinds == "water")
        hbond_context_mask = context_mask & np.isin(elements, list(HBOND_ELEMENTS))

        min_hetero = float(np.min(distances[hetero_mask])) if np.any(hetero_mask) else math.inf
        min_ligand = float(np.min(distances[ligand_mask_all])) if np.any(ligand_mask_all) else math.inf
        min_ion = float(np.min(distances[ion_mask_all])) if np.any(ion_mask_all) else math.inf
        min_zinc = float(np.min(distances[zinc_mask_all])) if np.any(zinc_mask_all) else math.inf
        min_water = float(np.min(distances[water_mask_all])) if np.any(water_mask_all) else math.inf

        hbond_count = 0
        if np.any(np.isin(target_elements, list(HBOND_ELEMENTS))) and np.any(hbond_context_mask):
            target_donors = target_coords[np.isin(target_elements, list(HBOND_ELEMENTS))]
            hbond_dist = target_donors[:, None, :] - coords[hbond_context_mask][None, :, :]
            hbond_count = int(np.sum(np.min(np.linalg.norm(hbond_dist, axis=-1), axis=0) <= 3.5))

        metal_count = metal_coordination_candidate_count(
            target_coords,
            target_elements,
            coords[ion_mask_all],
        )
        zinc_coordination_count = metal_coordination_candidate_count(
            target_coords,
            target_elements,
            coords[zinc_mask_all],
        )
        heavy_nonself_8a = int(np.sum((distances <= 8.0) & other_mask & (kinds != "water")))
        protein_packing_8a = int(
            np.sum((distances <= 8.0) & context_mask & (kinds == "protein"))
        )
        external_contact_count = int(row.get("external_chain_atom_count_6A", 0))
        same_chain_contact_count = int(row.get("same_chain_rest_atom_count_6A", 0))

        row["same_chain_contact_count"] = same_chain_contact_count
        row["external_interface_contact_count"] = external_contact_count
        row["total_protein_contact_count"] = same_chain_contact_count + external_contact_count
        row["min_distance_to_heteroatom"] = "" if math.isinf(min_hetero) else f"{min_hetero:.3f}"
        row["min_distance_to_ligand"] = "" if math.isinf(min_ligand) else f"{min_ligand:.3f}"
        row["min_distance_to_ion"] = "" if math.isinf(min_ion) else f"{min_ion:.3f}"
        row["min_distance_to_zinc"] = "" if math.isinf(min_zinc) else f"{min_zinc:.3f}"
        row["min_distance_to_water"] = "" if math.isinf(min_water) else f"{min_water:.3f}"
        row["solvent_exposure_proxy"] = f"{1.0 / (1.0 + heavy_nonself_8a):.6f}"
        row["protein_packing_density_8A"] = protein_packing_8a
        row["hydrophobic_environment_score"] = int(row.get("hydrophobic_environment_score_8A", 0))
        row["charge_environment_score"] = int(row.get("charge_environment_score_8A", 0))
        row["hbond_opportunity_count_3p5A"] = hbond_count
        row["metal_coordination_candidate_count_3A"] = metal_count
        row["zinc_coordination_candidate_count_3A"] = zinc_coordination_count
        row["external_interface_flag"] = external_contact_count > 0
        row["intraprotein_context_flag"] = same_chain_contact_count > 0
        row["hetero_context_flag"] = (
            row_float(row.get("nearby_ligand_atom_count_6A"), 0.0) > 0
            or row_float(row.get("nearby_ion_count_6A"), 0.0) > 0
        )
        row["metal_context_flag"] = row_float(row.get("nearby_ion_count_6A"), 0.0) > 0
        row["zinc_context_flag"] = row_float(row.get("nearby_zinc_count_6A"), 0.0) > 0
        row["context_change_score"] = ""
        row["context_residue_kind"] = residue_kind_by_index.get(int(residue_indices[own_atom_mask][0]), "protein")
        context_rows.append(row)

    residue_summary = {
        "context_id": structure.context_id,
        "chunk_id": structure.chunk_id,
        "accession": structure.accession,
        "gene_name": structure.gene_name,
        "protein_name": structure.protein_name,
        "source": structure.source,
        "context_scope": parsed.assembly_label,
        "structure_id": structure.structure_id,
        "chain_id": structure.chain_id,
        "cif_path": str(structure.cif_path),
        "geometry_npz": str(structure.geometry_npz),
        "chunk_start_1based": structure.chunk_start,
        "chunk_end_1based": structure.chunk_end,
        "resolved_uniprot_start": structure.resolved_uniprot_start,
        "resolved_uniprot_end": structure.resolved_uniprot_end,
        "resolved_length": len(parsed.target_residues),
        "target_resolution_mode": target.mode,
        "target_sequence_identity": target.sequence_identity,
        "source_chain_count": len({residue.chain_id for residue in parsed.residues}),
        "source_protein_chain_count": len(
            {residue.chain_id for residue in parsed.residues if residue.kind == "protein"}
        ),
        "source_ligand_types": unique_join(
            [residue.residue_name for residue in parsed.residues if residue.kind == "ligand"]
        ),
        "source_ion_types": unique_join(
            [residue.residue_name for residue in parsed.residues if residue.kind == "ion"]
        ),
        "source_has_waters": any(residue.kind == "water" for residue in parsed.residues),
        "neighboring_external_chains_6A": unique_join(list(all_external_chains)),
        "nearby_ligands_6A": unique_join(list(all_ligands)),
        "nearby_ions_6A": unique_join(list(all_ions)),
        "nearby_water_node_count_6A": len(all_waters),
        "nearby_nucleic_acid_chains_6A": unique_join(list(all_nucleic_chains)),
        "external_interface_residue_count": sum(
            bool(row.get("external_interface_flag")) for row in context_rows
        ),
        "hetero_context_residue_count": sum(bool(row.get("hetero_context_flag")) for row in context_rows),
        "metal_context_residue_count": sum(bool(row.get("metal_context_flag")) for row in context_rows),
        "zinc_context_residue_count": sum(bool(row.get("zinc_context_flag")) for row in context_rows),
        "mean_protein_packing_density_8A": float(
            np.mean([row_float(row.get("protein_packing_density_8A")) for row in context_rows])
        )
        if context_rows
        else 0.0,
        "warnings": ";".join(parsed.warnings),
    }
    return context_rows, residue_summary


def graph_for_candidate_context(
    structure: CandidateStructure,
    target: TargetResolution,
    out_path: str | Path,
    *,
    graph_radius: float,
    include_waters: bool,
) -> None:
    target_residues = list(target.target_residues)
    context_candidates = [
        residue
        for residue in target.all_residues
        if not residue.is_target_residue and (include_waters or residue.kind != "water")
    ]

    selected_context: list[ResidueRecord] = []
    context_min_distances: list[float] = []
    for residue in context_candidates:
        if not target_residues:
            continue
        distance = min(min_distance(target_residue.coords, residue.coords) for target_residue in target_residues)
        if distance <= graph_radius:
            selected_context.append(residue)
            context_min_distances.append(distance)

    nodes = target_residues + selected_context
    edge_src: list[int] = []
    edge_dst: list[int] = []
    edge_distance: list[float] = []
    edge_kind: list[int] = []

    for index in range(len(target_residues) - 1):
        edge_src.extend([index, index + 1])
        edge_dst.extend([index + 1, index])
        edge_distance.extend([0.0, 0.0])
        edge_kind.extend([1, 1])

    for target_i, target_residue in enumerate(target_residues):
        for context_j, residue in enumerate(selected_context, start=len(target_residues)):
            distance = min_distance(target_residue.coords, residue.coords)
            if distance <= graph_radius:
                edge_src.extend([target_i, context_j])
                edge_dst.extend([context_j, target_i])
                edge_distance.extend([distance, distance])
                if residue.kind == "protein" and residue.chain_id == structure.chain_id:
                    kind = 2
                elif residue.kind == "protein":
                    kind = 3
                elif residue.kind == "ion":
                    kind = 4
                elif residue.kind == "ligand":
                    kind = 5
                elif residue.kind == "water":
                    kind = 6
                elif residue.kind == "nucleic_acid":
                    kind = 7
                else:
                    kind = 8
                edge_kind.extend([kind, kind])

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    centroids = np.asarray(
        [np.mean(node.coords, axis=0) if len(node.coords) else np.zeros((3,), dtype=np.float32) for node in nodes],
        dtype=np.float32,
    )
    np.savez_compressed(
        out_path,
        context_id=np.asarray(structure.context_id),
        chunk_id=np.asarray(structure.chunk_id),
        accession=np.asarray(structure.accession),
        source=np.asarray(structure.source),
        structure_id=np.asarray(structure.structure_id),
        node_id=np.asarray([node.node_id for node in nodes]),
        node_type=np.asarray(
            ["target_residue" if node.is_target_residue else node.kind for node in nodes]
        ),
        chain_id=np.asarray([node.chain_id for node in nodes]),
        residue_name=np.asarray([node.residue_name for node in nodes]),
        residue_number=np.asarray(
            [-1 if node.residue_number is None else node.residue_number for node in nodes],
            dtype=np.int32,
        ),
        aa=np.asarray([node.aa for node in nodes]),
        centroid=centroids,
        target_residue_index=np.asarray(
            [-1 if node.target_residue_index is None else node.target_residue_index for node in nodes],
            dtype=np.int32,
        ),
        context_min_distance=np.asarray(
            [0.0] * len(target_residues) + context_min_distances,
            dtype=np.float32,
        ),
        edge_index=np.asarray([edge_src, edge_dst], dtype=np.int64),
        edge_distance=np.asarray(edge_distance, dtype=np.float32),
        edge_kind=np.asarray(edge_kind, dtype=np.uint8),
        graph_radius=np.asarray(graph_radius, dtype=np.float32),
    )


def context_change(row_a: dict[str, object], row_b: dict[str, object]) -> float:
    features = [
        "same_chain_contact_count",
        "external_interface_contact_count",
        "nearby_ligand_atom_count_6A",
        "nearby_ion_count_6A",
        "nearby_zinc_count_6A",
        "nearby_water_atom_count_6A",
        "protein_packing_density_8A",
        "hydrophobic_environment_score",
        "charge_environment_score",
        "metal_coordination_candidate_count_3A",
        "zinc_coordination_candidate_count_3A",
    ]
    score = 0.0
    for feature in features:
        a = row_float(row_a.get(feature), 0.0)
        b = row_float(row_b.get(feature), 0.0)
        score += abs(a - b) / max(abs(a), abs(b), 1.0)

    for feature in ["min_distance_to_heteroatom", "min_distance_to_ion", "min_distance_to_zinc"]:
        a = row_float(row_a.get(feature), 20.0)
        b = row_float(row_b.get(feature), 20.0)
        score += min(abs(a - b) / 10.0, 1.0)
    return float(score)


def circular_delta_deg(a: object, b: object) -> float:
    a_val = row_float(a, math.nan)
    b_val = row_float(b, math.nan)
    if math.isnan(a_val) or math.isnan(b_val):
        return math.nan
    delta = math.atan2(math.sin(math.radians(b_val - a_val)), math.cos(math.radians(b_val - a_val)))
    return math.degrees(delta)


def compare_context_sources(rows: list[dict[str, object]]) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    by_chunk: dict[str, dict[str, list[dict[str, object]]]] = {}
    for row in rows:
        by_chunk.setdefault(str(row["chunk_id"]), {}).setdefault(str(row["context_id"]), []).append(row)

    residue_rows: list[dict[str, object]] = []
    summary_rows: list[dict[str, object]] = []
    for chunk_id, by_context in sorted(by_chunk.items()):
        context_ids = sorted(by_context)
        for index_a in range(len(context_ids)):
            for index_b in range(index_a + 1, len(context_ids)):
                context_a = context_ids[index_a]
                context_b = context_ids[index_b]
                rows_a = {int(row["uniprot_position"]): row for row in by_context[context_a]}
                rows_b = {int(row["uniprot_position"]): row for row in by_context[context_b]}
                overlap = sorted(set(rows_a) & set(rows_b))
                if not overlap:
                    continue

                scores: list[float] = []
                torsion_displacements: list[float] = []
                external_gain = 0
                external_loss = 0
                metal_gain = 0
                metal_loss = 0
                zinc_gain = 0
                zinc_loss = 0
                for position in overlap:
                    row_a = rows_a[position]
                    row_b = rows_b[position]
                    score = context_change(row_a, row_b)
                    scores.append(score)
                    dphi = circular_delta_deg(row_a.get("phi"), row_b.get("phi"))
                    dpsi = circular_delta_deg(row_a.get("psi"), row_b.get("psi"))
                    if math.isnan(dphi) or math.isnan(dpsi):
                        torsion = math.nan
                    else:
                        torsion = math.sqrt(dphi * dphi + dpsi * dpsi)
                        torsion_displacements.append(torsion)

                    ext_a = row_float(row_a.get("external_interface_contact_count"), 0.0) > 0
                    ext_b = row_float(row_b.get("external_interface_contact_count"), 0.0) > 0
                    metal_a = bool(row_a.get("metal_context_flag"))
                    metal_b = bool(row_b.get("metal_context_flag"))
                    zinc_a = bool(row_a.get("zinc_context_flag"))
                    zinc_b = bool(row_b.get("zinc_context_flag"))
                    external_gain += int((not ext_a) and ext_b)
                    external_loss += int(ext_a and (not ext_b))
                    metal_gain += int((not metal_a) and metal_b)
                    metal_loss += int(metal_a and (not metal_b))
                    zinc_gain += int((not zinc_a) and zinc_b)
                    zinc_loss += int(zinc_a and (not zinc_b))

                    residue_rows.append(
                        {
                            "chunk_id": chunk_id,
                            "accession": row_a["accession"],
                            "gene_name": row_a["gene_name"],
                            "context_a": context_a,
                            "context_b": context_b,
                            "source_a": row_a["source"],
                            "source_b": row_b["source"],
                            "structure_a": row_a["structure_id"],
                            "structure_b": row_b["structure_id"],
                            "uniprot_position": position,
                            "aa": row_a["aa"],
                            "context_change_score": f"{score:.6f}",
                            "torsion_displacement_deg": "" if math.isnan(torsion) else f"{torsion:.3f}",
                            "same_chain_contact_delta": row_float(row_b.get("same_chain_contact_count"))
                            - row_float(row_a.get("same_chain_contact_count")),
                            "external_contact_delta": row_float(row_b.get("external_interface_contact_count"))
                            - row_float(row_a.get("external_interface_contact_count")),
                            "ligand_atom_delta_6A": row_float(row_b.get("nearby_ligand_atom_count_6A"))
                            - row_float(row_a.get("nearby_ligand_atom_count_6A")),
                            "ion_count_delta_6A": row_float(row_b.get("nearby_ion_count_6A"))
                            - row_float(row_a.get("nearby_ion_count_6A")),
                            "zinc_count_delta_6A": row_float(row_b.get("nearby_zinc_count_6A"))
                            - row_float(row_a.get("nearby_zinc_count_6A")),
                            "metal_context_a": metal_a,
                            "metal_context_b": metal_b,
                            "zinc_context_a": zinc_a,
                            "zinc_context_b": zinc_b,
                        }
                    )

                score_array = np.asarray(scores, dtype=np.float32)
                torsion_array = np.asarray(torsion_displacements, dtype=np.float32)
                first = by_context[context_a][0]
                summary_rows.append(
                    {
                        "chunk_id": chunk_id,
                        "accession": first["accession"],
                        "gene_name": first["gene_name"],
                        "context_a": context_a,
                        "context_b": context_b,
                        "source_a": by_context[context_a][0]["source"],
                        "source_b": by_context[context_b][0]["source"],
                        "structure_a": by_context[context_a][0]["structure_id"],
                        "structure_b": by_context[context_b][0]["structure_id"],
                        "overlap_residue_count": len(overlap),
                        "mean_context_change_score": float(np.mean(score_array)) if len(score_array) else 0.0,
                        "max_context_change_score": float(np.max(score_array)) if len(score_array) else 0.0,
                        "mean_torsion_displacement_deg": float(np.mean(torsion_array))
                        if len(torsion_array)
                        else "",
                        "max_torsion_displacement_deg": float(np.max(torsion_array))
                        if len(torsion_array)
                        else "",
                        "external_interface_gain_count": external_gain,
                        "external_interface_loss_count": external_loss,
                        "metal_context_gain_count": metal_gain,
                        "metal_context_loss_count": metal_loss,
                        "zinc_context_gain_count": zinc_gain,
                        "zinc_context_loss_count": zinc_loss,
                    }
                )
    return residue_rows, summary_rows


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build full-protein and molecular context features for human fold-switch candidate chunks."
    )
    parser.add_argument(
        "--structure-manifest",
        type=Path,
        action="append",
        default=None,
        help="candidate_structure_manifest.csv from resolve_structures. Can be provided multiple times.",
    )
    parser.add_argument("--out-dir", type=Path, default=Path("data/human_candidate_context"))
    parser.add_argument("--accession", action="append", default=[])
    parser.add_argument("--chunk-id", action="append", default=[])
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--radii", nargs="+", type=float, default=list(DEFAULT_RADII))
    parser.add_argument("--contact-radius", type=float, default=6.0)
    parser.add_argument("--graph-radius", type=float, default=8.0)
    parser.add_argument("--include-waters-in-graph", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    manifest_paths = args.structure_manifest or [
        Path("data/human_candidate_structures/candidate_structure_manifest.csv")
    ]
    structures = load_candidate_structures(
        manifest_paths,
        accessions=set(args.accession) if args.accession else None,
        chunks=set(args.chunk_id) if args.chunk_id else None,
    )
    if args.limit is not None:
        structures = structures[: args.limit]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest_rows: list[dict[str, object]] = []
    residue_rows: list[dict[str, object]] = []
    run_rows: list[dict[str, object]] = []

    for index, structure in enumerate(structures, start=1):
        try:
            geometry = load_geometry(structure.geometry_npz)
            sequence = str(geometry["sequence"])
            target = resolve_target_in_structure(structure, sequence)
            rows, summary = compute_candidate_context_features(
                structure,
                target,
                geometry,
                radii=tuple(args.radii),
                contact_radius=args.contact_radius,
            )
            graph_for_candidate_context(
                structure,
                target,
                args.out_dir / "context_graphs" / f"{structure.context_id}.npz",
                graph_radius=args.graph_radius,
                include_waters=args.include_waters_in_graph,
            )
            residue_rows.extend(rows)
            manifest_rows.append(summary)
            run_rows.append(
                {
                    "context_id": structure.context_id,
                    "chunk_id": structure.chunk_id,
                    "accession": structure.accession,
                    "source": structure.source,
                    "status": "success",
                    "residue_count": len(rows),
                }
            )
            print(f"[{index}/{len(structures)}] {structure.context_id} success")
        except Exception as exc:  # noqa: BLE001 - keep large candidate batches moving.
            run_rows.append(
                {
                    "context_id": structure.context_id,
                    "chunk_id": structure.chunk_id,
                    "accession": structure.accession,
                    "source": structure.source,
                    "status": "failed",
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }
            )
            print(f"[{index}/{len(structures)}] {structure.context_id} failed: {exc}")

    comparison_rows, comparison_summary_rows = compare_context_sources(residue_rows)
    write_csv(args.out_dir / "candidate_context_manifest.csv", manifest_rows)
    write_csv(args.out_dir / "residue_context_features.csv", residue_rows)
    write_csv(args.out_dir / "context_source_comparisons.csv", comparison_rows)
    write_csv(args.out_dir / "summary" / "chunk_context_summary.csv", comparison_summary_rows)
    write_csv(args.out_dir / "run_manifest.csv", run_rows)
    (args.out_dir / "run_metadata.json").write_text(
        json.dumps(
            {
                "structure_manifest_paths": [str(path) for path in manifest_paths],
                "structure_count": len(structures),
                "success_count": sum(row["status"] == "success" for row in run_rows),
                "failed_count": sum(row["status"] == "failed" for row in run_rows),
                "residue_feature_count": len(residue_rows),
                "comparison_count": len(comparison_rows),
                "comparison_summary_count": len(comparison_summary_rows),
                "radii": list(args.radii),
                "contact_radius": args.contact_radius,
                "graph_radius": args.graph_radius,
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )

    failed = sum(row["status"] == "failed" for row in run_rows)
    print(
        "Done: "
        f"{len(structures) - failed} success, {failed} failed, "
        f"{len(residue_rows)} residue context rows. Output: {args.out_dir}"
    )
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
