from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
from dataclasses import dataclass
from pathlib import Path
from urllib.error import HTTPError, URLError

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from protein_ensemble.preprocessing.download import (
    DownloadError,
    assembly_mmcif_path,
    download_assembly_mmcif,
    download_mmcif,
    mmcif_path,
)
from protein_ensemble.preprocessing.geometry import TORSION_NAMES
from protein_ensemble.preprocessing.structure import AA3_TO_AA1, _import_gemmi


DEFAULT_RADII = (4.0, 6.0, 8.0, 12.0)
WATER_NAMES = {"HOH", "WAT", "DOD", "H2O"}
ION_NAMES = {
    "LI",
    "NA",
    "K",
    "RB",
    "CS",
    "MG",
    "CA",
    "SR",
    "BA",
    "MN",
    "FE",
    "FE2",
    "FE3",
    "CO",
    "NI",
    "CU",
    "CU1",
    "ZN",
    "CD",
    "HG",
    "AL",
    "GA",
    "CL",
    "BR",
    "IOD",
    "F",
}
NUCLEIC_NAMES = {
    "A",
    "C",
    "G",
    "U",
    "I",
    "DA",
    "DC",
    "DG",
    "DT",
    "DI",
    "DU",
}
HYDROPHOBIC_AA = set("AVILMFWYCP")
AROMATIC_AA = set("FYW H".replace(" ", ""))
POSITIVE_AA = set("KRH")
NEGATIVE_AA = set("DE")
HBOND_ELEMENTS = {"N", "O", "S"}


@dataclass(frozen=True)
class StateManifestEntry:
    sequence_id: str
    state_id: str
    pdb_chain: str
    pdb_id: str
    chain_id: str
    label: str
    geometry_path: Path
    processed_sequence: str
    length: int
    source_reference: str


@dataclass(frozen=True)
class AtomRecord:
    coord: np.ndarray
    element: str
    atom_name: str


@dataclass(frozen=True)
class ResidueRecord:
    node_id: str
    chain_id: str
    residue_name: str
    residue_number: int | None
    insertion_code: str
    kind: str
    aa: str
    atoms: tuple[AtomRecord, ...]
    is_target_residue: bool = False
    target_residue_index: int | None = None

    @property
    def coords(self) -> np.ndarray:
        return np.asarray([atom.coord for atom in self.atoms], dtype=np.float32)

    @property
    def elements(self) -> list[str]:
        return [atom.element for atom in self.atoms]


@dataclass(frozen=True)
class ParsedContext:
    pdb_id: str
    source_path: Path
    assembly_label: str
    target_chain_id_requested: str
    target_chain_id_in_structure: str
    residues: tuple[ResidueRecord, ...]
    target_residues: tuple[ResidueRecord, ...]
    warnings: tuple[str, ...]


def row_float(value: object, default: float = 0.0) -> float:
    if value is None or value == "":
        return default
    try:
        return float(value)
    except ValueError:
        return default


def load_state_manifest(path: Path) -> list[StateManifestEntry]:
    entries: list[StateManifestEntry] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            entries.append(
                StateManifestEntry(
                    sequence_id=row["sequence_id"],
                    state_id=row["state_id"],
                    pdb_chain=row["pdb_chain"],
                    pdb_id=row["pdb_id"],
                    chain_id=row["chain_id"],
                    label=row["label"],
                    geometry_path=Path(row["geometry_path"]),
                    processed_sequence=row["processed_sequence"],
                    length=int(row["length"]),
                    source_reference=row["source_reference"],
                )
            )
    return entries


def classify_residue_kind(residue_name: str) -> str:
    name = residue_name.upper().strip()
    if name in WATER_NAMES:
        return "water"
    if name in ION_NAMES:
        return "ion"
    if name in AA3_TO_AA1:
        return "protein"
    if name in NUCLEIC_NAMES:
        return "nucleic_acid"
    return "ligand"


def residue_aa(residue_name: str, kind: str) -> str:
    name = residue_name.upper().strip()
    if kind == "protein":
        return AA3_TO_AA1.get(name, "X")
    if kind == "nucleic_acid":
        return name
    return ""


def residue_number(residue) -> int | None:
    seqid = getattr(residue, "seqid", None)
    if seqid is None:
        return None
    return getattr(seqid, "num", None)


def insertion_code(residue) -> str:
    seqid = getattr(residue, "seqid", None)
    if seqid is None:
        return ""
    icode = str(getattr(seqid, "icode", "") or "").strip()
    return "" if icode in {"", "\x00", "?"} else icode


def atom_element(atom) -> str:
    element = getattr(atom, "element", None)
    name = str(getattr(element, "name", "") or "").upper()
    if name:
        return name
    atom_name = atom.name.strip().upper()
    return atom_name[:1]


def keep_atom(atom) -> bool:
    element = atom_element(atom)
    return element not in {"H", "D"}


def residue_to_record(chain_id: str, residue, ordinal: int) -> ResidueRecord | None:
    atoms: list[AtomRecord] = []
    for atom in residue:
        if not keep_atom(atom):
            continue
        atoms.append(
            AtomRecord(
                coord=np.asarray([float(atom.pos.x), float(atom.pos.y), float(atom.pos.z)], dtype=np.float32),
                element=atom_element(atom),
                atom_name=atom.name.strip(),
            )
        )
    if not atoms:
        return None

    residue_name = residue.name.upper().strip()
    kind = classify_residue_kind(residue_name)
    number = residue_number(residue)
    icode = insertion_code(residue)
    node_id = f"{chain_id}:{number if number is not None else ordinal}{icode}:{residue_name}:{ordinal}"
    return ResidueRecord(
        node_id=node_id,
        chain_id=chain_id,
        residue_name=residue_name,
        residue_number=number,
        insertion_code=icode,
        kind=kind,
        aa=residue_aa(residue_name, kind),
        atoms=tuple(atoms),
    )


def parse_model_residues(cif_path: Path) -> tuple[list[ResidueRecord], dict[str, list[ResidueRecord]]]:
    gemmi = _import_gemmi()
    structure = gemmi.read_structure(str(cif_path))
    if len(structure) == 0:
        raise ValueError(f"No models found in {cif_path}")

    residues: list[ResidueRecord] = []
    by_chain: dict[str, list[ResidueRecord]] = {}
    for chain in structure[0]:
        chain_id = str(chain.name)
        chain_records: list[ResidueRecord] = []
        for ordinal, residue in enumerate(chain):
            record = residue_to_record(chain_id, residue, ordinal)
            if record is None:
                continue
            residues.append(record)
            chain_records.append(record)
        by_chain[chain_id] = chain_records
    return residues, by_chain


def protein_sequence(records: list[ResidueRecord]) -> str:
    return "".join(record.aa for record in records if record.kind == "protein")


def protein_records(records: list[ResidueRecord]) -> list[ResidueRecord]:
    return [record for record in records if record.kind == "protein"]


def resolve_target_segment(
    by_chain: dict[str, list[ResidueRecord]],
    requested_chain_id: str,
    processed_sequence: str,
) -> tuple[str, list[ResidueRecord], list[str]]:
    warnings: list[str] = []

    candidates: list[tuple[int, str, list[ResidueRecord]]] = []
    for chain_id, records in by_chain.items():
        proteins = protein_records(records)
        sequence = protein_sequence(records)
        start = sequence.find(processed_sequence)
        if start >= 0:
            score = 1 if chain_id == requested_chain_id else 0
            candidates.append((score, chain_id, proteins[start : start + len(processed_sequence)]))

    if candidates:
        candidates.sort(key=lambda item: item[0], reverse=True)
        score, chain_id, target = candidates[0]
        if chain_id != requested_chain_id:
            warnings.append(
                f"Target chain {requested_chain_id!r} not found with exact segment; "
                f"using assembly chain {chain_id!r} by sequence match."
            )
        return chain_id, target, warnings

    if requested_chain_id in by_chain:
        sequence = protein_sequence(by_chain[requested_chain_id])
        raise ValueError(
            f"Requested chain {requested_chain_id!r} is present but does not contain "
            f"processed segment of length {len(processed_sequence)}. Chain sequence length: {len(sequence)}."
        )
    available = ", ".join(sorted(by_chain))
    raise ValueError(
        f"Could not locate processed segment in assembly. Requested chain {requested_chain_id!r}; "
        f"available chains: {available}"
    )


def mark_target_residues(
    residues: list[ResidueRecord],
    target_records: list[ResidueRecord],
) -> tuple[ResidueRecord, ...]:
    target_ids = {record.node_id: index + 1 for index, record in enumerate(target_records)}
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
                    target_residue_index=target_ids[record.node_id],
                )
            )
        else:
            marked.append(record)
    return tuple(marked)


def resolve_structure_path(
    entry: StateManifestEntry,
    *,
    assembly_dir: Path,
    mmcif_dir: Path,
    assembly_id: int,
    download: bool,
) -> tuple[Path, str, str]:
    assembly_path = assembly_mmcif_path(assembly_dir, entry.pdb_id, assembly_id)
    if download:
        try:
            return (
                download_assembly_mmcif(entry.pdb_id, assembly_dir, assembly_id=assembly_id),
                f"biological_assembly_{assembly_id}",
                "",
            )
        except (DownloadError, HTTPError, URLError, TimeoutError) as exc:
            asym_path = download_mmcif(entry.pdb_id, mmcif_dir)
            return asym_path, "asymmetric_unit", f"assembly_download_failed: {exc}"

    if assembly_path.exists():
        return assembly_path, f"biological_assembly_{assembly_id}", ""

    asym_path = mmcif_path(mmcif_dir, entry.pdb_id)
    if asym_path.exists():
        return asym_path, "asymmetric_unit", "assembly_file_missing"

    raise FileNotFoundError(
        f"Missing {assembly_path} and {asym_path}; rerun with --download to fetch structures."
    )


def parse_context_for_state(
    entry: StateManifestEntry,
    *,
    assembly_dir: Path,
    mmcif_dir: Path,
    assembly_id: int,
    download: bool,
) -> ParsedContext:
    source_path, assembly_label, fallback_reason = resolve_structure_path(
        entry,
        assembly_dir=assembly_dir,
        mmcif_dir=mmcif_dir,
        assembly_id=assembly_id,
        download=download,
    )
    residues, by_chain = parse_model_residues(source_path)
    try:
        target_chain_id, target_records, warnings = resolve_target_segment(
            by_chain,
            entry.chain_id,
            entry.processed_sequence,
        )
    except ValueError as exc:
        if not context_label_is_assembly(assembly_label):
            raise
        fallback_message = f"assembly_target_not_found: {exc}"
        if download:
            source_path = download_mmcif(entry.pdb_id, mmcif_dir)
        else:
            source_path = mmcif_path(mmcif_dir, entry.pdb_id)
            if not source_path.exists():
                raise
        assembly_label = "asymmetric_unit"
        residues, by_chain = parse_model_residues(source_path)
        target_chain_id, target_records, warnings = resolve_target_segment(
            by_chain,
            entry.chain_id,
            entry.processed_sequence,
        )
        warnings.append(fallback_message)
    if fallback_reason:
        warnings.append(fallback_reason)
    marked_residues = mark_target_residues(residues, target_records)
    target_ids = {record.node_id for record in target_records}
    marked_targets = tuple(record for record in marked_residues if record.node_id in target_ids)
    return ParsedContext(
        pdb_id=entry.pdb_id,
        source_path=source_path,
        assembly_label=assembly_label,
        target_chain_id_requested=entry.chain_id,
        target_chain_id_in_structure=target_chain_id,
        residues=marked_residues,
        target_residues=marked_targets,
        warnings=tuple(warnings),
    )


def context_label_is_assembly(label: str) -> bool:
    return label.startswith("biological_assembly_")


def stack_atom_table(residues: tuple[ResidueRecord, ...]) -> dict[str, object]:
    coords: list[np.ndarray] = []
    residue_indices: list[int] = []
    chain_ids: list[str] = []
    kinds: list[str] = []
    residue_names: list[str] = []
    residue_numbers: list[int] = []
    aas: list[str] = []
    elements: list[str] = []
    node_ids: list[str] = []
    is_target: list[bool] = []

    for residue_index, residue in enumerate(residues):
        for atom in residue.atoms:
            coords.append(atom.coord)
            residue_indices.append(residue_index)
            chain_ids.append(residue.chain_id)
            kinds.append(residue.kind)
            residue_names.append(residue.residue_name)
            residue_numbers.append(-1 if residue.residue_number is None else residue.residue_number)
            aas.append(residue.aa)
            elements.append(atom.element)
            node_ids.append(residue.node_id)
            is_target.append(residue.is_target_residue)

    return {
        "coords": np.asarray(coords, dtype=np.float32),
        "residue_indices": np.asarray(residue_indices, dtype=np.int32),
        "chain_ids": np.asarray(chain_ids),
        "kinds": np.asarray(kinds),
        "residue_names": np.asarray(residue_names),
        "residue_numbers": np.asarray(residue_numbers, dtype=np.int32),
        "aas": np.asarray(aas),
        "elements": np.asarray(elements),
        "node_ids": np.asarray(node_ids),
        "is_target": np.asarray(is_target, dtype=bool),
    }


def min_distance(coords_a: np.ndarray, coords_b: np.ndarray) -> float:
    if len(coords_a) == 0 or len(coords_b) == 0:
        return math.inf
    deltas = coords_a[:, None, :] - coords_b[None, :, :]
    return float(np.min(np.linalg.norm(deltas, axis=-1)))


def unique_join(values: list[str] | np.ndarray) -> str:
    clean = sorted({str(value) for value in values if str(value)})
    return ";".join(clean)


def assembly_class(
    *,
    nearby_protein_chains: set[str],
    nearby_nucleic_chains: set[str],
    nearby_ligands: set[str],
    nearby_ions: set[str],
) -> str:
    if nearby_nucleic_chains:
        return "protein_nucleic_acid_complex"
    if nearby_protein_chains and (nearby_ligands or nearby_ions):
        return "oligomeric_ligand_or_ion_complex"
    if nearby_protein_chains:
        return "oligomeric"
    if nearby_ligands or nearby_ions:
        return "monomeric_ligand_or_ion_complex"
    return "monomeric"


def compute_context_features(
    entry: StateManifestEntry,
    context: ParsedContext,
    geometry: dict[str, np.ndarray],
    *,
    radii: tuple[float, ...],
    contact_radius: float,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    atoms = stack_atom_table(context.residues)
    coords = atoms["coords"]
    residue_indices = atoms["residue_indices"]
    chain_ids = atoms["chain_ids"]
    kinds = atoms["kinds"]
    residue_names = atoms["residue_names"]
    aas = atoms["aas"]
    elements = atoms["elements"]
    node_ids = atoms["node_ids"]
    is_target_atom = atoms["is_target"]

    context_rows: list[dict[str, object]] = []
    all_context_chain_hits: set[str] = set()
    all_ligand_hits: set[str] = set()
    all_ion_hits: set[str] = set()
    all_nucleic_hits: set[str] = set()
    assembly_protein_chains = {
        residue.chain_id
        for residue in context.residues
        if residue.kind == "protein" and residue.chain_id != context.target_chain_id_in_structure
    }
    assembly_nucleic_chains = {
        residue.chain_id
        for residue in context.residues
        if residue.kind == "nucleic_acid"
    }
    assembly_ligands = {
        residue.residue_name
        for residue in context.residues
        if residue.kind == "ligand"
    }
    assembly_ions = {
        residue.residue_name
        for residue in context.residues
        if residue.kind == "ion"
    }

    torsion_angles = geometry["torsion_angles"]
    torsion_mask = geometry["torsion_mask"]

    for residue in context.target_residues:
        residue_index = int(residue.target_residue_index or 0)
        own_atom_mask = np.asarray(node_ids == residue.node_id)
        target_coords = coords[own_atom_mask]
        other_mask = ~own_atom_mask
        context_mask = other_mask & ~is_target_atom
        nonself_mask = other_mask

        distances_to_atoms = np.full((len(coords),), np.inf, dtype=np.float32)
        if len(target_coords) and len(coords):
            deltas = target_coords[:, None, :] - coords[None, :, :]
            distances_to_atoms = np.min(np.linalg.norm(deltas, axis=-1), axis=0)

        row: dict[str, object] = {
            "protein_id": entry.sequence_id,
            "label": entry.label,
            "state_id": entry.state_id,
            "pdb_chain": entry.pdb_chain,
            "pdb_id": entry.pdb_id,
            "requested_chain_id": context.target_chain_id_requested,
            "assembly_chain_id": context.target_chain_id_in_structure,
            "biological_assembly_used": context.assembly_label,
            "residue_index": residue_index,
            "residue_number": residue.residue_number,
            "insertion_code": residue.insertion_code,
            "aa": residue.aa,
            "residue_name": residue.residue_name,
            "phi": "",
            "psi": "",
            "omega": "",
            "phi_valid": False,
            "psi_valid": False,
            "omega_valid": False,
        }

        angle_index = residue_index - 1
        if 0 <= angle_index < len(torsion_angles):
            for torsion_i, torsion_name in enumerate(TORSION_NAMES):
                valid = bool(torsion_mask[angle_index, torsion_i])
                row[f"{torsion_name}_valid"] = valid
                row[torsion_name] = (
                    "" if not valid else f"{float(np.degrees(torsion_angles[angle_index, torsion_i])):.3f}"
                )

        for radius in radii:
            suffix = f"{radius:g}A"
            within = distances_to_atoms <= radius
            chain_atom_mask = within & context_mask & (kinds != "water")
            other_chain_protein_mask = chain_atom_mask & (kinds == "protein")
            ligand_mask = within & context_mask & (kinds == "ligand")
            ion_mask = within & context_mask & (kinds == "ion")
            hetero_mask = ligand_mask | ion_mask
            nucleic_mask = within & context_mask & (kinds == "nucleic_acid")
            water_mask = within & context_mask & (kinds == "water")
            same_chain_flank_mask = (
                within
                & nonself_mask
                & (chain_ids == context.target_chain_id_in_structure)
                & (kinds == "protein")
            )

            residue_hit_indices = set(int(index) for index in residue_indices[chain_atom_mask])
            hydrophobic_hit_indices = set(
                int(index)
                for index in residue_indices[
                    other_chain_protein_mask
                    & np.isin(aas, list(HYDROPHOBIC_AA))
                ]
            )
            aromatic_hit_indices = set(
                int(index)
                for index in residue_indices[
                    other_chain_protein_mask
                    & np.isin(aas, list(AROMATIC_AA))
                ]
            )
            positive_hit_indices = set(
                int(index)
                for index in residue_indices[
                    other_chain_protein_mask
                    & np.isin(aas, list(POSITIVE_AA))
                ]
            )
            negative_hit_indices = set(
                int(index)
                for index in residue_indices[
                    other_chain_protein_mask
                    & np.isin(aas, list(NEGATIVE_AA))
                ]
            )

            row[f"nearby_chain_atom_count_{suffix}"] = int(np.sum(chain_atom_mask))
            row[f"nearby_chain_residue_count_{suffix}"] = len(residue_hit_indices)
            row[f"nearby_ligand_atom_count_{suffix}"] = int(np.sum(ligand_mask))
            row[f"nearby_ion_count_{suffix}"] = len(set(node_ids[ion_mask]))
            row[f"nearby_heteroatom_count_{suffix}"] = int(np.sum(hetero_mask))
            row[f"nearby_nucleic_acid_atom_count_{suffix}"] = int(np.sum(nucleic_mask))
            row[f"nearby_water_atom_count_{suffix}"] = int(np.sum(water_mask))
            row[f"nearby_same_chain_flank_atom_count_{suffix}"] = int(np.sum(same_chain_flank_mask))
            row[f"hydrophobic_neighbor_residue_count_{suffix}"] = len(hydrophobic_hit_indices)
            row[f"aromatic_neighbor_residue_count_{suffix}"] = len(aromatic_hit_indices)
            row[f"positive_neighbor_residue_count_{suffix}"] = len(positive_hit_indices)
            row[f"negative_neighbor_residue_count_{suffix}"] = len(negative_hit_indices)
            row[f"charge_environment_score_{suffix}"] = (
                len(positive_hit_indices) - len(negative_hit_indices)
            )

            if radius == contact_radius:
                chain_hits = set(str(value) for value in chain_ids[chain_atom_mask])
                ligand_hits = set(str(value) for value in node_ids[ligand_mask])
                ion_hits = set(str(value) for value in residue_names[ion_mask])
                nucleic_hits = set(str(value) for value in chain_ids[nucleic_mask])
                all_context_chain_hits.update(chain_hits)
                all_ligand_hits.update(str(value) for value in residue_names[ligand_mask])
                all_ion_hits.update(ion_hits)
                all_nucleic_hits.update(nucleic_hits)
                row["context_chain_ids_6A"] = unique_join(list(chain_hits))
                row["nearby_ligand_types_6A"] = unique_join(list(set(residue_names[ligand_mask])))
                row["nearby_ion_types_6A"] = unique_join(list(ion_hits))

        hetero_context_mask = context_mask & np.isin(kinds, ["ligand", "ion"])
        ligand_context_mask = context_mask & (kinds == "ligand")
        ion_context_mask = context_mask & (kinds == "ion")
        min_hetero = float(np.min(distances_to_atoms[hetero_context_mask])) if np.any(hetero_context_mask) else math.inf
        min_ligand = float(np.min(distances_to_atoms[ligand_context_mask])) if np.any(ligand_context_mask) else math.inf
        min_ion = float(np.min(distances_to_atoms[ion_context_mask])) if np.any(ion_context_mask) else math.inf

        hbond_target_mask = own_atom_mask & np.isin(elements, list(HBOND_ELEMENTS))
        hbond_context_mask = context_mask & np.isin(elements, list(HBOND_ELEMENTS))
        metal_target_mask = own_atom_mask & np.isin(elements, list(HBOND_ELEMENTS))
        hbond_count = 0
        metal_coordination_count = 0
        if np.any(hbond_target_mask) and np.any(hbond_context_mask):
            hbond_distances = (
                coords[hbond_target_mask][:, None, :] - coords[hbond_context_mask][None, :, :]
            )
            hbond_count = int(np.sum(np.min(np.linalg.norm(hbond_distances, axis=-1), axis=0) <= 3.5))
        if np.any(metal_target_mask) and np.any(ion_context_mask):
            metal_distances = (
                coords[metal_target_mask][:, None, :] - coords[ion_context_mask][None, :, :]
            )
            metal_coordination_count = int(
                np.sum(np.min(np.linalg.norm(metal_distances, axis=-1), axis=0) <= 3.0)
            )

        total_nonself_heavy_8a = int(np.sum((distances_to_atoms <= 8.0) & nonself_mask & (kinds != "water")))
        interface_contact_count = int(row.get("nearby_chain_atom_count_6A", 0))
        interface_residue_count = int(row.get("nearby_chain_residue_count_6A", 0))
        row["interface_contact_count"] = interface_contact_count
        row["interface_residue_count"] = interface_residue_count
        row["min_distance_to_heteroatom"] = "" if math.isinf(min_hetero) else f"{min_hetero:.3f}"
        row["min_distance_to_ligand"] = "" if math.isinf(min_ligand) else f"{min_ligand:.3f}"
        row["min_distance_to_ion"] = "" if math.isinf(min_ion) else f"{min_ion:.3f}"
        row["solvent_exposure_proxy"] = f"{1.0 / (1.0 + total_nonself_heavy_8a):.6f}"
        row["local_hydrophobicity_environment"] = int(
            row.get("hydrophobic_neighbor_residue_count_8A", 0)
        )
        row["local_charge_environment"] = int(row.get("charge_environment_score_8A", 0))
        row["hbond_opportunity_count_3p5A"] = hbond_count
        row["metal_coordination_count_3A"] = metal_coordination_count
        row["interface_flag"] = interface_contact_count > 0
        row["buried_at_interface"] = interface_contact_count > 0 and int(
            row.get("nearby_chain_atom_count_8A", 0)
        ) >= 20
        row["context_change_score"] = ""
        context_rows.append(row)

    context_chain_hits = {chain for chain in all_context_chain_hits if chain != context.target_chain_id_in_structure}
    state_summary = {
        "protein_id": entry.sequence_id,
        "label": entry.label,
        "state_id": entry.state_id,
        "pdb_chain": entry.pdb_chain,
        "pdb_id": entry.pdb_id,
        "requested_chain_id": context.target_chain_id_requested,
        "assembly_chain_id": context.target_chain_id_in_structure,
        "biological_assembly_used": context.assembly_label,
        "assembly_path": str(context.source_path),
        "length": len(context.target_residues),
        "assembly_protein_chains_present": unique_join(list(assembly_protein_chains)),
        "assembly_nucleic_acid_chains_present": unique_join(list(assembly_nucleic_chains)),
        "assembly_ligands_present": unique_join(list(assembly_ligands)),
        "assembly_ions_present": unique_join(list(assembly_ions)),
        "neighboring_chains_6A": unique_join(list(context_chain_hits)),
        "ligands_6A": unique_join(list(all_ligand_hits)),
        "ions_6A": unique_join(list(all_ion_hits)),
        "nucleic_acid_chains_6A": unique_join(list(all_nucleic_hits)),
        "interface_residue_count": sum(bool(row["interface_flag"]) for row in context_rows),
        "mean_interface_contact_count": float(
            np.mean([int(row["interface_contact_count"]) for row in context_rows])
        )
        if context_rows
        else 0.0,
        "assembly_class": assembly_class(
            nearby_protein_chains=assembly_protein_chains,
            nearby_nucleic_chains=assembly_nucleic_chains,
            nearby_ligands=assembly_ligands,
            nearby_ions=assembly_ions,
        ),
        "warnings": list(context.warnings),
    }
    return context_rows, state_summary


def graph_for_state(
    entry: StateManifestEntry,
    context: ParsedContext,
    out_path: Path,
    *,
    graph_radius: float,
) -> None:
    target_residues = list(context.target_residues)
    context_candidates = [
        residue
        for residue in context.residues
        if not residue.is_target_residue and residue.kind != "water"
    ]
    target_coords = [residue.coords for residue in target_residues]

    selected_context: list[ResidueRecord] = []
    context_min_distances: list[float] = []
    for residue in context_candidates:
        distance = min(min_distance(tcoords, residue.coords) for tcoords in target_coords)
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

    for target_i, target in enumerate(target_residues):
        for context_j, residue in enumerate(selected_context, start=len(target_residues)):
            distance = min_distance(target.coords, residue.coords)
            if distance <= graph_radius:
                edge_src.extend([target_i, context_j])
                edge_dst.extend([context_j, target_i])
                edge_distance.extend([distance, distance])
                edge_kind.extend([2, 2])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        protein_id=np.asarray(entry.sequence_id),
        state_id=np.asarray(entry.state_id),
        pdb_chain=np.asarray(entry.pdb_chain),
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


def plot_contact_map(
    entry: StateManifestEntry,
    context: ParsedContext,
    out_path: Path,
    *,
    graph_radius: float,
) -> None:
    target_residues = list(context.target_residues)
    context_nodes = [
        residue
        for residue in context.residues
        if not residue.is_target_residue and residue.kind != "water"
    ]
    selected: list[ResidueRecord] = []
    for residue in context_nodes:
        if min(min_distance(target.coords, residue.coords) for target in target_residues) <= graph_radius:
            selected.append(residue)

    if not target_residues or not selected:
        return

    matrix = np.zeros((len(target_residues), len(selected)), dtype=np.float32)
    for i, target in enumerate(target_residues):
        for j, residue in enumerate(selected):
            distance = min_distance(target.coords, residue.coords)
            matrix[i, j] = 0.0 if distance > graph_radius else graph_radius - distance

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(max(6.0, len(selected) * 0.16), 5.2), dpi=160)
    im = ax.imshow(matrix, aspect="auto", cmap="magma")
    ax.set_title(f"{entry.sequence_id} {entry.pdb_chain} context contacts")
    ax.set_xlabel("context residue / ligand node")
    ax.set_ylabel("target residue index")
    ax.set_yticks(range(0, len(target_residues), max(1, len(target_residues) // 12)))
    ax.set_yticklabels(
        [
            str(target_residues[index].target_residue_index)
            for index in range(0, len(target_residues), max(1, len(target_residues) // 12))
        ]
    )
    if len(selected) <= 60:
        ax.set_xticks(range(len(selected)))
        ax.set_xticklabels(
            [f"{res.chain_id}:{res.residue_name}{res.residue_number}" for res in selected],
            rotation=90,
            fontsize=5,
        )
    fig.colorbar(im, ax=ax, label=f"{graph_radius:g}A - min distance")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_environment_heatmap(
    entry: StateManifestEntry,
    rows: list[dict[str, object]],
    out_path: Path,
) -> None:
    if not rows:
        return
    feature_names = [
        "interface_contact_count",
        "nearby_chain_atom_count_6A",
        "nearby_ligand_atom_count_6A",
        "nearby_ion_count_6A",
        "nearby_nucleic_acid_atom_count_6A",
        "local_hydrophobicity_environment",
        "local_charge_environment",
        "hbond_opportunity_count_3p5A",
        "metal_coordination_count_3A",
    ]
    matrix = np.asarray(
        [[row_float(row.get(feature), 0.0) for row in rows] for feature in feature_names],
        dtype=np.float32,
    )
    for i in range(matrix.shape[0]):
        max_value = float(np.max(np.abs(matrix[i])))
        if max_value > 0:
            matrix[i] = matrix[i] / max_value

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8.5, 4.8), dpi=160)
    im = ax.imshow(matrix, aspect="auto", cmap="viridis", vmin=-1.0, vmax=1.0)
    ax.set_title(f"{entry.sequence_id} {entry.pdb_chain} residue environment")
    ax.set_xlabel("target residue index")
    ax.set_yticks(range(len(feature_names)))
    ax.set_yticklabels(feature_names, fontsize=7)
    step = max(1, len(rows) // 16)
    ax.set_xticks(range(0, len(rows), step))
    ax.set_xticklabels([str(rows[index]["residue_index"]) for index in range(0, len(rows), step)])
    fig.colorbar(im, ax=ax, label="row-normalized feature value")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_neighborhood_diagram(
    entry: StateManifestEntry,
    rows: list[dict[str, object]],
    out_path: Path,
) -> None:
    chain_counts: dict[str, int] = {}
    ligand_counts: dict[str, int] = {}
    ion_counts: dict[str, int] = {}
    for row in rows:
        for chain_id in str(row.get("context_chain_ids_6A", "")).split(";"):
            if chain_id:
                chain_counts[chain_id] = chain_counts.get(chain_id, 0) + 1
        for ligand in str(row.get("nearby_ligand_types_6A", "")).split(";"):
            if ligand:
                ligand_counts[ligand] = ligand_counts.get(ligand, 0) + 1
        for ion in str(row.get("nearby_ion_types_6A", "")).split(";"):
            if ion:
                ion_counts[ion] = ion_counts.get(ion, 0) + 1

    labels: list[str] = []
    values: list[int] = []
    for prefix, counts in (("chain", chain_counts), ("ligand", ligand_counts), ("ion", ion_counts)):
        for key, value in sorted(counts.items(), key=lambda item: item[1], reverse=True)[:12]:
            labels.append(f"{prefix}:{key}")
            values.append(value)
    if not labels:
        return

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.4, 4.8), dpi=160)
    ax.barh(labels[::-1], values[::-1], color="#4b7f9f")
    ax.set_title(f"{entry.sequence_id} {entry.pdb_chain} neighborhood")
    ax.set_xlabel("target residues with nearby context")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def circular_delta(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.arctan2(np.sin(b - a), np.cos(b - a))


def torsion_displacement_by_residue(geometry_a: dict[str, np.ndarray], geometry_b: dict[str, np.ndarray]) -> np.ndarray:
    angles_a = geometry_a["torsion_angles"]
    angles_b = geometry_b["torsion_angles"]
    mask = (
        geometry_a["torsion_mask"][:, 0]
        & geometry_a["torsion_mask"][:, 1]
        & geometry_b["torsion_mask"][:, 0]
        & geometry_b["torsion_mask"][:, 1]
    )
    dphi = np.degrees(circular_delta(angles_a[:, 0], angles_b[:, 0]))
    dpsi = np.degrees(circular_delta(angles_a[:, 1], angles_b[:, 1]))
    displacement = np.full((len(angles_a),), np.nan, dtype=np.float32)
    displacement[mask] = np.sqrt(dphi[mask] ** 2 + dpsi[mask] ** 2)
    return displacement


def context_change(row_a: dict[str, object], row_b: dict[str, object]) -> float:
    count_features = [
        "interface_contact_count",
        "nearby_chain_atom_count_6A",
        "nearby_chain_residue_count_6A",
        "nearby_ligand_atom_count_6A",
        "nearby_ion_count_6A",
        "nearby_nucleic_acid_atom_count_6A",
        "local_hydrophobicity_environment",
        "local_charge_environment",
        "hbond_opportunity_count_3p5A",
        "metal_coordination_count_3A",
    ]
    score = 0.0
    for feature in count_features:
        a = row_float(row_a.get(feature), 0.0)
        b = row_float(row_b.get(feature), 0.0)
        score += abs(a - b) / (max(abs(a), abs(b), 1.0))

    exp_a = row_float(row_a.get("solvent_exposure_proxy"), 0.0)
    exp_b = row_float(row_b.get("solvent_exposure_proxy"), 0.0)
    score += abs(exp_a - exp_b)

    hetero_a = row_float(row_a.get("min_distance_to_heteroatom"), 20.0)
    hetero_b = row_float(row_b.get("min_distance_to_heteroatom"), 20.0)
    score += min(abs(hetero_a - hetero_b) / 10.0, 1.0)
    return float(score)


def compare_context_states(
    protein_id: str,
    state_rows: dict[str, list[dict[str, object]]],
    state_entries: dict[str, StateManifestEntry],
    geometries: dict[str, dict[str, np.ndarray]],
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    residue_rows: list[dict[str, object]] = []
    summary_rows: list[dict[str, object]] = []

    for state_a, state_b in itertools.combinations(sorted(state_rows), 2):
        rows_a = state_rows[state_a]
        rows_b = state_rows[state_b]
        if len(rows_a) != len(rows_b):
            continue
        displacement = torsion_displacement_by_residue(geometries[state_a], geometries[state_b])
        context_scores: list[float] = []
        interface_gain = 0
        interface_loss = 0
        ligand_gain = 0
        ligand_loss = 0
        high_torsion_interface_count = 0
        high_torsion_count = 0

        for index, (row_a, row_b) in enumerate(zip(rows_a, rows_b)):
            score = context_change(row_a, row_b)
            context_scores.append(score)
            contact_a = row_float(row_a.get("interface_contact_count"), 0.0)
            contact_b = row_float(row_b.get("interface_contact_count"), 0.0)
            ligand_a = row_float(row_a.get("nearby_ligand_atom_count_6A"), 0.0)
            ligand_b = row_float(row_b.get("nearby_ligand_atom_count_6A"), 0.0)
            if contact_a == 0 and contact_b > 0:
                interface_gain += 1
            if contact_a > 0 and contact_b == 0:
                interface_loss += 1
            if ligand_a == 0 and ligand_b > 0:
                ligand_gain += 1
            if ligand_a > 0 and ligand_b == 0:
                ligand_loss += 1
            torsion_value = float(displacement[index]) if index < len(displacement) else math.nan
            high_torsion = not math.isnan(torsion_value) and torsion_value >= 60.0
            if high_torsion:
                high_torsion_count += 1
                if bool(row_a.get("interface_flag")) or bool(row_b.get("interface_flag")):
                    high_torsion_interface_count += 1

            residue_rows.append(
                {
                    "protein_id": protein_id,
                    "state_a": state_entries[state_a].pdb_chain,
                    "state_b": state_entries[state_b].pdb_chain,
                    "residue_index": row_a["residue_index"],
                    "aa": row_a["aa"],
                    "torsion_displacement_deg": "" if math.isnan(torsion_value) else f"{torsion_value:.3f}",
                    "context_change_score": f"{score:.6f}",
                    "interface_contact_delta": contact_b - contact_a,
                    "ligand_atom_delta_6A": ligand_b - ligand_a,
                    "ion_count_delta_6A": row_float(row_b.get("nearby_ion_count_6A"), 0.0)
                    - row_float(row_a.get("nearby_ion_count_6A"), 0.0),
                    "solvent_exposure_delta": row_float(row_b.get("solvent_exposure_proxy"), 0.0)
                    - row_float(row_a.get("solvent_exposure_proxy"), 0.0),
                    "interface_in_state_a": bool(row_a.get("interface_flag")),
                    "interface_in_state_b": bool(row_b.get("interface_flag")),
                    "context_changed_flag": score >= 1.5,
                    "high_torsion_interface_flag": high_torsion
                    and (bool(row_a.get("interface_flag")) or bool(row_b.get("interface_flag"))),
                }
            )

        scores = np.asarray(context_scores, dtype=np.float32)
        top_indices = np.argsort(scores)[-10:][::-1] if len(scores) else []
        top_residues = ";".join(
            f"{rows_a[index]['aa']}{rows_a[index]['residue_index']}:{scores[index]:.2f}"
            for index in top_indices
        )
        high_torsion_interface_fraction = (
            high_torsion_interface_count / high_torsion_count if high_torsion_count else 0.0
        )
        summary_rows.append(
            {
                "protein_id": protein_id,
                "state_a": state_entries[state_a].pdb_chain,
                "state_b": state_entries[state_b].pdb_chain,
                "length": len(rows_a),
                "mean_context_change_score": float(np.mean(scores)) if len(scores) else 0.0,
                "max_context_change_score": float(np.max(scores)) if len(scores) else 0.0,
                "interface_gain_residue_count": interface_gain,
                "interface_loss_residue_count": interface_loss,
                "ligand_gain_residue_count": ligand_gain,
                "ligand_loss_residue_count": ligand_loss,
                "high_torsion_residue_count": high_torsion_count,
                "high_torsion_interface_fraction": high_torsion_interface_fraction,
                "context_dependence_score": float(np.mean(scores)) * (1.0 + high_torsion_interface_fraction)
                if len(scores)
                else 0.0,
                "top_context_changed_residues": top_residues,
            }
        )
    return residue_rows, summary_rows


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")


def load_geometry(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as data:
        return {
            "torsion_angles": np.asarray(data["torsion_angles"]),
            "torsion_mask": np.asarray(data["torsion_mask"]),
        }


def plot_state_comparison(
    protein_id: str,
    comparison_rows: list[dict[str, object]],
    out_path: Path,
) -> None:
    rows = [row for row in comparison_rows if row["protein_id"] == protein_id]
    if not rows:
        return
    residue_indices = [int(row["residue_index"]) for row in rows]
    context_scores = [row_float(row["context_change_score"], 0.0) for row in rows]
    torsion = [row_float(row["torsion_displacement_deg"], math.nan) for row in rows]
    interface_delta = [row_float(row["interface_contact_delta"], 0.0) for row in rows]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax1 = plt.subplots(figsize=(8.5, 4.8), dpi=160)
    ax1.plot(residue_indices, context_scores, color="#355f8d", lw=1.8, label="context change")
    ax1.bar(residue_indices, interface_delta, color="#d89540", alpha=0.35, label="interface contact delta")
    ax1.set_xlabel("target residue index")
    ax1.set_ylabel("context change / contact delta")
    ax2 = ax1.twinx()
    ax2.plot(residue_indices, torsion, color="#a63d40", lw=1.3, alpha=0.8, label="torsion displacement")
    ax2.set_ylabel("torsion displacement (deg)")
    ax1.set_title(f"{protein_id} context vs torsion change")
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, frameon=False, fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build biological-assembly context features for fold-switcher benchmark states."
    )
    parser.add_argument(
        "--fold-switcher-dir",
        type=Path,
        default=Path("data/fold_switchers"),
        help="Output directory from the fold-switcher benchmark pipeline.",
    )
    parser.add_argument(
        "--state-manifest",
        type=Path,
        default=None,
        help="Explicit state_manifest.jsonl path. Defaults to <fold-switcher-dir>/manifest/state_manifest.jsonl.",
    )
    parser.add_argument("--out-dir", type=Path, default=Path("data/fold_switcher_context"))
    parser.add_argument("--mmcif-dir", type=Path, default=Path("data/mmcif"))
    parser.add_argument("--assembly-dir", type=Path, default=Path("data/assemblies"))
    parser.add_argument("--download", action="store_true", help="Download missing assembly/asymmetric files.")
    parser.add_argument("--assembly-id", type=int, default=1)
    parser.add_argument("--protein", action="append", default=None, help="Process selected protein ID(s).")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--radii", nargs="+", type=float, default=list(DEFAULT_RADII))
    parser.add_argument("--contact-radius", type=float, default=6.0)
    parser.add_argument("--graph-radius", type=float, default=8.0)
    parser.add_argument("--no-plots", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    manifest_path = args.state_manifest or args.fold_switcher_dir / "manifest" / "state_manifest.jsonl"
    entries = load_state_manifest(manifest_path)
    if args.protein:
        wanted = {protein.lower() for protein in args.protein}
        entries = [entry for entry in entries if entry.sequence_id.lower() in wanted]

    grouped: dict[str, list[StateManifestEntry]] = {}
    for entry in entries:
        grouped.setdefault(entry.sequence_id, []).append(entry)
    protein_ids = sorted(grouped)
    if args.limit is not None:
        protein_ids = protein_ids[: args.limit]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.assembly_dir.mkdir(parents=True, exist_ok=True)
    args.mmcif_dir.mkdir(parents=True, exist_ok=True)

    context_manifest_rows: list[dict[str, object]] = []
    residue_feature_rows: list[dict[str, object]] = []
    comparison_rows: list[dict[str, object]] = []
    summary_rows: list[dict[str, object]] = []
    run_rows: list[dict[str, object]] = []
    counts = {"success": 0, "failed": 0}

    for protein_index, protein_id in enumerate(protein_ids, start=1):
        state_rows_by_id: dict[str, list[dict[str, object]]] = {}
        state_entries_by_id: dict[str, StateManifestEntry] = {}
        geometries_by_id: dict[str, dict[str, np.ndarray]] = {}
        try:
            for entry in grouped[protein_id]:
                context = parse_context_for_state(
                    entry,
                    assembly_dir=args.assembly_dir,
                    mmcif_dir=args.mmcif_dir,
                    assembly_id=args.assembly_id,
                    download=args.download,
                )
                geometry_path = entry.geometry_path
                if not geometry_path.is_absolute():
                    geometry_path = Path.cwd() / geometry_path
                geometry = load_geometry(geometry_path)
                rows, state_summary = compute_context_features(
                    entry,
                    context,
                    geometry,
                    radii=tuple(args.radii),
                    contact_radius=args.contact_radius,
                )
                residue_feature_rows.extend(rows)
                context_manifest_rows.append(state_summary)
                state_rows_by_id[entry.state_id] = rows
                state_entries_by_id[entry.state_id] = entry
                geometries_by_id[entry.state_id] = geometry

                graph_for_state(
                    entry,
                    context,
                    args.out_dir / "context_graphs" / protein_id / f"{entry.pdb_chain}.npz",
                    graph_radius=args.graph_radius,
                )
                if not args.no_plots:
                    plot_contact_map(
                        entry,
                        context,
                        args.out_dir / "figures" / "contact_maps" / f"{protein_id}_{entry.pdb_chain}.png",
                        graph_radius=args.graph_radius,
                    )
                    plot_environment_heatmap(
                        entry,
                        rows,
                        args.out_dir
                        / "figures"
                        / "environment_heatmaps"
                        / f"{protein_id}_{entry.pdb_chain}.png",
                    )
                    plot_neighborhood_diagram(
                        entry,
                        rows,
                        args.out_dir
                        / "figures"
                        / "neighborhoods"
                        / f"{protein_id}_{entry.pdb_chain}.png",
                    )

            protein_comparisons, protein_summary = compare_context_states(
                protein_id,
                state_rows_by_id,
                state_entries_by_id,
                geometries_by_id,
            )
            comparison_rows.extend(protein_comparisons)
            summary_rows.extend(protein_summary)
            if not args.no_plots:
                plot_state_comparison(
                    protein_id,
                    protein_comparisons,
                    args.out_dir / "figures" / "state_comparisons" / f"{protein_id}.png",
                )

            run_rows.append(
                {
                    "protein_id": protein_id,
                    "status": "success",
                    "state_count": len(grouped[protein_id]),
                }
            )
            counts["success"] += 1
            print(f"[{protein_index}/{len(protein_ids)}] {protein_id} success")
        except Exception as exc:  # noqa: BLE001 - keep benchmark batches moving.
            run_rows.append(
                {
                    "protein_id": protein_id,
                    "status": "failed",
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                    "state_count": len(grouped[protein_id]),
                }
            )
            counts["failed"] += 1
            print(f"[{protein_index}/{len(protein_ids)}] {protein_id} failed: {exc}")

    write_csv(args.out_dir / "context_manifest.csv", context_manifest_rows)
    write_csv(args.out_dir / "residue_context_features.csv", residue_feature_rows)
    write_csv(args.out_dir / "state_context_comparisons.csv", comparison_rows)
    write_csv(args.out_dir / "summary" / "environment_dependence_summary.csv", summary_rows)
    write_jsonl(args.out_dir / "run_manifest.jsonl", run_rows)

    print(
        "Done: "
        f"{counts['success']} success, {counts['failed']} failed. "
        f"Output: {args.out_dir}"
    )
    return 0 if counts["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
