from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from protein_ensemble.preprocessing.geometry import ATOM_NAMES


AA3_TO_AA1 = {
    "ALA": "A",
    "ARG": "R",
    "ASN": "N",
    "ASP": "D",
    "CYS": "C",
    "GLN": "Q",
    "GLU": "E",
    "GLY": "G",
    "HIS": "H",
    "ILE": "I",
    "LEU": "L",
    "LYS": "K",
    "MET": "M",
    "PHE": "F",
    "PRO": "P",
    "SER": "S",
    "THR": "T",
    "TRP": "W",
    "TYR": "Y",
    "VAL": "V",
    "MSE": "M",
    "SEC": "U",
    "PYL": "O",
    "ALY": "K",
    "CME": "C",
    "CSD": "C",
    "CSO": "C",
    "CSS": "C",
    "HYP": "P",
    "KCX": "K",
    "LLP": "K",
    "MLY": "K",
    "SEP": "S",
    "TPO": "T",
    "PTR": "Y",
}


class StructureParseError(RuntimeError):
    """Raised when an mmCIF file cannot produce a clean backbone chain."""


class SequenceMismatchError(StructureParseError):
    """Raised when extracted coordinates do not match the PISCES sequence."""


@dataclass(frozen=True)
class BackboneChain:
    pdb_id: str
    chain_id: str
    sequence: str
    coords: np.ndarray
    residue_names: list[str]
    residue_numbers: list[int | None]
    insertion_codes: list[str]
    warnings: list[str]


@dataclass(frozen=True)
class _ResidueCandidate:
    aa: str
    coords: list[list[float]]
    residue_name: str
    residue_number: int | None
    insertion_code: str
    occupancy: float


def _import_gemmi():
    try:
        import gemmi  # type: ignore
    except ImportError as exc:
        raise StructureParseError(
            "gemmi is required for mmCIF parsing. Install it with "
            "`python -m pip install -r requirements.txt`."
        ) from exc
    return gemmi


def _chain_matches(chain, chain_id: str) -> bool:
    return str(chain.name) == chain_id


def _find_chain(model, chain_id: str):
    for chain in model:
        if _chain_matches(chain, chain_id):
            return chain
    names = ", ".join(str(chain.name) for chain in model)
    raise StructureParseError(f"Chain {chain_id!r} not found; available chains: {names}")


def _atom_altloc(atom) -> str:
    altloc = str(getattr(atom, "altloc", "") or "").strip()
    return "" if altloc == "\x00" else altloc


def _choose_atom(residue, atom_name: str):
    candidates = [atom for atom in residue if atom.name.strip() == atom_name]
    if not candidates:
        return None

    def sort_key(atom) -> tuple[int, float]:
        altloc = _atom_altloc(atom)
        preferred_altloc = 1 if altloc in {"", "A"} else 0
        occupancy = float(getattr(atom, "occ", 0.0) or 0.0)
        return preferred_altloc, occupancy

    return max(candidates, key=sort_key)


def _residue_key(residue) -> tuple[int | None, str]:
    return _residue_number(residue), _insertion_code(residue)


def _residue_number(residue) -> int | None:
    seqid = getattr(residue, "seqid", None)
    if seqid is None:
        return None
    return getattr(seqid, "num", None)


def _insertion_code(residue) -> str:
    seqid = getattr(residue, "seqid", None)
    if seqid is None:
        return ""
    icode = str(getattr(seqid, "icode", "") or "").strip()
    return "" if icode == "\x00" else icode


def _extract_candidate(residue) -> tuple[_ResidueCandidate | None, str | None]:
    resname = residue.name.upper().strip()
    aa = AA3_TO_AA1.get(resname)
    if aa is None:
        return None, None

    atom_coords: list[list[float]] = []
    occupancies: list[float] = []
    missing: list[str] = []
    for atom_name in ATOM_NAMES:
        atom = _choose_atom(residue, atom_name)
        if atom is None:
            missing.append(atom_name)
            continue
        atom_coords.append([float(atom.pos.x), float(atom.pos.y), float(atom.pos.z)])
        occupancies.append(float(getattr(atom, "occ", 0.0) or 0.0))

    if missing:
        warning = (
            f"Skipped residue {resname} {_residue_number(residue)}"
            f"{_insertion_code(residue)} missing {','.join(missing)}"
        )
        return None, warning

    occupancy = float(np.mean(occupancies)) if occupancies else 0.0
    return (
        _ResidueCandidate(
            aa=aa,
            coords=atom_coords,
            residue_name=resname,
            residue_number=_residue_number(residue),
            insertion_code=_insertion_code(residue),
            occupancy=occupancy,
        ),
        None,
    )


def _select_candidates(
    grouped: list[tuple[tuple[int | None, str], list[_ResidueCandidate]]],
    expected_sequence: str | None,
    warnings: list[str],
) -> list[_ResidueCandidate]:
    selected: list[_ResidueCandidate] = []
    can_align_by_position = expected_sequence is not None and len(grouped) == len(expected_sequence)

    for index, (key, candidates) in enumerate(grouped):
        if not candidates:
            continue
        pool = candidates
        if can_align_by_position:
            expected_aa = expected_sequence[index]
            matching = [candidate for candidate in candidates if candidate.aa == expected_aa]
            if matching:
                pool = matching

        choice = max(pool, key=lambda candidate: candidate.occupancy)
        selected.append(choice)

        if len(candidates) > 1:
            variants = "/".join(
                f"{candidate.residue_name}:{candidate.aa}:{candidate.occupancy:.2f}"
                for candidate in candidates
            )
            number, icode = key
            warnings.append(
                f"Residue {number}{icode} has variants {variants}; "
                f"selected {choice.residue_name}:{choice.aa}"
            )

    return selected


def extract_backbone_chain(
    cif_path: str | Path,
    pdb_id: str,
    chain_id: str,
    *,
    expected_sequence: str | None = None,
) -> BackboneChain:
    """Extract a clean N/CA/C/O backbone tensor for one chain."""

    gemmi = _import_gemmi()
    structure = gemmi.read_structure(str(cif_path))
    if len(structure) == 0:
        raise StructureParseError(f"No models found in {cif_path}")

    chain = _find_chain(structure[0], chain_id)
    grouped_by_key: dict[tuple[int | None, str], list[_ResidueCandidate]] = {}
    group_order: list[tuple[int | None, str]] = []
    warnings: list[str] = []

    for residue in chain:
        candidate, warning = _extract_candidate(residue)
        if warning is not None:
            warnings.append(warning)
        if candidate is None:
            continue

        key = _residue_key(residue)
        if key not in grouped_by_key:
            grouped_by_key[key] = []
            group_order.append(key)
        grouped_by_key[key].append(candidate)

    grouped = [(key, grouped_by_key[key]) for key in group_order]
    selected = _select_candidates(grouped, expected_sequence, warnings)

    sequence = [candidate.aa for candidate in selected]
    coords = [candidate.coords for candidate in selected]
    residue_names = [candidate.residue_name for candidate in selected]
    residue_numbers = [candidate.residue_number for candidate in selected]
    insertion_codes = [candidate.insertion_code for candidate in selected]

    observed_sequence = "".join(sequence)
    coord_array = np.asarray(coords, dtype=np.float32)

    if expected_sequence is not None:
        expected_sequence = expected_sequence.strip()
        if observed_sequence == expected_sequence:
            pass
        elif expected_sequence and expected_sequence in observed_sequence:
            start = observed_sequence.index(expected_sequence)
            end = start + len(expected_sequence)
            warnings.append(
                "Cropped extracted chain to the exact PISCES FASTA sequence "
                f"at observed residues [{start}:{end}]"
            )
            observed_sequence = observed_sequence[start:end]
            coord_array = coord_array[start:end]
            residue_names = residue_names[start:end]
            residue_numbers = residue_numbers[start:end]
            insertion_codes = insertion_codes[start:end]
        elif observed_sequence and observed_sequence in expected_sequence:
            start = expected_sequence.index(observed_sequence)
            end = start + len(observed_sequence)
            if start == 0 or end == len(expected_sequence):
                warnings.append(
                    "Accepted coordinate-complete terminal subsequence of the "
                    f"PISCES FASTA sequence at expected residues [{start}:{end}]"
                )
            else:
                raise SequenceMismatchError(
                    f"Extracted sequence for {pdb_id.upper()}{chain_id} is an "
                    "internal subsequence of the PISCES sequence, which would "
                    "introduce a chain break."
                )
        else:
            raise SequenceMismatchError(
                f"Extracted sequence for {pdb_id.upper()}{chain_id} has length "
                f"{len(observed_sequence)} and does not match PISCES length "
                f"{len(expected_sequence)}."
            )

    if coord_array.ndim != 3 or coord_array.shape[1:] != (4, 3):
        raise StructureParseError(f"No complete backbone residues found for {pdb_id.upper()}{chain_id}")

    return BackboneChain(
        pdb_id=pdb_id.upper(),
        chain_id=chain_id,
        sequence=observed_sequence,
        coords=coord_array,
        residue_names=residue_names,
        residue_numbers=residue_numbers,
        insertion_codes=insertion_codes,
        warnings=warnings,
    )
