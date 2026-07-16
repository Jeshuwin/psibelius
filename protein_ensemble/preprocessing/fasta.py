from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class PiscesRecord:
    """One sequence entry from a PISCES FASTA file."""

    pdb_chain: str
    pdb_id: str
    chain_id: str
    sequence: str
    declared_length: int | None
    method: str | None
    resolution: float | None
    r_factor: float | None
    free_r_factor: float | None
    description: str
    raw_header: str


def split_pisces_chain(pdb_chain: str) -> tuple[str, str]:
    """Split a PISCES PDBchain token into PDB ID and chain ID.

    PISCES writes entries like ``5D8VA`` and can also emit multi-character
    mmCIF chain IDs such as ``7AF2AAA``. The first four characters are always
    the PDB accession; the remaining suffix is the chain identifier.
    """

    token = pdb_chain.strip()
    if len(token) < 5:
        raise ValueError(f"Expected a PDBchain token of length >= 5, got {token!r}")
    return token[:4].upper(), token[4:]


def parse_float(value: str | None) -> float | None:
    if value is None or value.upper() == "NA":
        return None
    return float(value)


def parse_int(value: str | None) -> int | None:
    if value is None or value.upper() == "NA":
        return None
    return int(value)


def parse_pisces_header(header: str, sequence: str) -> PiscesRecord:
    """Parse the metadata fields from a PISCES FASTA header."""

    clean = header[1:] if header.startswith(">") else header
    parts = clean.split(maxsplit=8)
    if not parts:
        raise ValueError("Empty FASTA header")

    pdb_chain = parts[0]
    pdb_id, chain_id = split_pisces_chain(pdb_chain)

    declared_length = parse_int(parts[2]) if len(parts) > 2 else None
    method = parts[3] if len(parts) > 3 else None
    resolution = parse_float(parts[4]) if len(parts) > 4 else None
    r_factor = parse_float(parts[5]) if len(parts) > 5 else None
    free_r_factor = parse_float(parts[6]) if len(parts) > 6 else None
    description = parts[8] if len(parts) > 8 else ""

    return PiscesRecord(
        pdb_chain=pdb_chain,
        pdb_id=pdb_id,
        chain_id=chain_id,
        sequence=sequence,
        declared_length=declared_length,
        method=method,
        resolution=resolution,
        r_factor=r_factor,
        free_r_factor=free_r_factor,
        description=description,
        raw_header=clean,
    )


def read_pisces_fasta(path: str | Path) -> list[PiscesRecord]:
    """Read a PISCES FASTA file into typed records."""

    records: list[PiscesRecord] = []
    header: str | None = None
    seq_lines: list[str] = []

    with Path(path).open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if header is not None:
                    sequence = "".join(seq_lines)
                    records.append(parse_pisces_header(header, sequence))
                header = line
                seq_lines = []
            else:
                seq_lines.append(line)

    if header is not None:
        sequence = "".join(seq_lines)
        records.append(parse_pisces_header(header, sequence))

    return records

