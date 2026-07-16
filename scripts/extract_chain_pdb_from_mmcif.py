#!/usr/bin/env python3
"""Extract one protein chain from a local mmCIF mirror as a simple PDB file."""

from __future__ import annotations

import argparse
from pathlib import Path

import gemmi


def find_mmcif(mmcif_dir: Path, pdb_id: str) -> Path:
    pdb = pdb_id.lower()
    candidates = [
        mmcif_dir / pdb[1:3] / f"{pdb}.cif.gz",
        mmcif_dir / pdb[1:3] / f"{pdb}.cif",
        mmcif_dir / f"{pdb}.cif.gz",
        mmcif_dir / f"{pdb}.cif",
    ]
    for path in candidates:
        if path.exists():
            return path
    hits = list(mmcif_dir.rglob(f"{pdb}.cif*"))
    if hits:
        return hits[0]
    raise FileNotFoundError(f"Could not find mmCIF for {pdb_id} under {mmcif_dir}")


def atom_line(serial: int, atom: gemmi.Atom, residue: gemmi.Residue, chain_id: str) -> str:
    atom_name = atom.name[:4]
    if len(atom_name) < 4 and atom.element.name != "H":
        atom_name = f" {atom_name:<3}"
    seq_num = residue.seqid.num if residue.seqid.num is not None else 0
    ins_code = residue.seqid.icode if residue.seqid.icode else " "
    element = atom.element.name.strip()[:2].rjust(2)
    return (
        f"ATOM  {serial:5d} {atom_name:<4} {residue.name:>3} {chain_id[:1]:1}"
        f"{seq_num:4d}{ins_code:1}   "
        f"{atom.pos.x:8.3f}{atom.pos.y:8.3f}{atom.pos.z:8.3f}"
        f"{atom.occ:6.2f}{atom.b_iso:6.2f}          {element:>2}"
    )


def extract_chain(mmcif_dir: Path, pdb_id: str, chain_id: str, out_path: Path) -> int:
    cif_path = find_mmcif(mmcif_dir, pdb_id)
    structure = gemmi.read_structure(str(cif_path))
    structure.setup_entities()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    serial = 1
    atom_count = 0
    with out_path.open("w", encoding="utf-8") as handle:
        handle.write(f"REMARK extracted from {cif_path}\n")
        for model in structure:
            chain = model.find_chain(chain_id)
            if chain is None:
                continue
            for residue in chain:
                if residue.entity_type != gemmi.EntityType.Polymer:
                    continue
                for atom in residue:
                    if atom.element.name == "H":
                        continue
                    handle.write(atom_line(serial, atom, residue, chain_id) + "\n")
                    serial += 1
                    atom_count += 1
            break
        handle.write("TER\nEND\n")

    if atom_count == 0:
        raise ValueError(f"No protein atoms extracted for {pdb_id}_{chain_id}")
    return atom_count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mmcif-dir", type=Path, default=Path("data/mmcif"))
    parser.add_argument("--pdb-id", required=True)
    parser.add_argument("--chain-id", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    count = extract_chain(args.mmcif_dir, args.pdb_id, args.chain_id, args.out)
    print(f"Wrote {count} atoms to {args.out}")


if __name__ == "__main__":
    main()
