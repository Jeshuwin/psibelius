from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path


STANDARD_AA = set("ACDEFGHIKLMNPQRSTVWY")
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
}
METALS = {
    "ZN",
    "MG",
    "CA",
    "MN",
    "FE",
    "FE2",
    "FE3",
    "CU",
    "CU1",
    "NI",
    "CO",
    "CD",
    "NA",
    "K",
}
HALIDES = {"CL", "BR", "IOD", "F"}
WATERS = {"HOH", "WAT", "DOD", "H2O"}
NUCLEIC = {"A", "C", "G", "U", "I", "DA", "DC", "DG", "DT", "DI", "DU"}
METAL_BINDING_AA = set("CHDE")


@dataclass(frozen=True)
class ChemicalComponent:
    component_id: str
    kind: str
    base_aa: str = ""
    formal_charge: float = 0.0
    redox_state: str = ""
    can_coordinate_metal: bool = False
    is_covalent_modification: bool = False
    is_noncanonical: bool = False
    aliases: tuple[str, ...] = ()
    notes: str = ""

    def row(self) -> dict[str, object]:
        data = asdict(self)
        data["aliases"] = ";".join(self.aliases)
        return data


def default_components() -> dict[str, ChemicalComponent]:
    registry: dict[str, ChemicalComponent] = {}
    for aa3, aa1 in AA3_TO_AA1.items():
        registry[aa3] = ChemicalComponent(
            component_id=aa3,
            kind="standard_residue",
            base_aa=aa1,
            can_coordinate_metal=aa1 in METAL_BINDING_AA,
        )

    modified = [
        ChemicalComponent("MSE", "modified_residue", "M", is_noncanonical=True, aliases=("MET",), notes="Selenomethionine."),
        ChemicalComponent("SEP", "modified_residue", "S", formal_charge=-2.0, is_covalent_modification=True, is_noncanonical=True, notes="Phosphoserine."),
        ChemicalComponent("TPO", "modified_residue", "T", formal_charge=-2.0, is_covalent_modification=True, is_noncanonical=True, notes="Phosphothreonine."),
        ChemicalComponent("PTR", "modified_residue", "Y", formal_charge=-2.0, is_covalent_modification=True, is_noncanonical=True, notes="Phosphotyrosine."),
        ChemicalComponent("CSO", "modified_residue", "C", redox_state="oxidized", can_coordinate_metal=True, is_covalent_modification=True, is_noncanonical=True, aliases=("CYS-OH",), notes="Oxidized cysteine-like PDB component."),
        ChemicalComponent("CSD", "modified_residue", "C", redox_state="oxidized", can_coordinate_metal=True, is_covalent_modification=True, is_noncanonical=True, aliases=("CYS-O2",), notes="Oxidized cysteine-like PDB component."),
        ChemicalComponent("OCS", "modified_residue", "C", redox_state="oxidized", can_coordinate_metal=True, is_covalent_modification=True, is_noncanonical=True, aliases=("CYS-O3",), notes="Cysteine sulfonic-acid-like component."),
        ChemicalComponent("COS", "modified_residue", "C", redox_state="oxidized", can_coordinate_metal=True, is_covalent_modification=True, is_noncanonical=True, aliases=("oxidized_cysteine_user_label",), notes="User-facing oxidized cysteine label; verify exact CCD chemistry per structure."),
        ChemicalComponent("CSS", "modified_residue", "C", redox_state="disulfide_or_modified", can_coordinate_metal=True, is_covalent_modification=True, is_noncanonical=True, aliases=("CYS-S",), notes="Cysteine sulfur modification/disulfide-like component."),
    ]
    for component in modified:
        registry[component.component_id] = component

    for metal in METALS:
        registry[metal] = ChemicalComponent(
            component_id=metal,
            kind="metal_ion" if metal not in {"NA", "K"} else "ion",
            formal_charge=2.0 if metal not in {"NA", "K"} else 1.0,
            can_coordinate_metal=False,
            is_noncanonical=True,
        )
    for halide in HALIDES:
        registry[halide] = ChemicalComponent(
            component_id=halide,
            kind="ion",
            formal_charge=-1.0,
            is_noncanonical=True,
        )
    for water in WATERS:
        registry[water] = ChemicalComponent(component_id=water, kind="water")
    for nuc in NUCLEIC:
        registry[nuc] = ChemicalComponent(component_id=nuc, kind="nucleic_acid", is_noncanonical=True)

    registry["GSH"] = ChemicalComponent("GSH", "ligand", formal_charge=-1.0, is_noncanonical=True, notes="Glutathione.")
    registry["NAG"] = ChemicalComponent("NAG", "glycan", is_noncanonical=True, notes="N-acetylglucosamine.")
    registry["MAN"] = ChemicalComponent("MAN", "glycan", is_noncanonical=True)
    registry["BMA"] = ChemicalComponent("BMA", "glycan", is_noncanonical=True)
    registry["GOL"] = ChemicalComponent("GOL", "ligand", is_noncanonical=True)
    registry["EDO"] = ChemicalComponent("EDO", "ligand", is_noncanonical=True)
    registry["IBM"] = ChemicalComponent("IBM", "ligand", is_noncanonical=True)
    return registry


def infer_component(component_id: str) -> ChemicalComponent:
    cid = component_id.upper().strip()
    registry = default_components()
    if cid in registry:
        return registry[cid]
    if cid in AA3_TO_AA1:
        return registry[cid]
    return ChemicalComponent(
        component_id=cid or "UNK",
        kind="ligand_or_unknown",
        is_noncanonical=True,
        notes="Unknown component; consult PDB Chemical Component Dictionary before physical simulation.",
    )


def load_component_registry(path: str | Path | None = None) -> dict[str, ChemicalComponent]:
    if path is None:
        return default_components()
    path = Path(path)
    if not path.exists():
        return default_components()
    registry = default_components()
    with path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            cid = row.get("component_id", "").upper().strip()
            if not cid:
                continue
            registry[cid] = ChemicalComponent(
                component_id=cid,
                kind=row.get("kind", "ligand_or_unknown"),
                base_aa=row.get("base_aa", ""),
                formal_charge=float(row.get("formal_charge") or 0.0),
                redox_state=row.get("redox_state", ""),
                can_coordinate_metal=str(row.get("can_coordinate_metal", "")).lower() == "true",
                is_covalent_modification=str(row.get("is_covalent_modification", "")).lower() == "true",
                is_noncanonical=str(row.get("is_noncanonical", "")).lower() == "true",
                aliases=tuple(filter(None, row.get("aliases", "").split(";"))),
                notes=row.get("notes", ""),
            )
    return registry


def write_registry(out_dir: str | Path) -> tuple[Path, Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    registry = default_components()
    csv_path = out_dir / "chemical_component_registry.csv"
    json_path = out_dir / "chemical_component_registry.json"
    rows = [component.row() for component in sorted(registry.values(), key=lambda item: item.component_id)]
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    json_path.write_text(json.dumps(rows, indent=2, sort_keys=True), encoding="utf-8")
    return csv_path, json_path


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Write the Psibelius starter chemical component registry.")
    parser.add_argument("--out-dir", type=Path, default=Path("data/chemistry"))
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    csv_path, json_path = write_registry(args.out_dir)
    print(f"Wrote {csv_path} and {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
