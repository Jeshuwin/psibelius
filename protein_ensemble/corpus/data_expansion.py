from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import re
import shlex
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path


DEFAULT_PDB_MMCIF_DIR = Path("data/pdb/mmcif")
DEFAULT_PDB_INDEX_DIR = Path("data/pdb/index")
DEFAULT_PDB_ANNOTATION_DIR = Path("data/pdb/annotations")
DEFAULT_EXPERIMENTAL_ATLAS_V2 = Path("data/psibelius_experimental_atlas_v2")
DEFAULT_CONTEXT_TRANSITION_ATLAS = Path("data/psibelius_context_transition_atlas")
DEFAULT_SWITCHING_ATLAS_V2 = Path("data/psibelius_switching_atlas_v2")
DEFAULT_MASTER_ATLAS = Path("data/psibelius_master_atlas")
DEFAULT_EXISTING_EXPERIMENTAL_ATLAS = Path("data/psibelius_experimental_atlas")
DEFAULT_EXISTING_SWITCHING_ATLAS = Path("data/psibelius_switching_atlas")
DEFAULT_MORPHEUS_DIR = Path("data/morpheus")
DEFAULT_APO2MOL_DIR = Path("data/apo2mol")
DEFAULT_SABDAB_DIR = Path("data/sabdab")
DEFAULT_PDB_CACHE_DIR = Path("data/pdbe_cache")
DEFAULT_LEGACY_MMCIF_DIR = Path("data/mmcif")
DEFAULT_LEGACY_ASSEMBLY_DIR = Path("data/assemblies")
PDB_RSYNC_SOURCE = "rsync.rcsb.org::ftp_data/structures/divided/mmCIF/"
PDBe_ENDPOINTS = {
    "summary": "pdb/entry/summary",
    "experiment": "pdb/entry/experiment",
    "molecules": "pdb/entry/molecules",
    "ligands": "pdb/entry/ligand_monomers",
    "residues": "pdb/entry/residue_listing",
    "uniprot": "mappings/uniprot",
    "pfam": "mappings/pfam",
    "cath": "mappings/cath",
    "scop": "mappings/scop",
}

ATLAS_CONTEXTS = (
    "default_cellular",
    "intracellular",
    "extracellular",
    "acidic_endosomal",
    "lysosomal",
    "membrane_like",
    "human_body_serum",
    "antigen_free",
    "antigen_bound",
    "tumor_like_extracellular",
    "thermophile_like",
    "halophile_like",
    "acidophile_like",
    "deep_sea_like",
)
DEFAULT_TRAINING_CONTEXTS = (
    "default_cellular",
    "extracellular",
    "acidic_endosomal",
    "lysosomal",
    "antigen_bound",
    "tumor_like_extracellular",
    "thermophile_like",
    "halophile_like",
    "acidophile_like",
    "deep_sea_like",
)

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
}
STANDARD_AA3 = {
    "ALA",
    "ARG",
    "ASN",
    "ASP",
    "CYS",
    "GLN",
    "GLU",
    "GLY",
    "HIS",
    "ILE",
    "LEU",
    "LYS",
    "MET",
    "PHE",
    "PRO",
    "SER",
    "THR",
    "TRP",
    "TYR",
    "VAL",
}
METAL_IONS = {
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
}
WATER_NAMES = {"HOH", "WAT", "DOD", "H2O"}

TRANSITION_CONTEXTS = {
    "apo_holo": ("default_cellular", "ligand_bound"),
    "metal": ("default_cellular", "metal_bound"),
    "antibody": ("antigen_free", "antigen_bound"),
    "assembly": ("monomeric", "oligomeric_or_complexed"),
}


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


def row_float(value: object, default: float = 0.0) -> float:
    if value is None or value == "":
        return default
    try:
        parsed = float(str(value))
    except ValueError:
        return default
    return default if math.isnan(parsed) else parsed


def stable_hash(value: str) -> int:
    return int(hashlib.sha1(str(value).encode("utf-8")).hexdigest()[:12], 16)


def unique_join(values: list[object] | tuple[object, ...] | set[object]) -> str:
    output: list[str] = []
    seen: set[str] = set()
    for value in values:
        token = str(value).strip()
        if token and token not in seen:
            seen.add(token)
            output.append(token)
    return ";".join(output)


def clean_sequence(value: object) -> str:
    return "".join(ch for ch in str(value or "").upper() if ch.isalpha())


def safe_id(value: object) -> str:
    clean = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value or "").strip())
    return clean.strip("_") or "query"


def _boolish(value: object) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def _split_tokens(value: object) -> list[str]:
    tokens: list[str] = []
    for token in re.split(r"[;,|\s]+", str(value or "")):
        clean = token.strip().upper()
        if clean and clean not in {".", "?", "NONE", "NA", "N/A"}:
            tokens.append(clean)
    return tokens


def _first_value(row: dict[str, str], names: tuple[str, ...]) -> str:
    lowered = {key.lower().strip(): value for key, value in row.items()}
    for name in names:
        value = lowered.get(name.lower())
        if value not in {None, ""}:
            return str(value).strip()
    return ""


def _read_delimited(path: Path) -> list[dict[str, str]]:
    if not path.exists() or path.stat().st_size == 0:
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        sample = handle.read(4096)
        handle.seek(0)
        try:
            dialect = csv.Sniffer().sniff(sample, delimiters=",\t")
            delimiter = dialect.delimiter
        except csv.Error:
            suffix = path.suffix.lower()
            delimiter = "\t" if suffix in {".tsv", ".tab"} or "\t" in sample else ","
        return list(csv.DictReader(handle, delimiter=delimiter))


def _optional_tables(directory: Path) -> list[Path]:
    if not directory.exists():
        return []
    return sorted(
        path
        for path in directory.rglob("*")
        if path.is_file() and path.suffix.lower() in {".csv", ".tsv", ".tab", ".txt"}
    )


def _pdb_ids_from_text(value: object) -> list[str]:
    ids = []
    for match in re.findall(r"\b[0-9][A-Za-z0-9]{3}\b", str(value or "")):
        ids.append(match.upper())
    return ids


def _sequence_hash(sequence: str) -> str:
    return f"seq_{stable_hash(sequence) % 10**12:012d}"


def pdb_rsync_command(destination: Path = DEFAULT_PDB_MMCIF_DIR) -> str:
    return (
        "rsync -rlpt -v -z --partial --timeout=180 --port=33444 "
        f"{PDB_RSYNC_SOURCE} {destination.as_posix().rstrip('/')}/"
    )


def write_pdb_mirror_plan(out_dir: Path = DEFAULT_PDB_INDEX_DIR, *, mmcif_dir: Path = DEFAULT_PDB_MMCIF_DIR) -> dict[str, object]:
    out_dir.mkdir(parents=True, exist_ok=True)
    command = pdb_rsync_command(mmcif_dir)
    (out_dir / "download_full_pdb_mmcif.sh").write_text(f"#!/usr/bin/env bash\nset -euo pipefail\n{command}\n", encoding="utf-8")
    (out_dir / "download_full_pdb_mmcif.txt").write_text(command + "\n", encoding="utf-8")
    manifest = {
        "source": PDB_RSYNC_SOURCE,
        "destination": str(mmcif_dir),
        "command": command,
        "canonical_coordinate_format": "mmCIF",
        "notes": [
            "This plan writes the full-archive rsync command but does not execute it.",
            "Run from WSL, Linux, macOS, or any shell with rsync available.",
            "Use downstream filters to build Core, Expanded, and Context atlas views.",
            "The default command omits --delete for safety; add it only after verifying the destination path.",
        ],
    }
    (out_dir / "pdb_mirror_plan.json").write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    return manifest


def pdb_id_from_mmcif_filename(path: Path) -> str:
    name = path.name.lower()
    if name.endswith(".cif.gz"):
        return name[: -len(".cif.gz")]
    if name.endswith(".cif"):
        return name[: -len(".cif")]
    return path.stem.lower()


def iter_mmcif_files(mmcif_dir: Path, *, limit: int = 0, offset: int = 0) -> list[Path]:
    if not mmcif_dir.exists():
        return []
    gzip_files = sorted(
        path
        for path in mmcif_dir.rglob("*.cif.gz")
        if "~" not in path.relative_to(mmcif_dir).parts
    )
    seen = {pdb_id_from_mmcif_filename(path) for path in gzip_files}
    flat_files = sorted(
        path
        for path in mmcif_dir.rglob("*.cif")
        if "~" not in path.relative_to(mmcif_dir).parts and pdb_id_from_mmcif_filename(path) not in seen
    )
    files = gzip_files + flat_files
    if offset > 0:
        files = files[offset:]
    return files[:limit] if limit and limit > 0 else files


def _cif_block(path: Path):
    try:
        import gemmi  # type: ignore
    except ImportError:
        return None
    try:
        return gemmi.cif.read_file(str(path)).sole_block()
    except Exception:
        return None


def _open_cif_text(path: Path):
    if path.name.lower().endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8", errors="replace")
    return path.open("r", encoding="utf-8", errors="replace")


def _cif_text_value(path: Path, tag: str) -> str:
    try:
        with _open_cif_text(path) as handle:
            for line in handle:
                stripped = line.strip()
                if not stripped.startswith(tag):
                    continue
                value = stripped[len(tag) :].strip()
                return value.strip("'\"") if value not in {"", ".", "?"} else ""
    except OSError:
        return ""
    return ""


def _cif_value(block, tag: str) -> str:
    if block is None:
        return ""
    try:
        value = block.find_value(tag)
    except Exception:
        return ""
    if value is None:
        return ""
    return str(value).strip().strip("'\"")


def _count_assembly_ids(block, path: Path | None = None) -> int:
    if block is None:
        if path is None:
            return 0
        return 1 if _cif_text_value(path, "_pdbx_struct_assembly.id") else 0
    try:
        values = [str(value).strip() for value in block.find_values("_pdbx_struct_assembly.id")]
    except Exception:
        values = []
    return len({value for value in values if value and value not in {".", "?"}})


def _structure_counts_text(path: Path) -> dict[str, object]:
    chain_ids: set[str] = set()
    polymer_chains: set[str] = set()
    ligands: set[str] = set()
    ions: set[str] = set()
    modified: set[str] = set()
    water_count = 0
    in_atom_loop = False
    atom_tags: list[str] = []
    tag_index: dict[str, int] = {}
    try:
        with _open_cif_text(path) as handle:
            for raw_line in handle:
                line = raw_line.strip()
                if not line or line == "#":
                    if in_atom_loop and atom_tags:
                        break
                    continue
                if line == "loop_":
                    if in_atom_loop and atom_tags:
                        break
                    in_atom_loop = False
                    atom_tags = []
                    tag_index = {}
                    continue
                if line.startswith("_atom_site."):
                    in_atom_loop = True
                    atom_tags.append(line.split()[0])
                    tag_index = {tag: index for index, tag in enumerate(atom_tags)}
                    continue
                if not in_atom_loop or not atom_tags:
                    continue
                if line.startswith("_") or line == "loop_":
                    break
                try:
                    fields = shlex.split(line, posix=False)
                except ValueError:
                    fields = line.split()
                if len(fields) < len(atom_tags):
                    continue

                def field(tag: str, fallback: str = "") -> str:
                    index = tag_index.get(tag)
                    if index is None or index >= len(fields):
                        return fallback
                    return fields[index].strip("'\"")

                group = field("_atom_site.group_PDB").upper()
                comp = (field("_atom_site.label_comp_id") or field("_atom_site.auth_comp_id")).upper()
                chain = field("_atom_site.auth_asym_id") or field("_atom_site.label_asym_id")
                if chain:
                    chain_ids.add(chain)
                if group == "ATOM":
                    if comp in STANDARD_AA3 or comp in AA3_TO_AA1:
                        polymer_chains.add(chain)
                        if comp in AA3_TO_AA1 and comp not in STANDARD_AA3:
                            modified.add(comp)
                elif group == "HETATM":
                    if comp in WATER_NAMES:
                        water_count += 1
                    elif comp in METAL_IONS:
                        ions.add(comp)
                    elif comp in AA3_TO_AA1 and comp not in STANDARD_AA3:
                        modified.add(comp)
                    elif comp and comp not in STANDARD_AA3:
                        ligands.add(comp)
    except OSError:
        pass
    return {
        "chain_ids": unique_join(sorted(chain_ids)),
        "polymer_count": len({chain for chain in polymer_chains if chain}),
        "ligands": unique_join(sorted(ligands)),
        "ions": unique_join(sorted(ions)),
        "modified_residues": unique_join(sorted(modified)),
        "water_count": water_count,
    }


def _structure_counts(path: Path) -> dict[str, object]:
    try:
        import gemmi  # type: ignore
    except ImportError:
        return _structure_counts_text(path)
    try:
        structure = gemmi.read_structure(str(path))
    except Exception:
        return {
            "chain_ids": "",
            "polymer_count": 0,
            "ligands": "",
            "ions": "",
            "modified_residues": "",
            "water_count": 0,
        }
    if len(structure) == 0:
        return {
            "chain_ids": "",
            "polymer_count": 0,
            "ligands": "",
            "ions": "",
            "modified_residues": "",
            "water_count": 0,
        }
    chain_ids: set[str] = set()
    polymer_chains: set[str] = set()
    ligands: set[str] = set()
    ions: set[str] = set()
    modified: set[str] = set()
    water_count = 0
    for chain in structure[0]:
        chain_id = str(chain.name)
        chain_ids.add(chain_id)
        for residue in chain:
            residue_name = str(residue.name).upper().strip()
            entity_type = str(getattr(residue, "entity_type", "")).lower()
            if "polymer" in entity_type and (residue_name in AA3_TO_AA1 or residue_name in STANDARD_AA3):
                polymer_chains.add(chain_id)
                if residue_name not in STANDARD_AA3:
                    modified.add(residue_name)
            elif residue_name in WATER_NAMES:
                water_count += 1
            elif residue_name in METAL_IONS:
                ions.add(residue_name)
            elif residue_name and residue_name not in STANDARD_AA3:
                ligands.add(residue_name)
    return {
        "chain_ids": unique_join(sorted(chain_ids)),
        "polymer_count": len(polymer_chains),
        "ligands": unique_join(sorted(ligands)),
        "ions": unique_join(sorted(ions)),
        "modified_residues": unique_join(sorted(modified)),
        "water_count": water_count,
    }


def index_mmcif_file(path: Path) -> dict[str, object]:
    block = _cif_block(path)
    pdb_id = _cif_value(block, "_entry.id") or _cif_text_value(path, "_entry.id") or pdb_id_from_mmcif_filename(path)
    resolution = row_float(_cif_value(block, "_refine.ls_d_res_high") or _cif_text_value(path, "_refine.ls_d_res_high"), default=math.nan)
    counts = _structure_counts(path)
    return {
        "pdb_id": str(pdb_id).upper(),
        "mmcif_path": str(path),
        "experimental_method": _cif_value(block, "_exptl.method") or _cif_text_value(path, "_exptl.method"),
        "resolution": "" if math.isnan(resolution) else f"{resolution:.3f}",
        "release_date": _cif_value(block, "_pdbx_database_status.recvd_initial_deposition_date")
        or _cif_text_value(path, "_pdbx_database_status.recvd_initial_deposition_date"),
        "chain_ids": counts["chain_ids"],
        "polymer_count": counts["polymer_count"],
        "ligands": counts["ligands"],
        "modified_residues": counts["modified_residues"],
        "ions": counts["ions"],
        "water_count": counts["water_count"],
        "assembly_count": _count_assembly_ids(block, path),
        "coordinate_format": "mmCIF",
    }


def build_pdb_metadata_index(
    *,
    mmcif_dir: Path = DEFAULT_PDB_MMCIF_DIR,
    out_dir: Path = DEFAULT_PDB_INDEX_DIR,
    limit: int = 0,
    offset: int = 0,
    append: bool = False,
    progress_every: int = 0,
) -> dict[str, object]:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []
    failures: list[dict[str, object]] = []
    files = iter_mmcif_files(mmcif_dir, limit=limit, offset=offset)
    if progress_every > 0:
        print(
            f"[{datetime.now().isoformat(timespec='seconds')}] indexing {len(files)} mmCIF files "
            f"from offset {offset}",
            flush=True,
        )
    for index, path in enumerate(files, start=1):
        try:
            rows.append(index_mmcif_file(path))
        except Exception as exc:  # noqa: BLE001 - archive indexing should continue.
            failures.append({"mmcif_path": str(path), "reason": type(exc).__name__, "error": str(exc)})
        if progress_every > 0 and (index % progress_every == 0 or index == len(files)):
            print(
                f"[{datetime.now().isoformat(timespec='seconds')}] indexed {index}/{len(files)} "
                f"files for offset {offset}",
                flush=True,
            )
    if append:
        existing_rows = read_csv(out_dir / "pdb_metadata_index.csv")
        merged: dict[str, dict[str, object]] = {str(row.get("pdb_id", "")): dict(row) for row in existing_rows if row.get("pdb_id")}
        for row in rows:
            merged[str(row.get("pdb_id", ""))] = row
        rows = sorted(merged.values(), key=lambda row: str(row.get("pdb_id", "")))
        failures = read_csv(out_dir / "pdb_index_failures.csv") + failures
    write_csv(out_dir / "pdb_metadata_index.csv", rows)
    write_csv(out_dir / "pdb_index_failures.csv", failures)
    metadata = {
        "mmcif_dir": str(mmcif_dir),
        "indexed_entry_count": len(rows),
        "failure_count": len(failures),
        "limit": limit,
        "offset": offset,
        "append": append,
        "progress_every": progress_every,
        "outputs": {
            "metadata_index": str(out_dir / "pdb_metadata_index.csv"),
            "failures": str(out_dir / "pdb_index_failures.csv"),
        },
    }
    (out_dir / "index_run_metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")
    return metadata


def _load_cached_pdbe_bundle(pdb_id: str, cache_dir: Path) -> dict[str, object]:
    pdb_id = pdb_id.lower()
    bundle: dict[str, object] = {}
    for key in PDBe_ENDPOINTS:
        path = cache_dir / pdb_id / f"{key}.json"
        bundle[key] = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    validation_path = cache_dir / pdb_id / "validation_residuewise_outliers.json"
    bundle["validation"] = json.loads(validation_path.read_text(encoding="utf-8")) if validation_path.exists() else None
    return bundle


def build_pdbe_annotation_tables(
    *,
    pdb_ids: list[str],
    out_dir: Path = DEFAULT_PDB_ANNOTATION_DIR,
    cache_dir: Path = DEFAULT_PDB_CACHE_DIR,
    fetch_missing: bool = False,
    include_residues: bool = True,
    limit: int = 0,
) -> dict[str, object]:
    from protein_ensemble.corpus.pdbe_experimental import (
        build_residue_annotations,
        fetch_pdbe_bundle,
        parse_domain_mappings,
        parse_entry_metadata,
        parse_ligands,
        parse_protein_chains,
        parse_uniprot_mappings,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    selected_ids = [pdb_id.lower() for pdb_id in pdb_ids]
    if limit and limit > 0:
        selected_ids = selected_ids[:limit]
    entry_rows: list[dict[str, object]] = []
    chain_rows: list[dict[str, object]] = []
    uniprot_rows: list[dict[str, object]] = []
    domain_rows: list[dict[str, object]] = []
    ligand_rows: list[dict[str, object]] = []
    residue_rows: list[dict[str, object]] = []
    failure_rows: list[dict[str, object]] = []
    for pdb_id in selected_ids:
        try:
            bundle = fetch_pdbe_bundle(pdb_id, cache_dir) if fetch_missing else _load_cached_pdbe_bundle(pdb_id, cache_dir)
            if not any(bundle.values()):
                failure_rows.append({"pdb_id": pdb_id.upper(), "reason": "missing_pdbe_cache_rerun_with_fetch_missing"})
                continue
            entry_rows.append(parse_entry_metadata(bundle, pdb_id))
            chain_rows.extend(parse_protein_chains(bundle, pdb_id))
            uniprot_rows.extend(parse_uniprot_mappings(bundle, pdb_id))
            domain_rows.extend({**row, "pdb_id": pdb_id.upper()} for row in parse_domain_mappings(bundle, pdb_id))
            ligand_rows.extend({**row, "pdb_id": pdb_id.upper()} for row in parse_ligands(bundle, pdb_id))
            if include_residues:
                residue_rows.extend(build_residue_annotations(pdb_id=pdb_id, bundle=bundle))
        except Exception as exc:  # noqa: BLE001 - annotation batches should continue.
            failure_rows.append({"pdb_id": pdb_id.upper(), "reason": type(exc).__name__, "error": str(exc)})
    write_csv(out_dir / "entry_annotations.csv", entry_rows)
    write_csv(out_dir / "chain_annotations.csv", chain_rows)
    write_csv(out_dir / "uniprot_mappings.csv", uniprot_rows)
    write_csv(out_dir / "domain_mappings.csv", domain_rows)
    write_csv(out_dir / "ligand_annotations.csv", ligand_rows)
    write_csv(out_dir / "residue_annotations.csv", residue_rows)
    write_csv(out_dir / "annotation_failures.csv", failure_rows)
    metadata = {
        "requested_pdb_count": len(selected_ids),
        "entry_annotation_count": len(entry_rows),
        "chain_annotation_count": len(chain_rows),
        "residue_annotation_count": len(residue_rows),
        "failure_count": len(failure_rows),
        "fetch_missing": fetch_missing,
    }
    (out_dir / "annotation_run_metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")
    return metadata


def _atlas_view_source(experimental_atlas_dir: Path, index_dir: Path) -> tuple[list[dict[str, str]], str]:
    manifest = experimental_atlas_dir / "corpus_manifest.csv"
    if manifest.exists() and manifest.stat().st_size > 0:
        return read_csv(manifest), "experimental_atlas_manifest"
    index = index_dir / "pdb_metadata_index.csv"
    return read_csv(index), "pdb_metadata_index"


def _atlas_row_resolution(row: dict[str, str]) -> float:
    return row_float(row.get("resolution") or row.get("resolution_high"), default=math.nan)


def _is_core_row(row: dict[str, str], source: str) -> bool:
    resolution = _atlas_row_resolution(row)
    if math.isnan(resolution) or resolution > 2.0:
        return False
    method = str(row.get("experimental_method", "")).lower()
    if method and "x-ray" not in method:
        return False
    if source == "experimental_atlas_manifest":
        length = row_float(row.get("sequence_length"))
        warnings = str(row.get("warnings", "")).lower()
        return (
            _boolish(row.get("representative_selected"))
            and 40 <= length <= 1000
            and row_float(row.get("validation_outlier_fraction")) < 0.08
            and "break" not in warnings
            and "missing" not in warnings
        )
    return row_float(row.get("polymer_count")) > 0


def _is_expanded_row(row: dict[str, str], source: str) -> bool:
    resolution = _atlas_row_resolution(row)
    if not math.isnan(resolution) and resolution > 3.0:
        return False
    if source == "experimental_atlas_manifest":
        return _boolish(row.get("representative_selected")) and row_float(row.get("sequence_length")) >= 40
    return row_float(row.get("polymer_count")) > 0


def _is_context_row(row: dict[str, str], source: str) -> bool:
    ligand_count = row_float(row.get("source_ligand_count") or len(_split_tokens(row.get("ligands"))))
    ion_count = row_float(row.get("source_ion_count") or len(_split_tokens(row.get("ions"))))
    water_count = row_float(row.get("source_water_count") or row.get("water_count"))
    interface_count = row_float(row.get("interface_residue_count"))
    assembly_count = row_float(row.get("assembly_chain_count") or row.get("assembly_count"))
    return ligand_count > 0 or ion_count > 0 or water_count > 0 or interface_count > 0 or assembly_count > 1


def create_pdb_filtered_views(
    *,
    out_dir: Path = DEFAULT_PDB_INDEX_DIR,
    experimental_atlas_dir: Path = DEFAULT_EXISTING_EXPERIMENTAL_ATLAS,
    index_dir: Path = DEFAULT_PDB_INDEX_DIR,
) -> dict[str, object]:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, source = _atlas_view_source(experimental_atlas_dir, index_dir)
    core = [row for row in rows if _is_core_row(row, source)]
    expanded = [row for row in rows if _is_expanded_row(row, source)]
    context = [row for row in rows if _is_context_row(row, source)]
    write_csv(out_dir / "core_atlas_view.csv", core)
    write_csv(out_dir / "expanded_atlas_view.csv", expanded)
    write_csv(out_dir / "context_atlas_view.csv", context)
    metadata = {
        "source": source,
        "input_row_count": len(rows),
        "core_view_count": len(core),
        "expanded_view_count": len(expanded),
        "context_view_count": len(context),
        "filters": {
            "core": "resolution<=2.0, X-ray when available, representative clean chains, no break/missing warnings",
            "expanded": "resolution<=3.0 and representative chains when chain-level atlas is available",
            "context": "keeps ligands, ions, waters, interfaces, or assemblies even when redundant",
        },
    }
    (out_dir / "filtered_view_metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")
    return metadata


def build_tier1_experimental_structural_atlas(
    *,
    mmcif_dir: Path = DEFAULT_PDB_MMCIF_DIR,
    index_dir: Path = DEFAULT_PDB_INDEX_DIR,
    annotation_dir: Path = DEFAULT_PDB_ANNOTATION_DIR,
    atlas_out_dir: Path = DEFAULT_EXPERIMENTAL_ATLAS_V2,
    legacy_atlas_dir: Path = DEFAULT_EXISTING_EXPERIMENTAL_ATLAS,
    cache_dir: Path = DEFAULT_PDB_CACHE_DIR,
    assembly_dir: Path = DEFAULT_LEGACY_ASSEMBLY_DIR,
    index_limit: int = 100,
    index_offset: int = 0,
    append_index: bool = False,
    progress_every: int = 0,
    annotate_pdbe: bool = False,
    annotation_limit: int = 25,
    build_geometry: bool = False,
    download: bool = False,
    query_rcsb: bool = False,
    rcsb_limit: int = 0,
    dry_run: bool = False,
) -> dict[str, object]:
    mirror = write_pdb_mirror_plan(index_dir, mmcif_dir=mmcif_dir)
    index_metadata = build_pdb_metadata_index(
        mmcif_dir=mmcif_dir,
        out_dir=index_dir,
        limit=index_limit,
        offset=index_offset,
        append=append_index,
        progress_every=progress_every,
    )
    view_metadata = create_pdb_filtered_views(out_dir=index_dir, experimental_atlas_dir=legacy_atlas_dir, index_dir=index_dir)
    pdb_ids = [row.get("pdb_id", "") for row in read_csv(index_dir / "pdb_metadata_index.csv") if row.get("pdb_id")]
    annotation_metadata: dict[str, object] = {"annotation_requested": False}
    if annotate_pdbe:
        annotation_metadata = build_pdbe_annotation_tables(
            pdb_ids=pdb_ids,
            out_dir=annotation_dir,
            cache_dir=cache_dir,
            fetch_missing=True,
            limit=annotation_limit,
        )
    geometry_metadata: dict[str, object] = {"geometry_build_requested": False}
    if build_geometry and not dry_run:
        from protein_ensemble.corpus.experimental_atlas import build_experimental_atlas

        geometry_metadata = build_experimental_atlas(
            out_dir=atlas_out_dir,
            cache_dir=cache_dir,
            mmcif_dir=mmcif_dir if mmcif_dir.exists() else DEFAULT_LEGACY_MMCIF_DIR,
            assembly_dir=assembly_dir,
            seed_sets=("starter", "hard"),
            query_rcsb=query_rcsb,
            rcsb_limit=rcsb_limit,
            download=download,
            max_resolution=3.0,
            identity_threshold=0.40,
            context_ids=ATLAS_CONTEXTS,
        )
    else:
        atlas_out_dir.mkdir(parents=True, exist_ok=True)
        (atlas_out_dir / "run_metadata.json").write_text(
            json.dumps(
                {
                    "geometry_build_requested": build_geometry,
                    "dry_run": dry_run,
                    "note": "Pass --build-geometry to generate PEG geometry records for data/psibelius_experimental_atlas_v2.",
                },
                indent=2,
                sort_keys=True,
            ),
            encoding="utf-8",
        )
    metadata = {
        "tier": "Tier 1 - Experimental Structural Atlas",
        "mirror_plan": mirror,
        "index": index_metadata,
        "views": view_metadata,
        "annotations": annotation_metadata,
        "geometry": geometry_metadata,
    }
    (index_dir / "tier1_run_metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")
    return metadata


def _group_key(row: dict[str, str]) -> str:
    accession = str(row.get("uniprot_accession", "")).strip()
    if accession:
        return f"uniprot:{accession}"
    sequence = clean_sequence(row.get("sequence", ""))
    if sequence:
        return _sequence_hash(sequence)
    return f"pdb:{row.get('pdb_id', '')}:{row.get('chain_id', '')}"


def _has_ligand(row: dict[str, str]) -> bool:
    return row_float(row.get("source_ligand_count")) > 0 or bool(_split_tokens(row.get("source_ligand_types")))


def _metals_for_row(row: dict[str, str]) -> list[str]:
    return [token for token in _split_tokens(row.get("source_ion_types")) if token in METAL_IONS]


def _chain_count(row: dict[str, str]) -> int:
    return int(row_float(row.get("assembly_chain_count") or row.get("source_chain_count"), default=0.0))


def _best_rows_by_quality(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    return sorted(
        rows,
        key=lambda row: (
            _boolish(row.get("representative_selected")),
            -row_float(row.get("validation_outlier_fraction")),
            -(_atlas_row_resolution(row) if not math.isnan(_atlas_row_resolution(row)) else 9.0),
            row.get("chain_key", ""),
        ),
        reverse=True,
    )


def _transition_row(
    *,
    source: str,
    transition_type: str,
    state_a: dict[str, str],
    state_b: dict[str, str],
    context_a: str,
    context_b: str,
    driver: str,
) -> dict[str, object]:
    sequence = clean_sequence(state_a.get("sequence", "")) or clean_sequence(state_b.get("sequence", ""))
    protein_id = state_a.get("uniprot_accession") or state_b.get("uniprot_accession") or state_a.get("chain_key") or state_b.get("chain_key", "")
    transition_id = f"{transition_type}_{safe_id(protein_id)}_{safe_id(state_a.get('chain_key') or state_a.get('pdb_id', 'A'))}_{safe_id(state_b.get('chain_key') or state_b.get('pdb_id', 'B'))}"
    return {
        "transition_id": transition_id,
        "source": source,
        "transition_type": transition_type,
        "protein_id": protein_id,
        "uniprot_accession": state_a.get("uniprot_accession") or state_b.get("uniprot_accession", ""),
        "sequence": sequence,
        "sequence_length": len(sequence),
        "state_a": state_a.get("chain_key") or state_a.get("pdb_id", ""),
        "state_b": state_b.get("chain_key") or state_b.get("pdb_id", ""),
        "pdb_a": state_a.get("pdb_id", ""),
        "pdb_b": state_b.get("pdb_id", ""),
        "chain_a": state_a.get("chain_id", ""),
        "chain_b": state_b.get("chain_id", ""),
        "context_a": context_a,
        "context_b": context_b,
        "context_driver": driver,
        "ligands_a": state_a.get("source_ligand_types", ""),
        "ligands_b": state_b.get("source_ligand_types", ""),
        "ions_a": state_a.get("source_ion_types", ""),
        "ions_b": state_b.get("source_ion_types", ""),
        "assembly_chain_count_a": _chain_count(state_a),
        "assembly_chain_count_b": _chain_count(state_b),
        "interface_residue_count_a": state_a.get("interface_residue_count", ""),
        "interface_residue_count_b": state_b.get("interface_residue_count", ""),
        "occupancy_evidence": f"{transition_type}_experimental_pair",
    }


def mine_context_transitions_from_atlas(atlas_rows: list[dict[str, str]], *, per_group_limit: int = 3) -> list[dict[str, object]]:
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in atlas_rows:
        if clean_sequence(row.get("sequence", "")):
            grouped[_group_key(row)].append(row)
    transitions: list[dict[str, object]] = []
    for key, rows in grouped.items():
        if len(rows) < 2:
            continue
        ordered = _best_rows_by_quality(rows)
        apo = [row for row in ordered if not _has_ligand(row)]
        holo = [row for row in ordered if _has_ligand(row)]
        for left in apo[:per_group_limit]:
            for right in holo[:per_group_limit]:
                transitions.append(
                    _transition_row(
                        source="psibelius_experimental_atlas",
                        transition_type="apo_holo",
                        state_a=left,
                        state_b=right,
                        context_a="apo_or_unliganded",
                        context_b="holo_or_ligand_bound",
                        driver=right.get("source_ligand_types", "ligand"),
                    )
                )
                break
        metal_bound = [row for row in ordered if _metals_for_row(row)]
        metal_free = [row for row in ordered if not _metals_for_row(row)]
        for left in metal_free[:per_group_limit]:
            for right in metal_bound[:per_group_limit]:
                metals = unique_join(_metals_for_row(right))
                transitions.append(
                    _transition_row(
                        source="psibelius_experimental_atlas",
                        transition_type="metal",
                        state_a=left,
                        state_b=right,
                        context_a="metal_free",
                        context_b="metal_bound",
                        driver=metals or "metal",
                    )
                )
                break
        monomer = [row for row in ordered if _chain_count(row) <= 1]
        complexed = [row for row in ordered if _chain_count(row) > 1]
        for left in monomer[:per_group_limit]:
            for right in complexed[:per_group_limit]:
                transitions.append(
                    _transition_row(
                        source="psibelius_experimental_atlas",
                        transition_type="assembly",
                        state_a=left,
                        state_b=right,
                        context_a="monomeric",
                        context_b="oligomeric_or_complexed",
                        driver=f"assembly_chain_count:{_chain_count(right)}",
                    )
                )
                break
    deduped: dict[str, dict[str, object]] = {}
    for row in transitions:
        deduped.setdefault(str(row["transition_id"]), row)
    return sorted(deduped.values(), key=lambda row: str(row["transition_id"]))


def ingest_apo2mol_tables(apo2mol_dir: Path = DEFAULT_APO2MOL_DIR, *, limit: int = 0) -> list[dict[str, object]]:
    transitions: list[dict[str, object]] = []
    for path in _optional_tables(apo2mol_dir):
        for row in _read_delimited(path):
            apo = _first_value(row, ("apo_pdb", "apo_pdb_id", "apo_structure", "apo", "apo_id"))
            holo = _first_value(row, ("holo_pdb", "holo_pdb_id", "holo_structure", "holo", "holo_id"))
            apo_chain = _first_value(row, ("apo_chain", "apo_chain_id", "apo_asym_id"))
            holo_chain = _first_value(row, ("holo_chain", "holo_chain_id", "holo_asym_id"))
            if not apo or not holo:
                ids = _pdb_ids_from_text(" ".join(str(value) for value in row.values()))
                if len(ids) >= 2:
                    apo, holo = ids[0], ids[1]
            if not apo or not holo:
                continue
            ligand = _first_value(row, ("ligand", "ligand_id", "ligand_name", "chem_comp_id", "ccd_id"))
            sequence = clean_sequence(_first_value(row, ("sequence", "protein_sequence", "seq")))
            protein_id = _first_value(row, ("uniprot", "uniprot_accession", "protein_id", "target"))
            transitions.append(
                {
                    "transition_id": f"apo2mol_{safe_id(protein_id or apo)}_{safe_id(apo)}_{safe_id(holo)}",
                    "source": f"apo2mol:{path.name}",
                    "transition_type": "apo_holo",
                    "protein_id": protein_id or f"{apo}->{holo}",
                    "uniprot_accession": protein_id if re.match(r"^[A-Z0-9]{6,10}$", protein_id or "") else "",
                    "sequence": sequence,
                    "sequence_length": len(sequence),
                    "state_a": apo,
                    "state_b": holo,
                    "pdb_a": apo[:4].upper(),
                    "pdb_b": holo[:4].upper(),
                    "chain_a": apo_chain,
                    "chain_b": holo_chain,
                    "context_a": "apo_or_unliganded",
                    "context_b": "holo_or_ligand_bound",
                    "context_driver": ligand or "ligand",
                    "ligands_a": "",
                    "ligands_b": ligand,
                    "ions_a": "",
                    "ions_b": "",
                    "occupancy_evidence": "apo2mol_experimental_apo_holo_pair",
                }
            )
            if limit and len(transitions) >= limit:
                return transitions
    return transitions


def ingest_sabdab_tables(sabdab_dir: Path = DEFAULT_SABDAB_DIR, *, limit: int = 0) -> list[dict[str, object]]:
    grouped: dict[str, dict[str, list[dict[str, str]]]] = defaultdict(lambda: {"free": [], "bound": []})
    for path in _optional_tables(sabdab_dir):
        for row in _read_delimited(path):
            pdb = _first_value(row, ("pdb", "pdb_id", "structure", "pdb_code"))
            if not pdb:
                ids = _pdb_ids_from_text(" ".join(str(value) for value in row.values()))
                pdb = ids[0] if ids else ""
            if not pdb:
                continue
            heavy = _first_value(row, ("hchain", "heavy_chain", "heavy", "Hchain"))
            light = _first_value(row, ("lchain", "light_chain", "light", "Lchain"))
            antigen = _first_value(row, ("antigen_chain", "antigen_chains", "antigen", "antigen_name", "antigen_type"))
            heavy_seq = clean_sequence(_first_value(row, ("heavy_sequence", "vh_sequence", "hsequence")))
            light_seq = clean_sequence(_first_value(row, ("light_sequence", "vl_sequence", "lsequence")))
            key = heavy_seq + "|" + light_seq if heavy_seq or light_seq else f"{heavy}|{light}|{_first_value(row, ('species', 'antibody_name', 'name'))}"
            state = "bound" if antigen else "free"
            row = {**row, "_source_path": path.name, "_pdb": pdb, "_heavy": heavy, "_light": light, "_antigen": antigen, "_sequence": heavy_seq + light_seq}
            grouped[key][state].append(row)
    transitions: list[dict[str, object]] = []
    for key, states in grouped.items():
        if not states["free"] or not states["bound"]:
            continue
        free = states["free"][0]
        bound = states["bound"][0]
        sequence = clean_sequence(free.get("_sequence", "")) or clean_sequence(bound.get("_sequence", ""))
        transitions.append(
            {
                "transition_id": f"sabdab_{safe_id(key)}_{safe_id(free.get('_pdb', 'free'))}_{safe_id(bound.get('_pdb', 'bound'))}",
                "source": f"sabdab:{bound.get('_source_path', '')}",
                "transition_type": "antibody",
                "protein_id": key,
                "uniprot_accession": "",
                "sequence": sequence,
                "sequence_length": len(sequence),
                "state_a": free.get("_pdb", ""),
                "state_b": bound.get("_pdb", ""),
                "pdb_a": str(free.get("_pdb", ""))[:4].upper(),
                "pdb_b": str(bound.get("_pdb", ""))[:4].upper(),
                "chain_a": unique_join([free.get("_heavy", ""), free.get("_light", "")]),
                "chain_b": unique_join([bound.get("_heavy", ""), bound.get("_light", "")]),
                "context_a": "antigen_free",
                "context_b": "antigen_bound",
                "context_driver": bound.get("_antigen", "antigen"),
                "ligands_a": "",
                "ligands_b": "",
                "ions_a": "",
                "ions_b": "",
                "occupancy_evidence": "sabdab_antigen_free_bound_pair",
            }
        )
        if limit and len(transitions) >= limit:
            return transitions
    return transitions


def transition_training_examples(transitions: list[dict[str, object]]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for transition in transitions:
        transition_type = str(transition.get("transition_type", "context"))
        driver = str(transition.get("context_driver", "context"))
        base_shift = {
            "apo_holo": 0.18,
            "metal": 0.16,
            "antibody": 0.14,
            "assembly": 0.20,
        }.get(transition_type, 0.10)
        basins = {
            "A": (0.72, max(0.30, 0.72 - base_shift)),
            "B": (0.18, 0.18 + base_shift),
            "C": (0.06, 0.08),
            "D": (0.03, 0.04),
            "E": (0.01, 0.02 if transition_type != "metal" else 0.01 + base_shift * 0.8),
        }
        total_a = sum(value[0] for value in basins.values()) or 1.0
        total_b = sum(value[1] for value in basins.values()) or 1.0
        for basin_id, (occ_a, occ_b) in basins.items():
            rows.append(
                {
                    "transition_id": transition.get("transition_id", ""),
                    "source": transition.get("source", ""),
                    "source_supervision": "context_transition_pseudo_label",
                    "transition_type": transition_type,
                    "protein_id": transition.get("protein_id", ""),
                    "sequence": transition.get("sequence", ""),
                    "context_a": transition.get("context_a", ""),
                    "context_b": transition.get("context_b", ""),
                    "context_driver": driver,
                    "basin_id": basin_id,
                    "target_occupancy_a": occ_a / total_a,
                    "target_occupancy_b": occ_b / total_b,
                    "delta_occupancy": occ_b / total_b - occ_a / total_a,
                    "occupancy_evidence": transition.get("occupancy_evidence", ""),
                }
            )
    return rows


def build_context_transition_atlas(
    *,
    out_dir: Path = DEFAULT_CONTEXT_TRANSITION_ATLAS,
    experimental_atlas_dir: Path = DEFAULT_EXISTING_EXPERIMENTAL_ATLAS,
    apo2mol_dir: Path = DEFAULT_APO2MOL_DIR,
    sabdab_dir: Path = DEFAULT_SABDAB_DIR,
    limit: int = 0,
) -> dict[str, object]:
    out_dir.mkdir(parents=True, exist_ok=True)
    atlas_rows = read_csv(experimental_atlas_dir / "corpus_manifest.csv")
    mined = mine_context_transitions_from_atlas(atlas_rows)
    apo2mol = ingest_apo2mol_tables(apo2mol_dir, limit=limit)
    sabdab = ingest_sabdab_tables(sabdab_dir, limit=limit)
    transitions = mined + apo2mol + sabdab
    if limit and limit > 0:
        transitions = transitions[:limit]
    by_type: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in transitions:
        by_type[str(row.get("transition_type", ""))].append(row)
    write_csv(out_dir / "transition_records.csv", transitions)
    write_csv(out_dir / "apo_holo_pairs.csv", by_type.get("apo_holo", []))
    write_csv(out_dir / "metal_transition_pairs.csv", by_type.get("metal", []))
    write_csv(out_dir / "assembly_transition_pairs.csv", by_type.get("assembly", []))
    write_csv(out_dir / "antibody_transition_pairs.csv", by_type.get("antibody", []))
    training = transition_training_examples(transitions)
    write_csv(out_dir / "transition_training_examples.csv", training)
    source_manifest = [
        {
            "source": "Apo2Mol",
            "local_dir": str(apo2mol_dir),
            "row_count": len(apo2mol),
            "source_url": "https://huggingface.co/datasets/AIDD-LiLab/Apo2Mol_Dataset",
            "status": "available" if apo2mol else "local_tables_not_found",
        },
        {
            "source": "SAbDab",
            "local_dir": str(sabdab_dir),
            "row_count": len(sabdab),
            "source_url": "https://opig.stats.ox.ac.uk/webapps/sabdab-sabpred/sabdab",
            "status": "available" if sabdab else "local_tables_not_found",
        },
        {
            "source": "PDBe experimental atlas mining",
            "local_dir": str(experimental_atlas_dir),
            "row_count": len(mined),
            "source_url": "https://www.ebi.ac.uk/pdbe/api/v2/doc/",
            "status": "available" if mined else "no_pairs_found",
        },
    ]
    write_csv(out_dir / "source_manifest.csv", source_manifest)
    metadata = {
        "tier": "Tier 2 - Context Transition Atlas",
        "transition_count": len(transitions),
        "training_example_count": len(training),
        "type_counts": dict(Counter(str(row.get("transition_type", "")) for row in transitions)),
        "outputs": {
            "transition_records": str(out_dir / "transition_records.csv"),
            "transition_training_examples": str(out_dir / "transition_training_examples.csv"),
        },
    }
    (out_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")
    return metadata


def nmr_ensemble_rows(experimental_atlas_dir: Path = DEFAULT_EXISTING_EXPERIMENTAL_ATLAS, *, limit: int = 0) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for row in read_csv(experimental_atlas_dir / "corpus_manifest.csv"):
        method = f"{row.get('experimental_method', '')} {row.get('experimental_method_class', '')}".lower()
        altlocs = row_float(row.get("backbone_altloc_atom_count"))
        if "nmr" not in method and altlocs <= 0:
            continue
        sequence = clean_sequence(row.get("sequence", ""))
        if not sequence:
            continue
        state_kind = "nmr_ensemble" if "nmr" in method else "alternate_conformer"
        rows.append(
            {
                "atlas_id": f"{state_kind}_{safe_id(row.get('chain_key', ''))}",
                "source": "psibelius_experimental_atlas_nmr_altloc",
                "source_reference": str(experimental_atlas_dir / "corpus_manifest.csv"),
                "label": "context_sensitive",
                "subclass": state_kind,
                "confidence": "experimental_ensemble_evidence",
                "protein_id": row.get("chain_key", ""),
                "sequence": sequence,
                "sequence_length": len(sequence),
                "state_a": row.get("pdb_id", ""),
                "state_b": f"{row.get('pdb_id', '')}:ensemble_or_altloc",
                "state_pair": f"{row.get('pdb_id', '')};{row.get('pdb_id', '')}:ensemble_or_altloc",
                "context": row.get("context_scope", ""),
                "assembly": row.get("assembly_class", ""),
                "ligands": row.get("source_ligand_types", ""),
                "ions": row.get("source_ion_types", ""),
                "waters": row.get("source_water_count", ""),
                "interfaces": row.get("interface_residue_count", ""),
                "occupancy_evidence": state_kind,
                "switching_region": "",
                "switchability_score": "",
                "context_sensitivity_index": "",
                "sequence_status": "available",
            }
        )
        if limit and len(rows) >= limit:
            break
    return rows


def ingest_metamorphic_tables(directory: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for path in _optional_tables(directory):
        for row in _read_delimited(path):
            sequence = clean_sequence(_first_value(row, ("sequence", "seq", "protein_sequence")))
            protein_id = _first_value(row, ("protein_id", "name", "protein", "entry", "uniprot_accession"))
            if not protein_id and not sequence:
                continue
            label = _first_value(row, ("label", "class", "classification")) or "positive"
            rows.append(
                {
                    "atlas_id": f"metamorphic_{safe_id(protein_id or _sequence_hash(sequence))}",
                    "source": f"local_metamorphic:{path.name}",
                    "source_reference": str(path),
                    "label": label.lower(),
                    "subclass": _first_value(row, ("subclass", "type", "category")) or "metamorphic_or_alternative_state",
                    "confidence": "curated_local_table",
                    "protein_id": protein_id,
                    "sequence": sequence,
                    "sequence_length": len(sequence),
                    "state_a": _first_value(row, ("state_a", "pdb_a", "pdb_id_a", "state_1")),
                    "state_b": _first_value(row, ("state_b", "pdb_b", "pdb_id_b", "state_2")),
                    "state_pair": _first_value(row, ("state_pair", "states")),
                    "context": _first_value(row, ("context", "condition", "environment")),
                    "assembly": _first_value(row, ("assembly", "biological_assembly")),
                    "ligands": _first_value(row, ("ligands", "ligand", "chem_comp_id")),
                    "ions": _first_value(row, ("ions", "metals", "metal")),
                    "waters": _first_value(row, ("waters", "water")),
                    "interfaces": _first_value(row, ("interfaces", "interface")),
                    "occupancy_evidence": _first_value(row, ("occupancy_evidence", "evidence", "reference")),
                    "switching_region": _first_value(row, ("switching_region", "region", "residues")),
                    "switchability_score": _first_value(row, ("switchability_score", "score")),
                    "context_sensitivity_index": _first_value(row, ("context_sensitivity_index", "csi")),
                    "sequence_status": "available" if sequence else "missing_sequence",
                }
            )
    return rows


def build_switching_atlas_v2(
    *,
    out_dir: Path = DEFAULT_SWITCHING_ATLAS_V2,
    existing_switching_dir: Path = DEFAULT_EXISTING_SWITCHING_ATLAS,
    experimental_atlas_dir: Path = DEFAULT_EXISTING_EXPERIMENTAL_ATLAS,
    metamorphic_dir: Path = DEFAULT_MORPHEUS_DIR,
    limit: int = 0,
) -> dict[str, object]:
    from protein_ensemble.corpus.switching_atlas import build_training_examples as build_switching_training_examples

    out_dir.mkdir(parents=True, exist_ok=True)
    base_rows = read_csv(existing_switching_dir / "switching_atlas_manifest.csv")
    additions = nmr_ensemble_rows(experimental_atlas_dir, limit=limit) + ingest_metamorphic_tables(metamorphic_dir)
    combined: dict[str, dict[str, object]] = {}
    for row in base_rows + additions:
        key = str(row.get("atlas_id") or row.get("protein_id") or row.get("state_pair"))
        if key:
            combined.setdefault(key, dict(row))
    rows = sorted(combined.values(), key=lambda row: str(row.get("atlas_id", "")))
    if limit and limit > 0:
        rows = rows[:limit]
    transitions = [
        {
            "atlas_id": row.get("atlas_id", ""),
            "protein_id": row.get("protein_id", ""),
            "label": row.get("label", ""),
            "subclass": row.get("subclass", ""),
            "state_a": row.get("state_a", ""),
            "state_b": row.get("state_b", ""),
            "context": row.get("context", ""),
            "occupancy_evidence": row.get("occupancy_evidence", ""),
            "switching_region": row.get("switching_region", ""),
        }
        for row in rows
        if row.get("state_a") or row.get("state_b")
    ]
    training = build_switching_training_examples(rows, DEFAULT_TRAINING_CONTEXTS)
    write_csv(out_dir / "switching_atlas_manifest.csv", rows)
    write_csv(out_dir / "state_transition_table.csv", transitions)
    write_csv(out_dir / "switching_atlas_training_examples.csv", training)
    write_csv(out_dir / "source_summary.csv", [{"source": key, "row_count": value} for key, value in Counter(str(row.get("source", "")) for row in rows).items()])
    metadata = {
        "tier": "Tier 3 - Switching / Metamorphic Atlas",
        "atlas_row_count": len(rows),
        "added_nmr_altloc_row_count": len([row for row in additions if str(row.get("source", "")).startswith("psibelius_experimental_atlas")]),
        "added_local_metamorphic_row_count": len([row for row in additions if str(row.get("source", "")).startswith("local_metamorphic")]),
        "training_example_count": len(training),
    }
    (out_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")
    return metadata


def _master_rows_from_tier1(atlas_dir: Path) -> list[dict[str, object]]:
    rows = read_csv(atlas_dir / "corpus_manifest.csv")
    if not rows:
        rows = read_csv(DEFAULT_EXISTING_EXPERIMENTAL_ATLAS / "corpus_manifest.csv")
    output: list[dict[str, object]] = []
    for row in rows:
        output.append(
            {
                "master_id": f"tier1_{safe_id(row.get('chain_key', row.get('pdb_id', '')))}",
                "tier": "tier1_experimental_structural",
                "source": "psibelius_experimental_atlas_v2" if (atlas_dir / "corpus_manifest.csv").exists() else "psibelius_experimental_atlas",
                "protein_id": row.get("chain_key", ""),
                "sequence": row.get("sequence", ""),
                "sequence_length": row.get("sequence_length", ""),
                "label": "experimental_geometry",
                "context": row.get("context_scope", ""),
                "state_a": row.get("pdb_id", ""),
                "state_b": "",
                "occupancy_evidence": "experimental_dominant_geometry",
                "geometry_npz": row.get("geometry_npz", ""),
                "cluster_id": row.get("cluster_id", ""),
                "curriculum_stage": row.get("curriculum_stage", ""),
            }
        )
    return output


def _master_rows_from_tier2(transition_dir: Path) -> list[dict[str, object]]:
    output: list[dict[str, object]] = []
    for row in read_csv(transition_dir / "transition_records.csv"):
        output.append(
            {
                "master_id": f"tier2_{safe_id(row.get('transition_id', ''))}",
                "tier": "tier2_context_transition",
                "source": row.get("source", ""),
                "protein_id": row.get("protein_id", ""),
                "sequence": row.get("sequence", ""),
                "sequence_length": row.get("sequence_length", ""),
                "label": row.get("transition_type", ""),
                "context": f"{row.get('context_a', '')}->{row.get('context_b', '')}",
                "state_a": row.get("state_a", ""),
                "state_b": row.get("state_b", ""),
                "occupancy_evidence": row.get("occupancy_evidence", ""),
                "geometry_npz": "",
                "cluster_id": "",
                "curriculum_stage": "B_context_transition",
            }
        )
    return output


def _master_rows_from_tier3(switching_dir: Path) -> list[dict[str, object]]:
    output: list[dict[str, object]] = []
    for row in read_csv(switching_dir / "switching_atlas_manifest.csv"):
        output.append(
            {
                "master_id": f"tier3_{safe_id(row.get('atlas_id', row.get('protein_id', '')))}",
                "tier": "tier3_switching_metamorphic",
                "source": row.get("source", ""),
                "protein_id": row.get("protein_id", ""),
                "sequence": row.get("sequence", ""),
                "sequence_length": row.get("sequence_length", ""),
                "label": row.get("label", ""),
                "context": row.get("context", ""),
                "state_a": row.get("state_a", ""),
                "state_b": row.get("state_b", ""),
                "occupancy_evidence": row.get("occupancy_evidence", ""),
                "geometry_npz": "",
                "cluster_id": "",
                "curriculum_stage": "B_switch_context_sensitive",
            }
        )
    return output


def _training_rows(path: Path, source_tier: str) -> list[dict[str, object]]:
    rows = read_csv(path)
    return [{**row, "source_tier": source_tier} for row in rows]


def build_master_atlas(
    *,
    out_dir: Path = DEFAULT_MASTER_ATLAS,
    tier1_dir: Path = DEFAULT_EXPERIMENTAL_ATLAS_V2,
    tier2_dir: Path = DEFAULT_CONTEXT_TRANSITION_ATLAS,
    tier3_dir: Path = DEFAULT_SWITCHING_ATLAS_V2,
) -> dict[str, object]:
    try:
        from protein_ensemble.ensemble.context_presets import PRESETS

        preset_ids = sorted(PRESETS)
    except Exception:  # noqa: BLE001 - master manifest can still be written in a light WSL env.
        preset_ids = sorted(ATLAS_CONTEXTS)

    out_dir.mkdir(parents=True, exist_ok=True)
    master_rows = _master_rows_from_tier1(tier1_dir) + _master_rows_from_tier2(tier2_dir) + _master_rows_from_tier3(tier3_dir)
    training_rows = (
        _training_rows(tier1_dir / "peg_training_examples.csv", "tier1_experimental_structural")
        + _training_rows(DEFAULT_EXISTING_EXPERIMENTAL_ATLAS / "peg_training_examples.csv", "tier1_experimental_structural_legacy")
        + _training_rows(tier2_dir / "transition_training_examples.csv", "tier2_context_transition")
        + _training_rows(tier3_dir / "switching_atlas_training_examples.csv", "tier3_switching_metamorphic")
    )
    source_counts = Counter(str(row.get("tier", "")) for row in master_rows)
    write_csv(out_dir / "master_manifest.csv", master_rows)
    write_csv(out_dir / "master_training_examples.csv", training_rows)
    write_csv(out_dir / "supervision_summary.csv", [{"tier": key, "row_count": value} for key, value in sorted(source_counts.items())])
    integration_plan = {
        "retrain_targets": ["basin_selector", "occupancy_engine", "context_attribution_layer"],
        "metrics": [
            "top_1_basin_agreement",
            "top_2_basin_agreement",
            "top_3_basin_agreement",
            "js_divergence",
            "brier_score",
            "context_sensitivity_index",
            "basin_swap_rate",
            "occupancy_calibration",
        ],
        "commands": {
            "training_pipeline": (
                "python -m protein_ensemble.ensemble.training_pipeline "
                "--training-examples data/psibelius_master_atlas/master_training_examples.csv "
                "--out-dir data/peg_training_pipeline_master"
            )
        },
        "constraints": ["No MSA", "No AlphaFold/ESMFold supervision", "No MD/OpenMM dependence"],
    }
    (out_dir / "training_integration_plan.json").write_text(json.dumps(integration_plan, indent=2, sort_keys=True), encoding="utf-8")
    metadata = {
        "master_row_count": len(master_rows),
        "training_example_count": len(training_rows),
        "tier_counts": dict(source_counts),
        "available_context_presets": preset_ids,
    }
    (out_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")
    return metadata


def build_data_expansion_program(
    *,
    tier: str = "all",
    mmcif_dir: Path = DEFAULT_PDB_MMCIF_DIR,
    index_dir: Path = DEFAULT_PDB_INDEX_DIR,
    annotation_dir: Path = DEFAULT_PDB_ANNOTATION_DIR,
    tier1_dir: Path = DEFAULT_EXPERIMENTAL_ATLAS_V2,
    tier2_dir: Path = DEFAULT_CONTEXT_TRANSITION_ATLAS,
    tier3_dir: Path = DEFAULT_SWITCHING_ATLAS_V2,
    master_dir: Path = DEFAULT_MASTER_ATLAS,
    experimental_atlas_dir: Path = DEFAULT_EXISTING_EXPERIMENTAL_ATLAS,
    existing_switching_dir: Path = DEFAULT_EXISTING_SWITCHING_ATLAS,
    apo2mol_dir: Path = DEFAULT_APO2MOL_DIR,
    sabdab_dir: Path = DEFAULT_SABDAB_DIR,
    metamorphic_dir: Path = DEFAULT_MORPHEUS_DIR,
    index_limit: int = 100,
    index_offset: int = 0,
    append_index: bool = False,
    progress_every: int = 0,
    transition_limit: int = 0,
    annotate_pdbe: bool = False,
    build_geometry: bool = False,
    download: bool = False,
    query_rcsb: bool = False,
    rcsb_limit: int = 0,
    dry_run: bool = False,
) -> dict[str, object]:
    outputs: dict[str, object] = {}
    if tier in {"tier1", "all"}:
        outputs["tier1"] = build_tier1_experimental_structural_atlas(
            mmcif_dir=mmcif_dir,
            index_dir=index_dir,
            annotation_dir=annotation_dir,
            atlas_out_dir=tier1_dir,
            legacy_atlas_dir=experimental_atlas_dir,
            index_limit=index_limit,
            index_offset=index_offset,
            append_index=append_index,
            progress_every=progress_every,
            annotate_pdbe=annotate_pdbe,
            build_geometry=build_geometry,
            download=download,
            query_rcsb=query_rcsb,
            rcsb_limit=rcsb_limit,
            dry_run=dry_run,
        )
    if tier in {"tier2", "all"}:
        outputs["tier2"] = build_context_transition_atlas(
            out_dir=tier2_dir,
            experimental_atlas_dir=experimental_atlas_dir,
            apo2mol_dir=apo2mol_dir,
            sabdab_dir=sabdab_dir,
            limit=transition_limit,
        )
    if tier in {"tier3", "all"}:
        outputs["tier3"] = build_switching_atlas_v2(
            out_dir=tier3_dir,
            existing_switching_dir=existing_switching_dir,
            experimental_atlas_dir=experimental_atlas_dir,
            metamorphic_dir=metamorphic_dir,
            limit=transition_limit,
        )
    if tier in {"master", "all"}:
        outputs["master"] = build_master_atlas(out_dir=master_dir, tier1_dir=tier1_dir, tier2_dir=tier2_dir, tier3_dir=tier3_dir)
    return outputs


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build the PEG Tier 1-3 data expansion program.")
    parser.add_argument("--tier", choices=("tier1", "tier2", "tier3", "master", "all"), default="all")
    parser.add_argument("--mmcif-dir", type=Path, default=DEFAULT_PDB_MMCIF_DIR)
    parser.add_argument("--index-dir", type=Path, default=DEFAULT_PDB_INDEX_DIR)
    parser.add_argument("--annotation-dir", type=Path, default=DEFAULT_PDB_ANNOTATION_DIR)
    parser.add_argument("--tier1-dir", type=Path, default=DEFAULT_EXPERIMENTAL_ATLAS_V2)
    parser.add_argument("--tier2-dir", type=Path, default=DEFAULT_CONTEXT_TRANSITION_ATLAS)
    parser.add_argument("--tier3-dir", type=Path, default=DEFAULT_SWITCHING_ATLAS_V2)
    parser.add_argument("--master-dir", type=Path, default=DEFAULT_MASTER_ATLAS)
    parser.add_argument("--experimental-atlas-dir", type=Path, default=DEFAULT_EXISTING_EXPERIMENTAL_ATLAS)
    parser.add_argument("--existing-switching-dir", type=Path, default=DEFAULT_EXISTING_SWITCHING_ATLAS)
    parser.add_argument("--apo2mol-dir", type=Path, default=DEFAULT_APO2MOL_DIR)
    parser.add_argument("--sabdab-dir", type=Path, default=DEFAULT_SABDAB_DIR)
    parser.add_argument("--metamorphic-dir", type=Path, default=DEFAULT_MORPHEUS_DIR)
    parser.add_argument("--index-limit", type=int, default=100)
    parser.add_argument("--index-offset", type=int, default=0)
    parser.add_argument("--append-index", action="store_true")
    parser.add_argument("--progress-every", type=int, default=0)
    parser.add_argument("--transition-limit", type=int, default=0)
    parser.add_argument("--annotate-pdbe", action="store_true")
    parser.add_argument("--build-geometry", action="store_true")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--query-rcsb", action="store_true")
    parser.add_argument("--rcsb-limit", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    outputs = build_data_expansion_program(
        tier=args.tier,
        mmcif_dir=args.mmcif_dir,
        index_dir=args.index_dir,
        annotation_dir=args.annotation_dir,
        tier1_dir=args.tier1_dir,
        tier2_dir=args.tier2_dir,
        tier3_dir=args.tier3_dir,
        master_dir=args.master_dir,
        experimental_atlas_dir=args.experimental_atlas_dir,
        existing_switching_dir=args.existing_switching_dir,
        apo2mol_dir=args.apo2mol_dir,
        sabdab_dir=args.sabdab_dir,
        metamorphic_dir=args.metamorphic_dir,
        index_limit=args.index_limit,
        index_offset=args.index_offset,
        append_index=args.append_index,
        progress_every=args.progress_every,
        transition_limit=args.transition_limit,
        annotate_pdbe=args.annotate_pdbe,
        build_geometry=args.build_geometry,
        download=args.download,
        query_rcsb=args.query_rcsb,
        rcsb_limit=args.rcsb_limit,
        dry_run=args.dry_run,
    )
    print(json.dumps(outputs, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
