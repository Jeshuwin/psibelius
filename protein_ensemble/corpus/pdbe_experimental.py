from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import re
from http.client import RemoteDisconnected
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import numpy as np

from protein_ensemble.benchmarks.context_layer import (
    DEFAULT_RADII,
    ION_NAMES,
    StateManifestEntry,
    compute_context_features,
    parse_context_for_state,
    parse_model_residues,
    protein_records,
    protein_sequence,
    row_float,
    unique_join,
)
from protein_ensemble.preprocessing.download import _verified_ssl_context, download_mmcif, mmcif_path
from protein_ensemble.preprocessing.geometry import (
    ATOM_NAMES,
    TORSION_NAMES,
    build_backbone_graph,
    compute_backbone_torsions,
    compute_residue_frames,
)
from protein_ensemble.preprocessing.structure import AA3_TO_AA1, BackboneChain, StructureParseError, extract_backbone_chain
from protein_ensemble.ensemble.basin_occupancy import OCCUPANCY_FEATURE_NAMES, add_interaction_features
from protein_ensemble.ensemble.basin_selector import FEATURE_NAMES, candidate_feature_dict
from protein_ensemble.ensemble.context_presets import build_context_imprint
from protein_ensemble.proteome.resolve_structures import safe_id, sequence_identity
from protein_ensemble.proteome.search import best_ungapped_window


PDBe_URL = "https://www.ebi.ac.uk/pdbe/api/{endpoint}/{pdb_id}"
PDBe_VALIDATION_URL = "https://www.ebi.ac.uk/pdbe/api/validation/residuewise_outlier_summary/entry/{pdb_id}"
RCSB_SEARCH_URL = "https://search.rcsb.org/rcsbsearch/v2/query"
DEFAULT_OUT_DIR = Path("data/pdbe_experimental_corpus")
DEFAULT_MMCIF_DIR = Path("data/mmcif")
DEFAULT_ASSEMBLY_DIR = Path("data/assemblies")
DEFAULT_CACHE_DIR = Path("data/pdbe_cache")
DEFAULT_SWITCHER_STATE_MANIFEST = Path("data/fold_switchers/manifest/state_manifest.jsonl")
DEFAULT_SWITCHABILITY = Path("data/switchability/switchability_scores.csv")
DEFAULT_CONTEXTS = (
    "default_cellular",
    "intracellular",
    "extracellular",
    "acidic_endosomal",
    "lysosomal",
    "membrane_like",
    "tumor_microenvironment_like",
    "human_body_serum",
    "antigen_free",
    "antigen_bound",
    "antibody_antigen_facing",
    "thermophile_like",
    "halophile_like",
    "acidophile_like",
    "deep_sea_like",
)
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


@dataclass(frozen=True)
class ChainBuildResult:
    row: dict[str, object]
    geometry: dict[str, np.ndarray]
    context_rows: list[dict[str, object]]
    context_summary: dict[str, object]
    residue_rows: list[dict[str, object]]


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


def jsonl_rows(path: str | Path) -> list[dict[str, object]]:
    path = Path(path)
    if not path.exists() or path.stat().st_size == 0:
        return []
    rows: list[dict[str, object]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def normalize_pdb_id(value: str) -> str:
    clean = re.sub(r"[^A-Za-z0-9]", "", value or "").lower()
    if len(clean) != 4:
        raise ValueError(f"Expected a 4-character PDB ID, got {value!r}")
    return clean


def stable_hash(value: str) -> int:
    import hashlib

    return int(hashlib.sha1(value.encode("utf-8")).hexdigest()[:12], 16)


def stable_fraction(value: str) -> float:
    return stable_hash(value) / float(16**12 - 1)


def fetch_bytes(url: str, *, timeout_seconds: int = 90) -> bytes:
    request = Request(url, headers={"User-Agent": "Psibelius-PDBe-Corpus/0.1"})
    with urlopen(request, timeout=timeout_seconds, context=_verified_ssl_context()) as response:
        return response.read()


def fetch_json_cached(
    url: str,
    cache_path: str | Path,
    *,
    force: bool = False,
    timeout_seconds: int = 90,
) -> object | None:
    cache_path = Path(cache_path)
    if cache_path.exists() and not force:
        return json.loads(cache_path.read_text(encoding="utf-8"))
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        payload = fetch_bytes(url, timeout_seconds=timeout_seconds)
    except (HTTPError, URLError, TimeoutError):
        return None
    cache_path.write_bytes(payload)
    return json.loads(payload.decode("utf-8"))


def post_json(url: str, payload: dict[str, object], *, timeout_seconds: int = 120) -> object:
    data = json.dumps(payload).encode("utf-8")
    request = Request(
        url,
        data=data,
        headers={
            "Content-Type": "application/json",
            "User-Agent": "Psibelius-PDBe-Corpus/0.1",
        },
        method="POST",
    )
    with urlopen(request, timeout=timeout_seconds, context=_verified_ssl_context()) as response:
        return json.loads(response.read().decode("utf-8"))


def read_pdb_id_file(path: str | Path) -> list[str]:
    ids: list[str] = []
    for row in Path(path).read_text(encoding="utf-8").splitlines():
        row = row.strip()
        if not row or row.startswith("#"):
            continue
        ids.append(normalize_pdb_id(row.split(",")[0]))
    return ids


def search_rcsb_experimental(
    *,
    limit: int,
    min_resolution: float | None = None,
    method_classes: tuple[str, ...] = ("x-ray", "em", "nmr"),
) -> list[str]:
    nodes: list[dict[str, object]] = [
        {
            "type": "terminal",
            "service": "text",
            "parameters": {
                "attribute": "rcsb_entry_info.structure_determination_methodology",
                "operator": "exact_match",
                "value": "experimental",
            },
        },
        {
            "type": "terminal",
            "service": "text",
            "parameters": {
                "attribute": "rcsb_entry_info.polymer_entity_count_protein",
                "operator": "greater",
                "value": 0,
            },
        },
    ]
    if min_resolution is not None:
        nodes.append(
            {
                "type": "terminal",
                "service": "text",
                "parameters": {
                    "attribute": "rcsb_entry_info.resolution_combined",
                    "operator": "less_or_equal",
                    "value": float(min_resolution),
                },
            }
        )
    payload = {
        "query": {"type": "group", "logical_operator": "and", "nodes": nodes},
        "return_type": "entry",
        "request_options": {
            "results_verbosity": "compact",
            "paginate": {"start": 0, "rows": limit},
        },
    }
    try:
        result = post_json(RCSB_SEARCH_URL, payload)
    except (HTTPError, URLError, TimeoutError, RemoteDisconnected):
        return []
    if not isinstance(result, dict):
        return []
    ids: list[str] = []
    for item in result.get("result_set", []) or []:
        if isinstance(item, str):
            ids.append(normalize_pdb_id(item))
        elif isinstance(item, dict) and item.get("identifier"):
            ids.append(normalize_pdb_id(str(item.get("identifier", ""))))
    return ids


def fetch_pdbe_bundle(pdb_id: str, cache_dir: Path, *, force: bool = False) -> dict[str, object]:
    pdb_id = normalize_pdb_id(pdb_id)
    bundle: dict[str, object] = {}
    for key, endpoint in PDBe_ENDPOINTS.items():
        url = PDBe_URL.format(endpoint=endpoint, pdb_id=pdb_id)
        bundle[key] = fetch_json_cached(url, cache_dir / pdb_id / f"{key}.json", force=force)
    validation_url = PDBe_VALIDATION_URL.format(pdb_id=pdb_id)
    bundle["validation"] = fetch_json_cached(
        validation_url,
        cache_dir / pdb_id / "validation_residuewise_outliers.json",
        force=force,
    )
    return bundle


def entry_payload(bundle: dict[str, object], key: str, pdb_id: str) -> object:
    payload = bundle.get(key)
    if not isinstance(payload, dict):
        return None
    return payload.get(pdb_id.lower()) or payload.get(pdb_id.upper())


def parse_entry_metadata(bundle: dict[str, object], pdb_id: str) -> dict[str, object]:
    summary_rows = entry_payload(bundle, "summary", pdb_id)
    experiment_rows = entry_payload(bundle, "experiment", pdb_id)
    summary = summary_rows[0] if isinstance(summary_rows, list) and summary_rows else {}
    experiment = experiment_rows[0] if isinstance(experiment_rows, list) and experiment_rows else {}
    assemblies = summary.get("assemblies", []) if isinstance(summary, dict) else []
    preferred_assembly = ""
    for assembly in assemblies:
        if isinstance(assembly, dict) and assembly.get("preferred"):
            preferred_assembly = str(assembly.get("assembly_id", ""))
            break
    if not preferred_assembly and assemblies and isinstance(assemblies[0], dict):
        preferred_assembly = str(assemblies[0].get("assembly_id", ""))
    method_class = experiment.get("experimental_method_class", "") if isinstance(experiment, dict) else ""
    if not method_class and isinstance(summary, dict):
        classes = summary.get("experimental_method_class", [])
        method_class = ";".join(str(value) for value in classes) if isinstance(classes, list) else str(classes)
    return {
        "pdb_id": pdb_id.upper(),
        "title": summary.get("title", "") if isinstance(summary, dict) else "",
        "experimental_method": experiment.get("experimental_method", summary.get("experimental_method", "")) if isinstance(experiment, dict) and isinstance(summary, dict) else "",
        "experimental_method_class": method_class,
        "resolution": row_float(experiment.get("resolution"), default=math.nan) if isinstance(experiment, dict) else math.nan,
        "resolution_high": row_float(experiment.get("resolution_high"), default=math.nan) if isinstance(experiment, dict) else math.nan,
        "r_work": row_float(experiment.get("r_work"), default=math.nan) if isinstance(experiment, dict) else math.nan,
        "r_free": row_float(experiment.get("r_free"), default=math.nan) if isinstance(experiment, dict) else math.nan,
        "experiment_data_available": experiment.get("experiment_data_available", "") if isinstance(experiment, dict) else "",
        "assembly_count": len(assemblies) if isinstance(assemblies, list) else 0,
        "preferred_assembly_id": preferred_assembly,
        "deposition_date": summary.get("deposition_date", "") if isinstance(summary, dict) else "",
        "release_date": summary.get("release_date", "") if isinstance(summary, dict) else "",
    }


def is_experimental_entry(metadata: dict[str, object]) -> bool:
    text = f"{metadata.get('experimental_method', '')} {metadata.get('experimental_method_class', '')}".lower()
    if any(token in text for token in ("alphafold", "computed", "theoretical", "model")):
        return False
    return bool(text.strip())


def parse_protein_chains(bundle: dict[str, object], pdb_id: str) -> list[dict[str, object]]:
    molecules = entry_payload(bundle, "molecules", pdb_id)
    rows: list[dict[str, object]] = []
    if not isinstance(molecules, list):
        return rows
    for molecule in molecules:
        if not isinstance(molecule, dict):
            continue
        if "polypeptide" not in str(molecule.get("molecule_type", "")).lower():
            continue
        chains = molecule.get("in_chains", []) or []
        sequence = str(molecule.get("pdb_sequence") or molecule.get("sequence") or "")
        if not sequence:
            continue
        source_rows = molecule.get("source", []) or []
        source = source_rows[0] if source_rows and isinstance(source_rows[0], dict) else {}
        for chain_id in chains:
            rows.append(
                {
                    "pdb_id": pdb_id.upper(),
                    "chain_id": str(chain_id),
                    "entity_id": str(molecule.get("entity_id", "")),
                    "sequence": sequence,
                    "entity_length": int(molecule.get("length", len(sequence)) or len(sequence)),
                    "molecule_name": unique_join([str(value) for value in molecule.get("molecule_name", []) or []]),
                    "gene_name": unique_join([str(value) for value in molecule.get("gene_name", []) or []]),
                    "organism": str(source.get("organism_scientific_name", "")) if isinstance(source, dict) else "",
                    "tax_id": str(source.get("tax_id", "")) if isinstance(source, dict) else "",
                    "number_of_copies": int(molecule.get("number_of_copies", 1) or 1),
                    "mutation_flag": str(molecule.get("mutation_flag", "") or ""),
                }
            )
    return rows


def parse_uniprot_mappings(bundle: dict[str, object], pdb_id: str) -> list[dict[str, object]]:
    payload = entry_payload(bundle, "uniprot", pdb_id)
    rows: list[dict[str, object]] = []
    if not isinstance(payload, dict):
        return rows
    uniprot = payload.get("UniProt", {})
    if not isinstance(uniprot, dict):
        return rows
    for accession, accession_payload in uniprot.items():
        if not isinstance(accession_payload, dict):
            continue
        for mapping in accession_payload.get("mappings", []) or []:
            if not isinstance(mapping, dict):
                continue
            start = mapping.get("start", {}) if isinstance(mapping.get("start"), dict) else {}
            end = mapping.get("end", {}) if isinstance(mapping.get("end"), dict) else {}
            rows.append(
                {
                    "pdb_id": pdb_id.upper(),
                    "uniprot_accession": str(accession),
                    "uniprot_name": str(accession_payload.get("name", "")),
                    "uniprot_identifier": str(accession_payload.get("identifier", "")),
                    "entity_id": str(mapping.get("entity_id", "")),
                    "chain_id": str(mapping.get("chain_id", "")),
                    "struct_asym_id": str(mapping.get("struct_asym_id", "")),
                    "unp_start": int(mapping.get("unp_start", 0) or 0),
                    "unp_end": int(mapping.get("unp_end", 0) or 0),
                    "pdb_start": int(start.get("residue_number", 0) or 0),
                    "pdb_end": int(end.get("residue_number", 0) or 0),
                    "author_start": str(start.get("author_residue_number", "")),
                    "author_end": str(end.get("author_residue_number", "")),
                    "identity": row_float(mapping.get("identity"), default=0.0),
                    "coverage": row_float(mapping.get("coverage"), default=0.0),
                }
            )
    return rows


def parse_domain_mappings(bundle: dict[str, object], pdb_id: str) -> list[dict[str, object]]:
    output: list[dict[str, object]] = []
    for source_name in ("pfam", "cath", "scop"):
        payload = entry_payload(bundle, source_name, pdb_id)
        if not isinstance(payload, dict):
            continue
        source_payload = payload.get(source_name.upper() if source_name != "pfam" else "Pfam", {})
        if not isinstance(source_payload, dict):
            continue
        for domain_id, domain_payload in source_payload.items():
            if not isinstance(domain_payload, dict):
                continue
            for mapping in domain_payload.get("mappings", []) or []:
                if not isinstance(mapping, dict):
                    continue
                start = mapping.get("start", {}) if isinstance(mapping.get("start"), dict) else {}
                end = mapping.get("end", {}) if isinstance(mapping.get("end"), dict) else {}
                output.append(
                    {
                        "source": source_name,
                        "domain_id": str(domain_id),
                        "domain_name": str(domain_payload.get("name") or domain_payload.get("identifier") or domain_payload.get("description", "")),
                        "domain_class": str(domain_payload.get("class", "")),
                        "entity_id": str(mapping.get("entity_id", "")),
                        "chain_id": str(mapping.get("chain_id", "")),
                        "struct_asym_id": str(mapping.get("struct_asym_id", "")),
                        "pdb_start": int(start.get("residue_number", 0) or 0),
                        "pdb_end": int(end.get("residue_number", 0) or 0),
                    }
                )
    return output


def parse_ligands(bundle: dict[str, object], pdb_id: str) -> list[dict[str, object]]:
    payload = entry_payload(bundle, "ligands", pdb_id)
    if not isinstance(payload, list):
        return []
    rows: list[dict[str, object]] = []
    for ligand in payload:
        if not isinstance(ligand, dict):
            continue
        rows.append(
            {
                "chain_id": str(ligand.get("chain_id", "")),
                "chem_comp_id": str(ligand.get("chem_comp_id", "")),
                "chem_comp_name": str(ligand.get("chem_comp_name", "")),
                "entity_id": str(ligand.get("entity_id", "")),
                "struct_asym_id": str(ligand.get("struct_asym_id", "")),
                "residue_number": str(ligand.get("residue_number", "")),
                "author_residue_number": str(ligand.get("author_residue_number", "")),
                "alternate_conformers": int(ligand.get("alternate_conformers", 0) or 0),
            }
        )
    return rows


def validation_outlier_index(bundle: dict[str, object], pdb_id: str) -> dict[tuple[str, int], list[str]]:
    payload = entry_payload(bundle, "validation", pdb_id)
    output: dict[tuple[str, int], list[str]] = defaultdict(list)
    if not isinstance(payload, dict):
        return output
    for molecule in payload.get("molecules", []) or []:
        if not isinstance(molecule, dict):
            continue
        for chain in molecule.get("chains", []) or []:
            if not isinstance(chain, dict):
                continue
            chain_id = str(chain.get("chain_id") or chain.get("struct_asym_id") or "")
            for model in chain.get("models", []) or []:
                if not isinstance(model, dict):
                    continue
                for residue in model.get("residues", []) or []:
                    if not isinstance(residue, dict):
                        continue
                    residue_number = int(residue.get("residue_number", 0) or 0)
                    outliers = [str(value) for value in residue.get("outlier_types", []) or []]
                    output[(chain_id, residue_number)].extend(outliers)
    return output


def residue_uniprot_position(residue_number: int, mappings: list[dict[str, object]], chain_id: str, entity_id: str) -> dict[str, object] | None:
    for mapping in mappings:
        if str(mapping.get("chain_id", "")) not in {"", chain_id} and str(mapping.get("struct_asym_id", "")) not in {"", chain_id}:
            continue
        if entity_id and str(mapping.get("entity_id", "")) not in {"", entity_id}:
            continue
        start = int(mapping.get("pdb_start", 0) or 0)
        end = int(mapping.get("pdb_end", 0) or 0)
        if start <= residue_number <= end:
            return {
                **mapping,
                "uniprot_residue_number": int(mapping.get("unp_start", 0) or 0) + residue_number - start,
            }
    return None


def domain_ids_for_residue(residue_number: int, domains: list[dict[str, object]], chain_id: str, entity_id: str, source: str) -> str:
    ids: list[str] = []
    for domain in domains:
        if domain.get("source") != source:
            continue
        if str(domain.get("chain_id", "")) not in {"", chain_id} and str(domain.get("struct_asym_id", "")) not in {"", chain_id}:
            continue
        if entity_id and str(domain.get("entity_id", "")) not in {"", entity_id}:
            continue
        if int(domain.get("pdb_start", 0) or 0) <= residue_number <= int(domain.get("pdb_end", 0) or 0):
            ids.append(str(domain.get("domain_id", "")))
    return unique_join(ids)


def build_residue_annotations(
    *,
    pdb_id: str,
    bundle: dict[str, object],
    chain_id: str | None = None,
) -> list[dict[str, object]]:
    residue_payload = entry_payload(bundle, "residues", pdb_id)
    mappings = parse_uniprot_mappings(bundle, pdb_id)
    domains = parse_domain_mappings(bundle, pdb_id)
    outliers = validation_outlier_index(bundle, pdb_id)
    rows: list[dict[str, object]] = []
    if not isinstance(residue_payload, dict):
        return rows
    for molecule in residue_payload.get("molecules", []) or []:
        if not isinstance(molecule, dict):
            continue
        entity_id = str(molecule.get("entity_id", ""))
        for chain in molecule.get("chains", []) or []:
            if not isinstance(chain, dict):
                continue
            current_chain = str(chain.get("chain_id") or chain.get("struct_asym_id") or "")
            if chain_id is not None and current_chain != chain_id:
                continue
            for residue in chain.get("residues", []) or []:
                if not isinstance(residue, dict):
                    continue
                residue_number = int(residue.get("residue_number", 0) or 0)
                residue_name = str(residue.get("residue_name", "")).upper()
                uniprot = residue_uniprot_position(residue_number, mappings, current_chain, entity_id) or {}
                rows.append(
                    {
                        "pdb_id": pdb_id.upper(),
                        "chain_id": current_chain,
                        "entity_id": entity_id,
                        "residue_number": residue_number,
                        "author_residue_number": residue.get("author_residue_number", ""),
                        "author_insertion_code": residue.get("author_insertion_code", ""),
                        "residue_name": residue_name,
                        "aa": AA3_TO_AA1.get(residue_name, ""),
                        "observed_ratio": residue.get("observed_ratio", ""),
                        "uniprot_accession": uniprot.get("uniprot_accession", ""),
                        "uniprot_name": uniprot.get("uniprot_name", ""),
                        "uniprot_residue_number": uniprot.get("uniprot_residue_number", ""),
                        "sifts_identity": uniprot.get("identity", ""),
                        "sifts_coverage": uniprot.get("coverage", ""),
                        "pfam_ids": domain_ids_for_residue(residue_number, domains, current_chain, entity_id, "pfam"),
                        "cath_ids": domain_ids_for_residue(residue_number, domains, current_chain, entity_id, "cath"),
                        "scop_ids": domain_ids_for_residue(residue_number, domains, current_chain, entity_id, "scop"),
                        "validation_outlier_types": unique_join(outliers.get((current_chain, residue_number), [])),
                        "is_modified_residue": residue_name in AA3_TO_AA1 and residue_name not in STANDARD_AA3,
                    }
                )
    return rows


def structure_context_counts(cif_path: Path, target_chain: str) -> dict[str, object]:
    residues, by_chain = parse_model_residues(cif_path)
    protein_chain_count = sum(1 for records in by_chain.values() if protein_records(records))
    ligand_names = sorted({record.residue_name for record in residues if record.kind == "ligand"})
    ion_names = sorted({record.residue_name for record in residues if record.kind == "ion"})
    water_count = sum(1 for record in residues if record.kind == "water")
    modified_count = sum(
        1 for record in residues if record.kind == "protein" and record.residue_name in AA3_TO_AA1 and record.residue_name not in STANDARD_AA3
    )
    target_sequence = protein_sequence(by_chain.get(target_chain, []))
    return {
        "source_chain_count": protein_chain_count,
        "source_ligand_types": unique_join(ligand_names),
        "source_ion_types": unique_join(ion_names),
        "source_ligand_count": len(ligand_names),
        "source_ion_count": len(ion_names),
        "source_water_count": water_count,
        "source_has_waters": water_count > 0,
        "modified_residue_count": modified_count,
        "target_chain_sequence_length": len(target_sequence),
    }


def count_backbone_altlocs(cif_path: Path, chain_id: str) -> int:
    try:
        import gemmi  # type: ignore
    except ImportError:
        return 0
    structure = gemmi.read_structure(str(cif_path))
    if len(structure) == 0:
        return 0
    count = 0
    for chain in structure[0]:
        if str(chain.name) != chain_id:
            continue
        for residue in chain:
            if residue.name.upper().strip() not in AA3_TO_AA1:
                continue
            for atom in residue:
                altloc = str(getattr(atom, "altloc", "") or "").strip()
                if altloc not in {"", "\x00"}:
                    count += 1
    return count


def write_geometry_record(
    *,
    backbone: BackboneChain,
    out_path: Path,
    metadata: dict[str, object],
    k_neighbors: int = 16,
) -> dict[str, np.ndarray]:
    angles, torsion_sincos, torsion_mask = compute_backbone_torsions(backbone.coords)
    frames, frame_origins = compute_residue_frames(backbone.coords)
    graph = build_backbone_graph(backbone.coords, k_neighbors=k_neighbors)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        sequence=np.asarray(backbone.sequence),
        residue_names=np.asarray(backbone.residue_names),
        residue_numbers=np.asarray([-1 if value is None else value for value in backbone.residue_numbers], dtype=np.int32),
        insertion_codes=np.asarray(backbone.insertion_codes),
        coords=backbone.coords.astype(np.float32),
        mask=np.ones((len(backbone.sequence),), dtype=bool),
        torsion_angles=angles.astype(np.float32),
        torsion_sincos=torsion_sincos.astype(np.float32),
        torsion_mask=torsion_mask,
        frames=frames.astype(np.float32),
        frame_origins=frame_origins.astype(np.float32),
        edge_index=graph.edge_index,
        edge_kind=graph.edge_kind,
        edge_distance=graph.edge_distance,
        secondary_structure=np.full((len(backbone.sequence),), "X"),
        metadata_json=np.asarray(json.dumps(metadata, sort_keys=True)),
    )
    return {
        "sequence": np.asarray(backbone.sequence),
        "coords": backbone.coords.astype(np.float32),
        "torsion_angles": angles.astype(np.float32),
        "torsion_sincos": torsion_sincos.astype(np.float32),
        "torsion_mask": torsion_mask,
    }


def write_torsion_table(path: Path, backbone: BackboneChain, geometry: dict[str, np.ndarray]) -> None:
    angles = np.asarray(geometry["torsion_angles"], dtype=np.float32)
    mask = np.asarray(geometry["torsion_mask"])
    rows: list[dict[str, object]] = []
    for index, aa in enumerate(backbone.sequence, start=1):
        row: dict[str, object] = {
            "residue_index": index,
            "aa": aa,
            "residue_name": backbone.residue_names[index - 1],
            "residue_number": backbone.residue_numbers[index - 1],
            "insertion_code": backbone.insertion_codes[index - 1],
        }
        for torsion_index, torsion_name in enumerate(TORSION_NAMES):
            valid = bool(mask[index - 1, torsion_index])
            value = float(np.degrees(angles[index - 1, torsion_index])) if valid else math.nan
            row[torsion_name] = "" if math.isnan(value) else f"{value:.3f}"
            row[f"{torsion_name}_sin"] = "" if not valid else f"{math.sin(math.radians(value)):.6f}"
            row[f"{torsion_name}_cos"] = "" if not valid else f"{math.cos(math.radians(value)):.6f}"
            row[f"{torsion_name}_valid"] = valid
        rows.append(row)
    write_csv(path, rows)


def best_chain_sifts(chain: dict[str, object], mappings: list[dict[str, object]]) -> dict[str, object]:
    candidates = [
        mapping
        for mapping in mappings
        if str(mapping.get("chain_id", "")) == str(chain.get("chain_id", ""))
        and str(mapping.get("entity_id", "")) == str(chain.get("entity_id", ""))
    ]
    if not candidates:
        candidates = [mapping for mapping in mappings if str(mapping.get("chain_id", "")) == str(chain.get("chain_id", ""))]
    if not candidates:
        return {}
    return max(candidates, key=lambda row: (row_float(row.get("coverage")), row_float(row.get("identity"))))


def load_preserved_pdb_ids(paths: tuple[Path, ...] = (DEFAULT_SWITCHER_STATE_MANIFEST, DEFAULT_SWITCHABILITY)) -> set[str]:
    ids: set[str] = set()
    state_manifest, switchability = paths
    for row in jsonl_rows(state_manifest):
        pdb_id = str(row.get("pdb_id", "")).strip()
        if len(pdb_id) == 4:
            ids.add(pdb_id.lower())
    for row in read_csv(switchability):
        for key in ("state_a", "state_b", "protein_id"):
            text = str(row.get(key, ""))
            for match in re.findall(r"\b[0-9][A-Za-z0-9]{3}\b", text):
                ids.add(match.lower())
    return ids


def pairwise_sequence_identity(a: str, b: str) -> float:
    a = "".join(ch for ch in str(a).upper() if ch.isalpha())
    b = "".join(ch for ch in str(b).upper() if ch.isalpha())
    if not a or not b:
        return 0.0
    if len(a) == len(b):
        return sequence_identity(a, b)
    shorter, longer = (a, b) if len(a) < len(b) else (b, a)
    if len(shorter) / len(longer) < 0.75:
        return 0.0
    match = best_ungapped_window(shorter, longer)
    return 0.0 if match is None else match.identity


def representative_quality(row: dict[str, object]) -> float:
    resolution = row_float(row.get("resolution"), default=4.0)
    if math.isnan(resolution) or resolution <= 0:
        resolution = 3.0
    resolution_score = max(0.0, min(1.0, (4.0 - resolution) / 3.0))
    context_score = min(
        1.0,
        0.15 * row_float(row.get("source_ligand_count"))
        + 0.15 * row_float(row.get("source_ion_count"))
        + 0.20 * (1.0 if str(row.get("source_has_waters", "")).lower() == "true" else 0.0)
        + 0.30 * min(1.0, row_float(row.get("interface_residue_count")) / 20.0)
        + 0.20 * min(1.0, row_float(row.get("assembly_chain_count")) / 4.0),
    )
    validation_penalty = min(0.3, row_float(row.get("validation_outlier_fraction")) * 0.3)
    switch_bonus = 0.2 if str(row.get("benchmark_preserve_flag", "")).lower() == "true" else 0.0
    return max(0.0, 0.55 * resolution_score + 0.35 * context_score + switch_bonus - validation_penalty)


def assign_nonredundant_clusters(
    rows: list[dict[str, object]],
    *,
    identity_threshold: float = 0.30,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    ordered = sorted(rows, key=representative_quality, reverse=True)
    representatives: list[dict[str, object]] = []
    assignments: list[dict[str, object]] = []
    for row in ordered:
        chain_key = str(row.get("chain_key", ""))
        sequence = str(row.get("sequence", ""))
        preserve = str(row.get("benchmark_preserve_flag", "")).lower() == "true"
        selected_cluster = ""
        selected_identity = 0.0
        if not preserve:
            for rep in representatives:
                if str(rep.get("benchmark_preserve_flag", "")).lower() == "true":
                    continue
                identity = pairwise_sequence_identity(sequence, str(rep.get("sequence", "")))
                if identity >= identity_threshold and identity > selected_identity:
                    selected_identity = identity
                    selected_cluster = str(rep.get("cluster_id", ""))
        if not selected_cluster:
            selected_cluster = f"nr_{len(representatives) + 1:06d}"
            row["cluster_id"] = selected_cluster
            row["representative_selected"] = True
            row["representative_reason"] = "preserved_benchmark_case" if preserve else "highest_quality_nonredundant_seed"
            representatives.append(row)
            representative_key = chain_key
            selected_identity = 1.0
        else:
            row["cluster_id"] = selected_cluster
            row["representative_selected"] = False
            row["representative_reason"] = "redundant_sequence_neighbor"
            representative = next(rep for rep in representatives if rep.get("cluster_id") == selected_cluster)
            representative_key = str(representative.get("chain_key", ""))
        assignments.append(
            {
                "cluster_id": selected_cluster,
                "chain_key": chain_key,
                "representative_chain_key": representative_key,
                "sequence_identity_to_representative": f"{selected_identity:.4f}",
                "representative_selected": row["representative_selected"],
                "benchmark_preserve_flag": preserve,
                "representative_quality": f"{representative_quality(row):.4f}",
            }
        )
    return sorted(rows, key=lambda row: str(row.get("chain_key", ""))), sorted(assignments, key=lambda row: str(row.get("chain_key", "")))


def validation_fraction(residue_rows: list[dict[str, object]]) -> float:
    protein_rows = [row for row in residue_rows if row.get("aa")]
    if not protein_rows:
        return 0.0
    flagged = sum(bool(str(row.get("validation_outlier_types", ""))) for row in protein_rows)
    return flagged / len(protein_rows)


def stage_for_corpus_row(row: dict[str, object]) -> str:
    preserve = str(row.get("benchmark_preserve_flag", "")).lower() == "true"
    context_rich = (
        row_float(row.get("interface_residue_count")) >= 5
        or row_float(row.get("source_ligand_count")) > 0
        or row_float(row.get("source_ion_count")) > 0
        or row_float(row.get("modified_residue_count")) > 0
    )
    clean = (
        str(row.get("representative_selected", "")).lower() == "true"
        and row_float(row.get("validation_outlier_fraction")) < 0.08
        and (math.isnan(row_float(row.get("resolution"), default=math.nan)) or row_float(row.get("resolution"), default=99.0) <= 2.5)
    )
    if preserve or context_rich:
        return "B_switch_context_sensitive"
    if clean:
        return "A_clean_high_confidence"
    return "C_hard_uncertain"


def heldout_flag(row: dict[str, object]) -> bool:
    if str(row.get("benchmark_preserve_flag", "")).lower() == "true":
        return True
    if row.get("curriculum_stage") == "A_clean_high_confidence":
        return stable_fraction(f"stage_a:{row.get('chain_key', '')}") < 0.08
    if row.get("curriculum_stage") == "B_switch_context_sensitive":
        return stable_fraction(f"stage_b:{row.get('chain_key', '')}") < 0.20
    return stable_fraction(f"stage_c:{row.get('chain_key', '')}") < 0.12


def self_training_candidate_flag(row: dict[str, object]) -> bool:
    return (
        str(row.get("representative_selected", "")).lower() == "true"
        and not bool(row.get("heldout_benchmark_flag"))
        and row_float(row.get("validation_outlier_fraction")) < 0.12
        and row_float(row.get("sequence_length")) >= 40
    )


def fallback_basin_rows_for_corpus(sequence: str, *, chunk_id: str, context_id: str) -> list[dict[str, object]]:
    specs = [
        ("A", "experimental_dominant_geometry", "PDBe experimental dominant backbone basin", 0.75, 0.05, 0.90),
        ("B", "context_shifted_alternate", "interface/ligand-sensitive alternate basin", 0.20, 0.70, 0.66),
        ("C", "partial_context_intermediate", "partial torsion-shift intermediate basin", 0.14, 0.52, 0.60),
        ("D", "weak_tail_or_boundary", "rare or weak boundary basin", 0.05, 0.85, 0.40),
        ("E", "chemistry_shifted_state", "metal/disulfide/modified-residue chemistry basin", 0.08, 0.78, 0.50),
    ]
    rows: list[dict[str, object]] = []
    for rank, (basin, role, summary, occupancy, diversity, physical) in enumerate(specs, start=1):
        rows.append(
            {
                "protein": chunk_id,
                "chunk_id": chunk_id,
                "input_sequence": sequence,
                "context_imprint": context_id,
                "ensemble_rank": rank,
                "basin_id": basin,
                "basin_role": role,
                "representative_basin_summary": summary,
                "occupancy_estimate": occupancy,
                "diversity_score": diversity,
                "context_plausibility": 0.65,
                "physical_plausibility": physical,
                "rank_score": 0.45 * occupancy + 0.25 * physical,
            }
        )
    return rows


def raw_basin_support(row: dict[str, object], basin_id: str, context_id: str) -> float:
    interface = min(1.0, row_float(row.get("interface_residue_count")) / 25.0)
    ligand = 1.0 if row_float(row.get("source_ligand_count")) > 0 else 0.0
    ion = 1.0 if row_float(row.get("source_ion_count")) > 0 else 0.0
    water = 1.0 if str(row.get("source_has_waters", "")).lower() == "true" else 0.0
    modified = 1.0 if row_float(row.get("modified_residue_count")) > 0 else 0.0
    clean = max(0.0, 1.0 - row_float(row.get("validation_outlier_fraction")))
    context_pressure = interface + 0.6 * ligand + 0.5 * ion + 0.25 * water + 0.4 * modified
    acidic = 1.0 if "acidic" in context_id else 0.0
    extracellular = 1.0 if "extracellular" in context_id or "antibody" in context_id else 0.0
    tumor = 1.0 if "tumor" in context_id else 0.0
    if basin_id == "A":
        return 0.85 * clean + 0.10 - 0.12 * min(1.0, context_pressure)
    if basin_id == "B":
        return 0.16 + 0.30 * interface + 0.14 * ligand + 0.08 * extracellular
    if basin_id == "C":
        return 0.10 + 0.12 * interface + 0.12 * acidic + 0.08 * tumor
    if basin_id == "D":
        return 0.04 + 0.10 * (1.0 - clean) + 0.06 * acidic
    if basin_id == "E":
        return 0.07 + 0.16 * ion + 0.12 * modified + 0.05 * extracellular
    return 0.05


def parse_context_ids(value: str | tuple[str, ...] | list[str] | None) -> tuple[str, ...]:
    if value is None:
        return DEFAULT_CONTEXTS
    if isinstance(value, tuple):
        return value
    if isinstance(value, list):
        return tuple(str(item).strip() for item in value if str(item).strip())
    return tuple(part.strip() for part in str(value).split(",") if part.strip())


def build_peg_training_examples(
    corpus_rows: list[dict[str, object]],
    *,
    context_ids: tuple[str, ...] = DEFAULT_CONTEXTS,
) -> list[dict[str, object]]:
    output: list[dict[str, object]] = []
    for corpus in corpus_rows:
        if not bool(corpus.get("self_training_candidate_flag")) and not bool(corpus.get("representative_selected")):
            continue
        sequence = str(corpus.get("sequence", ""))
        chunk_id = str(corpus.get("chain_key", ""))
        if not sequence or not chunk_id:
            continue
        for context_id in context_ids:
            preset = build_context_imprint(context_id)
            candidates = fallback_basin_rows_for_corpus(sequence, chunk_id=chunk_id, context_id=context_id)
            raw_scores = {
                str(candidate["basin_id"]): max(0.01, raw_basin_support(corpus, str(candidate["basin_id"]), context_id))
                for candidate in candidates
            }
            total = sum(raw_scores.values()) or 1.0
            group_key = f"pdbe::{chunk_id}::{context_id}"
            fold_id = stable_hash(group_key) % 5
            for candidate in candidates:
                basin_id = str(candidate["basin_id"])
                features = candidate_feature_dict(candidate, sequence=sequence, preset=preset)
                enriched_features = add_interaction_features(features)
                target = raw_scores[basin_id] / total
                output.append(
                    {
                        **candidate,
                        "sequence": sequence,
                        "length": len(sequence),
                        "context_preset": context_id,
                        "group_key": group_key,
                        "ensemble_id": f"{group_key}::{basin_id}",
                        "fold_id": fold_id,
                        "target_score": raw_scores[basin_id],
                        "target_occupancy": target,
                        "accepted_fraction": max(0.0, 1.0 - row_float(corpus.get("validation_outlier_fraction"))),
                        "source_supervision": "pdbe_experimental_pseudo_label",
                        "physical_gate": "experimental_mmcif_geometry",
                        "cluster_id": corpus.get("cluster_id", ""),
                        "representative_selected": corpus.get("representative_selected", ""),
                        "heldout_benchmark_flag": corpus.get("heldout_benchmark_flag", ""),
                        "curriculum_stage": corpus.get("curriculum_stage", ""),
                        **{name: enriched_features.get(name, 0.0) for name in OCCUPANCY_FEATURE_NAMES},
                        **{name: enriched_features.get(name, 0.0) for name in FEATURE_NAMES},
                    }
                )
    return output


def context_summary_to_peg_row(row: dict[str, object], context_summary: dict[str, object], *, chunk_id: str) -> dict[str, object]:
    ligand_types = str(row.get("source_ligand_types", ""))
    ion_types = str(row.get("source_ion_types", ""))
    return {
        "chunk_id": chunk_id,
        "accession": row.get("uniprot_accession", ""),
        "gene_name": row.get("gene_name", ""),
        "protein_name": row.get("molecule_name", ""),
        "source": "pdbe_experimental_mmcif",
        "context_scope": context_summary.get("biological_assembly_used", ""),
        "structure_id": row.get("pdb_id", ""),
        "chain_id": row.get("chain_id", ""),
        "cif_path": row.get("cif_path", ""),
        "geometry_npz": row.get("geometry_npz", ""),
        "torsion_csv": row.get("torsion_csv", ""),
        "chunk_start_1based": 1,
        "chunk_end_1based": row.get("sequence_length", ""),
        "resolved_length": row.get("sequence_length", ""),
        "source_chain_count": row.get("assembly_chain_count", ""),
        "source_ligand_types": ligand_types,
        "source_ion_types": ion_types,
        "source_has_waters": row.get("source_has_waters", ""),
        "nearby_water_node_count_6A": context_summary.get("nearby_water_node_count_6A", row.get("nearby_water_node_count_6A", "")),
        "hetero_context_residue_count": row_float(row.get("source_ligand_count")) + row_float(row.get("source_ion_count")),
        "metal_context_residue_count": sum(1 for value in ion_types.split(";") if value in METAL_IONS),
        "zinc_context_residue_count": 1 if "ZN" in ion_types.split(";") else 0,
        "neighboring_external_chains_6A": len([value for value in str(context_summary.get("neighboring_chains_6A", "")).split(";") if value]),
        "external_interface_residue_count": context_summary.get("interface_residue_count", 0),
        "mean_protein_packing_density_8A": row.get("mean_neighbor_chain_residue_count_8A", 0),
        "resolved_coverage": row.get("sifts_coverage", ""),
        "cluster_id": row.get("cluster_id", ""),
        "representative_selected": row.get("representative_selected", ""),
        "curriculum_stage": row.get("curriculum_stage", ""),
    }


def summarize_context_rows(context_rows: list[dict[str, object]]) -> dict[str, object]:
    if not context_rows:
        return {
            "nearby_water_node_count_6A": 0,
            "mean_neighbor_chain_residue_count_8A": 0.0,
        }
    return {
        "nearby_water_node_count_6A": sum(int(row.get("nearby_water_atom_count_6A", 0) or 0) for row in context_rows),
        "mean_neighbor_chain_residue_count_8A": float(
            np.mean([row_float(row.get("nearby_chain_residue_count_8A")) for row in context_rows])
        ),
    }


def build_chain_entry(
    *,
    pdb_id: str,
    chain: dict[str, object],
    bundle: dict[str, object],
    metadata: dict[str, object],
    cif_path: Path,
    out_dir: Path,
    mmcif_dir: Path,
    assembly_dir: Path,
    download: bool,
    k_neighbors: int,
    preserved_pdb_ids: set[str],
) -> ChainBuildResult:
    chain_id = str(chain.get("chain_id", ""))
    chain_key = f"{pdb_id.upper()}_{safe_id(chain_id)}"
    geometry_path = out_dir / "geometry_records" / f"{chain_key}.npz"
    torsion_path = out_dir / "torsion_tables" / f"{chain_key}_torsions.csv"
    backbone = extract_backbone_chain(cif_path, pdb_id, chain_id)
    mappings = parse_uniprot_mappings(bundle, pdb_id)
    best_sifts = best_chain_sifts(chain, mappings)
    residue_rows = build_residue_annotations(pdb_id=pdb_id, bundle=bundle, chain_id=chain_id)
    chain_residue_rows = [row for row in residue_rows if row.get("chain_id") == chain_id]
    structure_counts = structure_context_counts(cif_path, chain_id)
    ligand_rows = parse_ligands(bundle, pdb_id)
    altloc_count = count_backbone_altlocs(cif_path, chain_id)
    validation_outlier_ratio = validation_fraction(chain_residue_rows)
    geometry_metadata = {
        **metadata,
        "pdb_chain": chain_key,
        "pdb_id": pdb_id.upper(),
        "chain_id": chain_id,
        "sequence": backbone.sequence,
        "sequence_length": len(backbone.sequence),
        "atom_names": ATOM_NAMES,
        "torsion_names": TORSION_NAMES,
        "k_neighbors": k_neighbors,
        "warnings": backbone.warnings,
        "source": "pdbe_experimental_corpus",
        "uniprot_accession": best_sifts.get("uniprot_accession", ""),
        "sifts_identity": best_sifts.get("identity", ""),
        "sifts_coverage": best_sifts.get("coverage", ""),
    }
    geometry = write_geometry_record(
        backbone=backbone,
        out_path=geometry_path,
        metadata=geometry_metadata,
        k_neighbors=k_neighbors,
    )
    write_torsion_table(torsion_path, backbone, geometry)
    state_entry = StateManifestEntry(
        sequence_id=chain_key,
        state_id="experimental_state",
        pdb_chain=chain_key,
        pdb_id=pdb_id.upper(),
        chain_id=chain_id,
        label="pdbe_experimental",
        geometry_path=geometry_path,
        processed_sequence=backbone.sequence,
        length=len(backbone.sequence),
        source_reference="PDBe/SIFTS experimental corpus",
    )
    try:
        context = parse_context_for_state(
            state_entry,
            assembly_dir=assembly_dir,
            mmcif_dir=mmcif_dir,
            assembly_id=int(metadata.get("preferred_assembly_id") or 1),
            download=download,
        )
        context_rows, context_summary = compute_context_features(
            state_entry,
            context,
            geometry,
            radii=DEFAULT_RADII,
            contact_radius=6.0,
        )
    except Exception as exc:  # noqa: BLE001 - context failures should not kill corpus harvest.
        context_rows = []
        context_summary = {
            "protein_id": chain_key,
            "pdb_id": pdb_id.upper(),
            "requested_chain_id": chain_id,
            "biological_assembly_used": "unavailable",
            "interface_residue_count": 0,
            "mean_interface_contact_count": 0.0,
            "assembly_class": "",
            "warnings": [f"context_failed:{type(exc).__name__}:{exc}"],
        }
    context_extra = summarize_context_rows(context_rows)
    ligand_types = sorted({str(row.get("chem_comp_id", "")) for row in ligand_rows if row.get("chem_comp_id")})
    ion_types = [value for value in str(structure_counts.get("source_ion_types", "")).split(";") if value]
    row = {
        **metadata,
        **structure_counts,
        **context_extra,
        "chain_key": chain_key,
        "pdb_id": pdb_id.upper(),
        "chain_id": chain_id,
        "entity_id": chain.get("entity_id", ""),
        "sequence": backbone.sequence,
        "sequence_length": len(backbone.sequence),
        "declared_entity_length": chain.get("entity_length", ""),
        "molecule_name": chain.get("molecule_name", ""),
        "gene_name": chain.get("gene_name", ""),
        "organism": chain.get("organism", ""),
        "tax_id": chain.get("tax_id", ""),
        "uniprot_accession": best_sifts.get("uniprot_accession", ""),
        "uniprot_name": best_sifts.get("uniprot_name", ""),
        "sifts_unp_start": best_sifts.get("unp_start", ""),
        "sifts_unp_end": best_sifts.get("unp_end", ""),
        "sifts_identity": best_sifts.get("identity", ""),
        "sifts_coverage": best_sifts.get("coverage", ""),
        "cif_path": str(cif_path),
        "geometry_npz": str(geometry_path),
        "torsion_csv": str(torsion_path),
        "context_scope": context_summary.get("biological_assembly_used", ""),
        "assembly_class": context_summary.get("assembly_class", ""),
        "assembly_chain_count": structure_counts.get("source_chain_count", ""),
        "interface_residue_count": context_summary.get("interface_residue_count", 0),
        "mean_interface_contact_count": context_summary.get("mean_interface_contact_count", 0.0),
        "source_ligand_types": unique_join(ligand_types or str(structure_counts.get("source_ligand_types", "")).split(";")),
        "source_ion_types": unique_join(ion_types),
        "ligand_alternate_conformer_count": sum(int(row.get("alternate_conformers", 0) or 0) for row in ligand_rows),
        "backbone_altloc_atom_count": altloc_count,
        "validation_outlier_fraction": validation_outlier_ratio,
        "benchmark_preserve_flag": pdb_id.lower() in preserved_pdb_ids,
        "build_status": "success",
        "warnings": unique_join([str(value) for value in backbone.warnings] + [str(value) for value in context_summary.get("warnings", [])]),
    }
    return ChainBuildResult(
        row=row,
        geometry=geometry,
        context_rows=context_rows,
        context_summary=context_summary,
        residue_rows=chain_residue_rows,
    )


def entry_passes_filters(metadata: dict[str, object], *, max_resolution: float | None) -> bool:
    if not is_experimental_entry(metadata):
        return False
    if max_resolution is not None:
        resolution = row_float(metadata.get("resolution"), default=math.nan)
        if not math.isnan(resolution) and resolution > max_resolution:
            return False
    return True


def build_pdbe_experimental_corpus(
    *,
    pdb_ids: list[str],
    out_dir: Path = DEFAULT_OUT_DIR,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    mmcif_dir: Path = DEFAULT_MMCIF_DIR,
    assembly_dir: Path = DEFAULT_ASSEMBLY_DIR,
    download: bool = False,
    force_api: bool = False,
    max_resolution: float | None = 3.0,
    min_length: int = 40,
    max_length: int = 1200,
    identity_threshold: float = 0.30,
    k_neighbors: int = 16,
    context_ids: tuple[str, ...] = DEFAULT_CONTEXTS,
) -> dict[str, object]:
    out_dir.mkdir(parents=True, exist_ok=True)
    mmcif_dir.mkdir(parents=True, exist_ok=True)
    assembly_dir.mkdir(parents=True, exist_ok=True)
    preserved = load_preserved_pdb_ids()
    corpus_rows: list[dict[str, object]] = []
    residue_rows: list[dict[str, object]] = []
    context_rows: list[dict[str, object]] = []
    context_summary_rows: list[dict[str, object]] = []
    failure_rows: list[dict[str, object]] = []

    for raw_pdb_id in pdb_ids:
        pdb_id = normalize_pdb_id(raw_pdb_id)
        try:
            bundle = fetch_pdbe_bundle(pdb_id, cache_dir, force=force_api)
            metadata = parse_entry_metadata(bundle, pdb_id)
            if not entry_passes_filters(metadata, max_resolution=max_resolution):
                failure_rows.append({**metadata, "pdb_id": pdb_id.upper(), "status": "skipped", "reason": "non_experimental_or_filter_failed"})
                continue
            cif_path = download_mmcif(pdb_id, mmcif_dir) if download else mmcif_path(mmcif_dir, pdb_id)
            if not cif_path.exists():
                failure_rows.append({**metadata, "pdb_id": pdb_id.upper(), "status": "skipped", "reason": "missing_mmcif_rerun_with_download"})
                continue
            for chain in parse_protein_chains(bundle, pdb_id):
                seq_len = int(chain.get("entity_length", len(str(chain.get("sequence", "")))) or 0)
                if seq_len < min_length or seq_len > max_length:
                    continue
                try:
                    result = build_chain_entry(
                        pdb_id=pdb_id,
                        chain=chain,
                        bundle=bundle,
                        metadata=metadata,
                        cif_path=cif_path,
                        out_dir=out_dir,
                        mmcif_dir=mmcif_dir,
                        assembly_dir=assembly_dir,
                        download=download,
                        k_neighbors=k_neighbors,
                        preserved_pdb_ids=preserved,
                    )
                except (StructureParseError, ValueError, FileNotFoundError) as exc:
                    failure_rows.append(
                        {
                            **metadata,
                            "pdb_id": pdb_id.upper(),
                            "chain_id": chain.get("chain_id", ""),
                            "status": "failed",
                            "reason": type(exc).__name__,
                            "error": str(exc),
                        }
                    )
                    continue
                corpus_rows.append(result.row)
                residue_rows.extend(result.residue_rows)
                context_rows.extend(result.context_rows)
                context_summary_rows.append(result.context_summary)
        except Exception as exc:  # noqa: BLE001 - batch corpus builder should continue.
            failure_rows.append(
                {
                    "pdb_id": raw_pdb_id,
                    "status": "failed",
                    "reason": type(exc).__name__,
                    "error": str(exc),
                }
            )

    corpus_rows, cluster_rows = assign_nonredundant_clusters(corpus_rows, identity_threshold=identity_threshold)
    by_chain = {str(row.get("chain_key", "")): row for row in corpus_rows}
    for row in corpus_rows:
        row["curriculum_stage"] = stage_for_corpus_row(row)
        row["heldout_benchmark_flag"] = heldout_flag(row)
        row["self_training_candidate_flag"] = self_training_candidate_flag(row)
    for cluster in cluster_rows:
        source = by_chain.get(str(cluster.get("chain_key", "")), {})
        cluster["cluster_id"] = source.get("cluster_id", cluster.get("cluster_id", ""))
        cluster["representative_selected"] = source.get("representative_selected", cluster.get("representative_selected", ""))
    context_summary_by_chain = {str(row.get("protein_id", "")): row for row in context_summary_rows}
    peg_context_rows = [
        context_summary_to_peg_row(
            row,
            context_summary_by_chain.get(str(row.get("chain_key", "")), {}),
            chunk_id=str(row.get("chain_key", "")),
        )
        for row in corpus_rows
    ]
    benchmark_rows = [row for row in corpus_rows if bool(row.get("heldout_benchmark_flag"))]
    self_training_rows = [row for row in corpus_rows if bool(row.get("self_training_candidate_flag"))]
    peg_training_examples = build_peg_training_examples(corpus_rows, context_ids=context_ids)

    write_csv(out_dir / "corpus_manifest.csv", corpus_rows)
    write_csv(out_dir / "residue_annotations.csv", residue_rows)
    write_csv(out_dir / "context_table.csv", context_rows)
    write_csv(out_dir / "context_summary.csv", context_summary_rows)
    write_csv(out_dir / "peg_context_manifest.csv", peg_context_rows)
    write_csv(out_dir / "nonredundant_clusters.csv", cluster_rows)
    write_csv(out_dir / "heldout_benchmark_manifest.csv", benchmark_rows)
    write_csv(out_dir / "self_training_candidate_pool.csv", self_training_rows)
    write_csv(out_dir / "peg_training_examples.csv", peg_training_examples)
    write_csv(out_dir / "build_failures.csv", failure_rows)
    metadata = {
        "requested_pdb_count": len(pdb_ids),
        "successful_chain_count": len(corpus_rows),
        "failure_or_skip_count": len(failure_rows),
        "nonredundant_cluster_count": len({row.get("cluster_id", "") for row in corpus_rows}),
        "representative_count": sum(bool(row.get("representative_selected")) for row in corpus_rows),
        "heldout_benchmark_count": len(benchmark_rows),
        "self_training_candidate_count": len(self_training_rows),
        "peg_training_example_count": len(peg_training_examples),
        "identity_threshold": identity_threshold,
        "max_resolution": max_resolution,
        "context_ids": list(context_ids),
        "outputs": {
            "corpus_manifest": str(out_dir / "corpus_manifest.csv"),
            "residue_annotations": str(out_dir / "residue_annotations.csv"),
            "context_table": str(out_dir / "context_table.csv"),
            "context_summary": str(out_dir / "context_summary.csv"),
            "peg_context_manifest": str(out_dir / "peg_context_manifest.csv"),
            "nonredundant_clusters": str(out_dir / "nonredundant_clusters.csv"),
            "heldout_benchmark_manifest": str(out_dir / "heldout_benchmark_manifest.csv"),
            "self_training_candidate_pool": str(out_dir / "self_training_candidate_pool.csv"),
            "peg_training_examples": str(out_dir / "peg_training_examples.csv"),
            "build_failures": str(out_dir / "build_failures.csv"),
        },
    }
    (out_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")
    return metadata


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build a PDBe/SIFTS-backed experimental PEG training corpus.")
    parser.add_argument("--pdb-id", action="append", default=[], help="PDB ID seed. May be repeated.")
    parser.add_argument("--pdb-id-file", type=Path, default=None, help="Text/CSV file with PDB IDs in the first column.")
    parser.add_argument("--query-rcsb", action="store_true", help="Harvest experimental protein entries from RCSB Search.")
    parser.add_argument("--limit", type=int, default=25, help="Maximum RCSB search hits when --query-rcsb is used.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--mmcif-dir", type=Path, default=DEFAULT_MMCIF_DIR)
    parser.add_argument("--assembly-dir", type=Path, default=DEFAULT_ASSEMBLY_DIR)
    parser.add_argument("--download", action="store_true", help="Download missing coordinate and assembly mmCIF files.")
    parser.add_argument("--force-api", action="store_true", help="Refresh cached PDBe API responses.")
    parser.add_argument("--max-resolution", type=float, default=3.0)
    parser.add_argument("--min-length", type=int, default=40)
    parser.add_argument("--max-length", type=int, default=1200)
    parser.add_argument("--identity-threshold", type=float, default=0.30)
    parser.add_argument("--k-neighbors", type=int, default=16)
    parser.add_argument("--contexts", type=str, default=",".join(DEFAULT_CONTEXTS))
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    pdb_ids = [normalize_pdb_id(value) for value in args.pdb_id]
    if args.pdb_id_file is not None:
        pdb_ids.extend(read_pdb_id_file(args.pdb_id_file))
    if args.query_rcsb:
        pdb_ids.extend(
            search_rcsb_experimental(
                limit=args.limit,
                min_resolution=args.max_resolution,
            )
        )
    pdb_ids = sorted(dict.fromkeys(pdb_ids))
    if not pdb_ids:
        raise SystemExit("No PDB IDs supplied. Use --pdb-id, --pdb-id-file, or --query-rcsb.")
    metadata = build_pdbe_experimental_corpus(
        pdb_ids=pdb_ids,
        out_dir=args.out_dir,
        cache_dir=args.cache_dir,
        mmcif_dir=args.mmcif_dir,
        assembly_dir=args.assembly_dir,
        download=args.download,
        force_api=args.force_api,
        max_resolution=args.max_resolution,
        min_length=args.min_length,
        max_length=args.max_length,
        identity_threshold=args.identity_threshold,
        k_neighbors=args.k_neighbors,
        context_ids=parse_context_ids(args.contexts),
    )
    print(
        "Done: "
        f"{metadata['successful_chain_count']} chains, "
        f"{metadata['nonredundant_cluster_count']} clusters, "
        f"{metadata['heldout_benchmark_count']} held-out, "
        f"{metadata['self_training_candidate_count']} self-training candidates. "
        f"Output: {args.out_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
