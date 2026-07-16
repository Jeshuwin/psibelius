from __future__ import annotations

import argparse
import csv
import json
import re
from dataclasses import dataclass
from pathlib import Path

from protein_ensemble.chemistry.components import AA3_TO_AA1, METALS


STANDARD_RESIDUES = set(AA3_TO_AA1)


def safe_id(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", value.strip())
    return cleaned.strip("_") or "unknown"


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


def _truthy(value: object) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def _split_semicolon(value: object) -> list[str]:
    return [item.strip() for item in str(value or "").split(";") if item.strip()]


def _load_case_study_scores(path: str | Path | None) -> dict[str, dict[str, str]]:
    if path is None:
        return {}
    rows = read_csv(path)
    return {row.get("chunk_id", ""): row for row in rows if row.get("chunk_id")}


def parameterization_reasons(row: dict[str, str]) -> list[str]:
    """Identify chemistry/context that cannot yet be simulated as-is."""

    reasons: list[str] = []
    ligands = _split_semicolon(row.get("source_ligand_types"))
    ions = _split_semicolon(row.get("source_ion_types"))
    external_chains = _split_semicolon(row.get("neighboring_external_chains_6A"))
    scope = row.get("context_scope", "")

    if ligands:
        reasons.append("ligand_parameters_required")
    if ions:
        metal_like = sorted({ion for ion in ions if ion.upper() in METALS})
        if metal_like:
            reasons.append("metal_or_ion_model_required")
        else:
            reasons.append("ion_model_required")
    if external_chains:
        reasons.append("multichain_interface_context_stripped_for_smoke")
    if _truthy(row.get("source_has_waters")):
        reasons.append("crystallographic_or_model_waters_stripped_for_smoke")
    if "hetero" in scope:
        reasons.append("hetero_context_requires_full_parameterization")

    return sorted(set(reasons))


def simulation_class(row: dict[str, str]) -> str:
    reasons = parameterization_reasons(row)
    if not reasons:
        return "protein_only_minimize_short_md"
    if any("metal" in reason or "ligand" in reason or "hetero" in reason for reason in reasons):
        return "protein_only_smoke_then_full_context_parameterization"
    return "protein_only_smoke_with_context_stripped"


def _priority_key(row: dict[str, object]) -> tuple[float, int, int, str]:
    score = float(row.get("case_study_priority_score") or 0.0)
    clean = 1 if not row.get("requires_full_context_parameterization") else 0
    xcl1 = 1 if row.get("gene_name") == "XCL1" else 0
    return (-score, -xcl1, -clean, str(row.get("job_id", "")))


def build_openmm_jobs(
    context_rows: list[dict[str, str]],
    *,
    out_dir: str | Path,
    case_study_manifest: str | Path | None = None,
    include_alphafold: bool = False,
    accessions: set[str] | None = None,
    chunk_ids: set[str] | None = None,
    gene_names: set[str] | None = None,
    limit: int | None = None,
    steps: int = 500,
    temperature_kelvin: float = 300.0,
    ph: float = 7.0,
) -> list[dict[str, object]]:
    """Create conservative OpenMM job configs from context-layer rows."""

    out_dir = Path(out_dir)
    case_studies = _load_case_study_scores(case_study_manifest)
    jobs: list[dict[str, object]] = []
    seen: set[str] = set()

    for row in context_rows:
        source = row.get("source", "")
        if source != "experimental_pdb" and not include_alphafold:
            continue
        accession = row.get("accession", "")
        chunk_id = row.get("chunk_id", "")
        gene_name = row.get("gene_name", "")
        if accessions and accession not in accessions:
            continue
        if chunk_ids and chunk_id not in chunk_ids:
            continue
        if gene_names and gene_name not in gene_names:
            continue

        cif_path = row.get("cif_path", "")
        chain_id = row.get("chain_id", "")
        context_id = row.get("context_id", "")
        if not cif_path or not chain_id or not context_id:
            continue
        if context_id in seen:
            continue
        seen.add(context_id)

        job_id = f"{safe_id(context_id)}_protein_smoke"
        case_row = case_studies.get(chunk_id, {})
        reasons = parameterization_reasons(row)
        requires_parameterization = bool(reasons)
        prepared_pdb = out_dir / "prepared_pdb" / f"{job_id}.pdb"
        run_dir = out_dir / "runs" / job_id
        config_path = out_dir / "jobs" / f"{job_id}.json"

        job: dict[str, object] = {
            "job_id": job_id,
            "context_id": context_id,
            "chunk_id": chunk_id,
            "accession": accession,
            "gene_name": gene_name,
            "protein_name": row.get("protein_name", ""),
            "source": source,
            "context_scope": row.get("context_scope", ""),
            "structure_id": row.get("structure_id", ""),
            "chain_id": chain_id,
            "cif_path": cif_path,
            "geometry_npz": row.get("geometry_npz", ""),
            "prepared_pdb_path": str(prepared_pdb),
            "run_dir": str(run_dir),
            "config_path": str(config_path),
            "simulation_class": simulation_class(row),
            "requires_full_context_parameterization": requires_parameterization,
            "parameterization_reasons": ";".join(reasons),
            "protein_only_smoke_supported": True,
            "forcefield": "amber14-all.xml",
            "water_model": "amber14/tip3pfb.xml",
            "nonbonded_method": "NoCutoff",
            "constraints": "HBonds",
            "temperature_kelvin": temperature_kelvin,
            "ph": ph,
            "steps": steps,
            "time_step_ps": 0.002,
            "friction_per_ps": 1.0,
            "minimize_max_iterations": 100,
            "platform": "CPU",
            "target_note": (
                "First-pass protein-only OpenMM smoke job; full context ligands, metals, waters, "
                "and partner chains are intentionally stripped until parameterized."
            ),
            "case_study_priority_score": case_row.get("experimental_priority_score", ""),
            "case_study_priority_tier": case_row.get("priority_tier", ""),
            "nearby_ligands_6A": row.get("nearby_ligands_6A", ""),
            "nearby_ions_6A": row.get("nearby_ions_6A", ""),
            "neighboring_external_chains_6A": row.get("neighboring_external_chains_6A", ""),
        }
        jobs.append(job)

    jobs.sort(key=_priority_key)
    if limit is not None:
        jobs = jobs[:limit]
    return jobs


@dataclass(frozen=True)
class PdbWriteSummary:
    atom_count: int
    residue_count: int
    skipped_residue_count: int
    source_model_index: int


def _import_gemmi():
    try:
        import gemmi  # type: ignore
    except ImportError as exc:
        raise RuntimeError("gemmi is required to prepare PDB files from mmCIF inputs.") from exc
    return gemmi


def _atom_altloc(atom) -> str:
    altloc = str(getattr(atom, "altloc", "") or "").strip()
    return "" if altloc == "\x00" else altloc


def _format_atom_name(atom_name: str, element: str) -> str:
    atom_name = atom_name.strip()
    element = element.strip()
    if len(atom_name) < 4 and len(element) == 1 and not atom_name.startswith(element):
        return f" {atom_name:<3}"
    return f"{atom_name:<4}"[:4]


def _residue_number(residue, fallback: int) -> int:
    seqid = getattr(residue, "seqid", None)
    number = getattr(seqid, "num", None) if seqid is not None else None
    return int(number) if number is not None else fallback


def _insertion_code(residue) -> str:
    seqid = getattr(residue, "seqid", None)
    icode = str(getattr(seqid, "icode", "") or "").strip() if seqid is not None else ""
    return "" if icode == "\x00" else icode[:1]


def write_standard_protein_pdb(
    cif_path: str | Path,
    chain_id: str,
    out_pdb: str | Path,
    *,
    model_index: int = 0,
) -> PdbWriteSummary:
    """Write a standard-residue, protein-only PDB for an OpenMM smoke run."""

    gemmi = _import_gemmi()
    structure = gemmi.read_structure(str(cif_path))
    if len(structure) <= model_index:
        raise ValueError(f"Model index {model_index} is unavailable in {cif_path}")

    source_chain = None
    for chain in structure[model_index]:
        if str(chain.name) == chain_id:
            source_chain = chain
            break
    if source_chain is None:
        available = ", ".join(str(chain.name) for chain in structure[model_index])
        raise ValueError(f"Chain {chain_id!r} not found in {cif_path}; available chains: {available}")

    out_pdb = Path(out_pdb)
    out_pdb.parent.mkdir(parents=True, exist_ok=True)
    pdb_chain_id = (chain_id.strip() or "A")[:1]
    atom_serial = 1
    residue_count = 0
    skipped_residue_count = 0
    lines: list[str] = []

    for residue_index, residue in enumerate(source_chain, start=1):
        resname = residue.name.upper().strip()
        if resname not in STANDARD_RESIDUES:
            skipped_residue_count += 1
            continue

        atoms_for_residue = []
        for atom in residue:
            altloc = _atom_altloc(atom)
            if altloc not in {"", "A"}:
                continue
            element = str(getattr(atom.element, "name", "") or "").strip().upper()
            if element in {"H", "D"}:
                continue
            atoms_for_residue.append((atom, element))
        if not atoms_for_residue:
            skipped_residue_count += 1
            continue

        residue_count += 1
        resseq = _residue_number(residue, residue_index)
        icode = _insertion_code(residue)
        for atom, element in atoms_for_residue:
            atom_name = _format_atom_name(atom.name, element)
            occupancy = float(getattr(atom, "occ", 1.0) or 1.0)
            bfactor = float(getattr(atom, "b_iso", 0.0) or 0.0)
            lines.append(
                f"ATOM  {atom_serial:5d} {atom_name} {resname:>3} {pdb_chain_id}"
                f"{resseq:4d}{icode:1s}   "
                f"{float(atom.pos.x):8.3f}{float(atom.pos.y):8.3f}{float(atom.pos.z):8.3f}"
                f"{occupancy:6.2f}{bfactor:6.2f}          {element:>2s}\n"
            )
            atom_serial += 1

    if not lines:
        raise ValueError(f"No standard protein atoms were written for {cif_path} chain {chain_id}")

    lines.append("TER\n")
    lines.append("END\n")
    out_pdb.write_text("".join(lines), encoding="ascii")
    return PdbWriteSummary(
        atom_count=atom_serial - 1,
        residue_count=residue_count,
        skipped_residue_count=skipped_residue_count,
        source_model_index=model_index,
    )


def write_job_configs(out_dir: str | Path, jobs: list[dict[str, object]], *, prepare_pdbs: bool = False) -> None:
    out_dir = Path(out_dir)
    job_dir = out_dir / "jobs"
    job_dir.mkdir(parents=True, exist_ok=True)

    for job in jobs:
        if prepare_pdbs:
            summary = write_standard_protein_pdb(
                str(job["cif_path"]),
                str(job["chain_id"]),
                str(job["prepared_pdb_path"]),
            )
            job["prepared_atom_count"] = summary.atom_count
            job["prepared_residue_count"] = summary.residue_count
            job["prepared_skipped_residue_count"] = summary.skipped_residue_count
        config_path = Path(str(job["config_path"]))
        config_path.parent.mkdir(parents=True, exist_ok=True)
        config_path.write_text(json.dumps(job, indent=2, sort_keys=True), encoding="utf-8")

    write_csv(out_dir / "openmm_job_manifest.csv", jobs)
    metadata = {
        "job_count": len(jobs),
        "prepared_pdbs": prepare_pdbs,
        "note": (
            "Jobs are protein-only OpenMM smoke runs. Full biological context with ligands, metals, "
            "waters, modified residues, or partner chains is flagged for explicit parameterization."
        ),
    }
    (out_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")


def _parse_set(values: list[str] | None) -> set[str] | None:
    if not values:
        return None
    parsed = {item.strip() for value in values for item in value.split(",") if item.strip()}
    return parsed or None


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Plan protein-only OpenMM smoke jobs from Psibelius context manifests.")
    parser.add_argument(
        "--context-manifest",
        action="append",
        type=Path,
        default=None,
        help="Context manifest(s) from the candidate context layer.",
    )
    parser.add_argument("--case-study-manifest", type=Path, default=Path("data/psibelius_case_studies/case_study_manifest.csv"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/openmm_jobs"))
    parser.add_argument("--include-alphafold", action="store_true")
    parser.add_argument("--accession", action="append", default=None)
    parser.add_argument("--chunk-id", action="append", default=None)
    parser.add_argument("--gene-name", action="append", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--temperature-kelvin", type=float, default=300.0)
    parser.add_argument("--ph", type=float, default=7.0)
    parser.add_argument("--prepare-pdbs", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    manifests = args.context_manifest or [
        Path("data/human_candidate_context_experimental_expanded/candidate_context_manifest.csv"),
        Path("data/human_candidate_context_calibration_v2/candidate_context_manifest.csv"),
    ]
    context_rows: list[dict[str, str]] = []
    for manifest in manifests:
        context_rows.extend(read_csv(manifest))

    jobs = build_openmm_jobs(
        context_rows,
        out_dir=args.out_dir,
        case_study_manifest=args.case_study_manifest,
        include_alphafold=args.include_alphafold,
        accessions=_parse_set(args.accession),
        chunk_ids=_parse_set(args.chunk_id),
        gene_names=_parse_set(args.gene_name),
        limit=args.limit,
        steps=args.steps,
        temperature_kelvin=args.temperature_kelvin,
        ph=args.ph,
    )
    write_job_configs(args.out_dir, jobs, prepare_pdbs=args.prepare_pdbs)
    print(f"Done: planned {len(jobs)} OpenMM protein-only smoke jobs. Output: {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
