from __future__ import annotations

import argparse
import json
from pathlib import Path

from protein_ensemble.corpus.pdbe_experimental import (
    DEFAULT_ASSEMBLY_DIR,
    DEFAULT_CACHE_DIR,
    DEFAULT_CONTEXTS,
    DEFAULT_MMCIF_DIR,
    build_pdbe_experimental_corpus,
    normalize_pdb_id,
    parse_context_ids,
    read_pdb_id_file,
    search_rcsb_experimental,
    write_csv,
)


DEFAULT_ATLAS_OUT = Path("data/psibelius_experimental_atlas")
DEFAULT_ATLAS_CACHE = Path("data/pdbe_cache")
NEAR_TERM_TARGET = 10_000
MEDIUM_TERM_TARGET = 50_000
LONG_TERM_TARGET = 100_000

CURATED_SEED_SETS: dict[str, tuple[tuple[str, str, str], ...]] = {
    "starter": (
        ("1cbs", "protein_ligand", "CRABP2 retinoic-acid binding protein with ligand context"),
        ("1ubq", "stable_control", "Ubiquitin compact stable control"),
        ("2ptc", "protein_interface_ion", "Trypsin-inhibitor complex with calcium context"),
        ("4hhb", "heme_oligomer", "Hemoglobin oxygenated tetramer with heme context"),
        ("1a3n", "heme_oligomer", "Deoxy hemoglobin tetramer with heme context"),
    ),
    "hard": (
        ("2n0a", "fold_switcher", "Known fold-switcher benchmark state"),
        ("5k5g", "fold_switcher", "Known fold-switcher benchmark state"),
        ("2oug", "rfah_fold_switcher", "RfaH alternate fold state"),
        ("6c6s", "rfah_fold_switcher", "RfaH alternate fold state"),
        ("2hdm", "xcl1_fold_switcher", "XCL1 lymphotactin state"),
        ("2jp1", "xcl1_fold_switcher", "XCL1 lymphotactin state"),
        ("2n54", "xcl1_fold_switcher", "XCL1 lymphotactin state"),
        ("1igt", "antibody_like", "Immunoglobulin/antibody-like benchmark seed"),
        ("1hzh", "antibody_like", "Antibody-like benchmark seed"),
        ("1taq", "thermophile", "Thermus aquaticus polymerase/extremophile seed"),
        ("1qf6", "pyrococcus", "Pyrococcus/extremophile seed"),
        ("1aor", "sulfolobus", "Sulfolobus/acidophile-like seed"),
        ("1c3w", "halophile", "Halophile membrane-protein seed"),
    ),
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


def seed_rows(seed_sets: tuple[str, ...]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    seen: set[str] = set()
    for seed_set in seed_sets:
        for pdb_id, category, reason in CURATED_SEED_SETS.get(seed_set, ()):
            pdb_id = normalize_pdb_id(pdb_id)
            if pdb_id in seen:
                continue
            seen.add(pdb_id)
            rows.append(
                {
                    "pdb_id": pdb_id.upper(),
                    "seed_set": seed_set,
                    "seed_category": category,
                    "reason": reason,
                }
            )
    return rows


def build_seed_list(
    *,
    seed_sets: tuple[str, ...],
    extra_pdb_ids: tuple[str, ...] = (),
    pdb_id_file: Path | None = None,
    query_rcsb: bool = False,
    rcsb_limit: int = 0,
    max_resolution: float | None = 3.0,
) -> tuple[list[str], list[dict[str, object]]]:
    rows = seed_rows(seed_sets)
    for pdb_id in extra_pdb_ids:
        rows.append(
            {
                "pdb_id": normalize_pdb_id(pdb_id).upper(),
                "seed_set": "manual",
                "seed_category": "manual",
                "reason": "manual CLI seed",
            }
        )
    if pdb_id_file is not None:
        for pdb_id in read_pdb_id_file(pdb_id_file):
            rows.append(
                {
                    "pdb_id": normalize_pdb_id(pdb_id).upper(),
                    "seed_set": "file",
                    "seed_category": "file",
                    "reason": str(pdb_id_file),
                }
            )
    if query_rcsb and rcsb_limit > 0:
        for pdb_id in search_rcsb_experimental(limit=rcsb_limit, min_resolution=max_resolution):
            rows.append(
                {
                    "pdb_id": normalize_pdb_id(pdb_id).upper(),
                    "seed_set": "rcsb_experimental_query",
                    "seed_category": "experimental_protein",
                    "reason": f"RCSB experimental protein query limit={rcsb_limit}",
                }
            )
    deduped: dict[str, dict[str, object]] = {}
    for row in rows:
        deduped.setdefault(str(row["pdb_id"]).upper(), row)
    ordered_rows = sorted(deduped.values(), key=lambda row: str(row["pdb_id"]))
    return [str(row["pdb_id"]).lower() for row in ordered_rows], ordered_rows


def write_scale_plan(out_dir: Path, *, requested_pdb_count: int, context_ids: tuple[str, ...]) -> None:
    plan = {
        "near_term_target_structures": NEAR_TERM_TARGET,
        "medium_term_target_structures": MEDIUM_TERM_TARGET,
        "long_term_target_structures": LONG_TERM_TARGET,
        "current_requested_pdb_count": requested_pdb_count,
        "context_ids": list(context_ids),
        "scale_commands": {
            "near_term_10k": (
                "python -m protein_ensemble.corpus.experimental_atlas "
                "--query-rcsb --rcsb-limit 10000 --seed-set starter --seed-set hard "
                "--out-dir data/psibelius_experimental_atlas --download"
            ),
            "medium_50k": (
                "python -m protein_ensemble.corpus.experimental_atlas "
                "--query-rcsb --rcsb-limit 50000 --seed-set starter --seed-set hard "
                "--out-dir data/psibelius_experimental_atlas --download"
            ),
        },
        "notes": [
            "PDBe/SIFTS supplies annotations; Psibelius owns non-redundant clustering.",
            "The context IDs are imprints for ranking/occupancy, not MD simulation temperatures or pressures.",
            "Run in batches if network/API throughput becomes the bottleneck.",
        ],
    }
    (out_dir / "atlas_scale_plan.json").write_text(json.dumps(plan, indent=2, sort_keys=True), encoding="utf-8")


def build_experimental_atlas(
    *,
    out_dir: Path = DEFAULT_ATLAS_OUT,
    cache_dir: Path = DEFAULT_ATLAS_CACHE,
    mmcif_dir: Path = DEFAULT_MMCIF_DIR,
    assembly_dir: Path = DEFAULT_ASSEMBLY_DIR,
    seed_sets: tuple[str, ...] = ("starter",),
    extra_pdb_ids: tuple[str, ...] = (),
    pdb_id_file: Path | None = None,
    query_rcsb: bool = False,
    rcsb_limit: int = 0,
    download: bool = False,
    force_api: bool = False,
    max_resolution: float | None = 3.0,
    min_length: int = 40,
    max_length: int = 1200,
    identity_threshold: float = 0.30,
    k_neighbors: int = 16,
    context_ids: tuple[str, ...] = ATLAS_CONTEXTS,
    dry_run: bool = False,
) -> dict[str, object]:
    pdb_ids, seed_manifest = build_seed_list(
        seed_sets=seed_sets,
        extra_pdb_ids=extra_pdb_ids,
        pdb_id_file=pdb_id_file,
        query_rcsb=query_rcsb,
        rcsb_limit=rcsb_limit,
        max_resolution=max_resolution,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(out_dir / "atlas_seed_manifest.csv", seed_manifest)
    write_scale_plan(out_dir, requested_pdb_count=len(pdb_ids), context_ids=context_ids)
    if dry_run:
        metadata = {
            "dry_run": True,
            "requested_pdb_count": len(pdb_ids),
            "seed_manifest": str(out_dir / "atlas_seed_manifest.csv"),
            "atlas_scale_plan": str(out_dir / "atlas_scale_plan.json"),
        }
        (out_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")
        return metadata
    metadata = build_pdbe_experimental_corpus(
        pdb_ids=pdb_ids,
        out_dir=out_dir,
        cache_dir=cache_dir,
        mmcif_dir=mmcif_dir,
        assembly_dir=assembly_dir,
        download=download,
        force_api=force_api,
        max_resolution=max_resolution,
        min_length=min_length,
        max_length=max_length,
        identity_threshold=identity_threshold,
        k_neighbors=k_neighbors,
        context_ids=context_ids,
    )
    metadata = {
        **metadata,
        "atlas_out_dir": str(out_dir),
        "seed_manifest": str(out_dir / "atlas_seed_manifest.csv"),
        "atlas_scale_plan": str(out_dir / "atlas_scale_plan.json"),
        "seed_sets": list(seed_sets),
        "query_rcsb": query_rcsb,
        "rcsb_limit": rcsb_limit,
    }
    (out_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")
    return metadata


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build the Psibelius Experimental Atlas from PDB/mmCIF + PDBe/SIFTS.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_ATLAS_OUT)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_ATLAS_CACHE)
    parser.add_argument("--mmcif-dir", type=Path, default=DEFAULT_MMCIF_DIR)
    parser.add_argument("--assembly-dir", type=Path, default=DEFAULT_ASSEMBLY_DIR)
    parser.add_argument("--seed-set", action="append", default=["starter"], choices=sorted(CURATED_SEED_SETS))
    parser.add_argument("--pdb-id", action="append", default=[])
    parser.add_argument("--pdb-id-file", type=Path, default=None)
    parser.add_argument("--query-rcsb", action="store_true")
    parser.add_argument("--rcsb-limit", type=int, default=0)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--force-api", action="store_true")
    parser.add_argument("--max-resolution", type=float, default=3.0)
    parser.add_argument("--min-length", type=int, default=40)
    parser.add_argument("--max-length", type=int, default=1200)
    parser.add_argument("--identity-threshold", type=float, default=0.30)
    parser.add_argument("--k-neighbors", type=int, default=16)
    parser.add_argument("--contexts", type=str, default=",".join(ATLAS_CONTEXTS))
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    metadata = build_experimental_atlas(
        out_dir=args.out_dir,
        cache_dir=args.cache_dir,
        mmcif_dir=args.mmcif_dir,
        assembly_dir=args.assembly_dir,
        seed_sets=tuple(args.seed_set),
        extra_pdb_ids=tuple(args.pdb_id),
        pdb_id_file=args.pdb_id_file,
        query_rcsb=args.query_rcsb,
        rcsb_limit=args.rcsb_limit,
        download=args.download,
        force_api=args.force_api,
        max_resolution=args.max_resolution,
        min_length=args.min_length,
        max_length=args.max_length,
        identity_threshold=args.identity_threshold,
        k_neighbors=args.k_neighbors,
        context_ids=parse_context_ids(args.contexts) or DEFAULT_CONTEXTS,
        dry_run=args.dry_run,
    )
    if metadata.get("dry_run"):
        print(f"Dry run: {metadata['requested_pdb_count']} PDB IDs planned. Output: {args.out_dir}")
    else:
        print(
            "Done: "
            f"{metadata['successful_chain_count']} chains, "
            f"{metadata['nonredundant_cluster_count']} clusters, "
            f"{metadata['peg_training_example_count']} PEG examples. "
            f"Output: {args.out_dir}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
