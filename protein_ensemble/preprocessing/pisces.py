from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

from protein_ensemble.preprocessing.download import download_mmcif, mmcif_path
from protein_ensemble.preprocessing.fasta import PiscesRecord, read_pisces_fasta
from protein_ensemble.preprocessing.records import build_chain_record


def _select_records(
    records: list[PiscesRecord],
    *,
    chains: set[str] | None,
    limit: int | None,
) -> list[PiscesRecord]:
    selected: Iterable[PiscesRecord] = records
    if chains:
        normalized = {chain.upper() for chain in chains}
        selected = [record for record in selected if record.pdb_chain.upper() in normalized]
    selected = list(selected)
    if limit is not None:
        selected = selected[:limit]
    return selected


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Preprocess PISCES FASTA chains into backbone geometry tensor records."
    )
    parser.add_argument("--fasta", required=True, type=Path, help="PISCES FASTA file.")
    parser.add_argument("--mmcif-dir", required=True, type=Path, help="Directory for mmCIF files.")
    parser.add_argument("--out-dir", required=True, type=Path, help="Directory for .npz outputs.")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Output JSONL manifest. Defaults to <out-dir>/manifest.jsonl.",
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="Download missing mmCIF files from RCSB.",
    )
    parser.add_argument(
        "--force-download",
        action="store_true",
        help="Redownload mmCIF files even when present.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Regenerate .npz records that already exist.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Process only the first N selected records.",
    )
    parser.add_argument(
        "--chain",
        action="append",
        default=None,
        help="Process a specific PISCES PDBchain token. May be repeated.",
    )
    parser.add_argument(
        "--k-neighbors",
        type=int,
        default=16,
        help="Number of CA nearest-neighbor graph edges per residue.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    records = read_pisces_fasta(args.fasta)
    selected = _select_records(
        records,
        chains=set(args.chain) if args.chain else None,
        limit=args.limit,
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.mmcif_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.manifest or args.out_dir / "manifest.jsonl"

    counts = {"success": 0, "skipped": 0, "failed": 0}
    with manifest_path.open("w", encoding="utf-8") as manifest:
        for index, record in enumerate(selected, start=1):
            out_path = args.out_dir / f"{record.pdb_chain}.npz"
            manifest_entry: dict[str, object] = {
                "pdb_chain": record.pdb_chain,
                "pdb_id": record.pdb_id,
                "chain_id": record.chain_id,
                "sequence_length": len(record.sequence),
                "out_path": str(out_path),
            }

            try:
                if out_path.exists() and not args.force:
                    manifest_entry["status"] = "skipped"
                    manifest_entry["reason"] = "output_exists"
                    counts["skipped"] += 1
                else:
                    cif_path = mmcif_path(args.mmcif_dir, record.pdb_id)
                    if args.download or args.force_download:
                        cif_path = download_mmcif(
                            record.pdb_id,
                            args.mmcif_dir,
                            force=args.force_download,
                        )
                    elif not cif_path.exists():
                        raise FileNotFoundError(
                            f"Missing {cif_path}; rerun with --download to fetch it."
                        )

                    metadata = build_chain_record(
                        record,
                        cif_path,
                        out_path,
                        k_neighbors=args.k_neighbors,
                    )
                    manifest_entry["status"] = "success"
                    manifest_entry["length"] = metadata["length"]
                    manifest_entry["warnings"] = metadata["warnings"]
                    counts["success"] += 1
            except Exception as exc:  # noqa: BLE001 - manifest should capture batch failures.
                manifest_entry["status"] = "failed"
                manifest_entry["error_type"] = type(exc).__name__
                manifest_entry["error"] = str(exc)
                counts["failed"] += 1

            manifest.write(json.dumps(manifest_entry, sort_keys=True) + "\n")
            print(
                f"[{index}/{len(selected)}] {record.pdb_chain} "
                f"{manifest_entry['status']}"
            )

    print(
        "Done: "
        f"{counts['success']} success, "
        f"{counts['skipped']} skipped, "
        f"{counts['failed']} failed. "
        f"Manifest: {manifest_path}"
    )
    return 0 if counts["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())

