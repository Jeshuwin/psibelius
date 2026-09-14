"""Prepare deterministic PDBe/mmCIF corpus shards for PEG 1.0.

This only selects experimental PDB entries and writes small ID files.  Geometry and
annotations are built by the existing ``pdbe_experimental`` worker so a 10k corpus
can be resumed shard-by-shard on a workstation or Slurm cluster.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path


def stable_hash(value: object) -> int:
    """Keep planning dependency-free; geometry compilation imports NumPy later."""

    return int(hashlib.sha1(str(value).encode("utf-8")).hexdigest()[:12], 16)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def number(value: object, default: float = math.inf) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return default
    return parsed if math.isfinite(parsed) else default


def select_experimental_ids(rows: list[dict[str, str]], *, target: int, max_resolution: float) -> list[str]:
    selected: list[str] = []
    seen: set[str] = set()
    # Stable diversity-oriented order avoids selecting only early archive IDs.
    candidates = sorted(rows, key=lambda row: stable_hash(row.get("pdb_id", "")))
    for row in candidates:
        pdb_id = str(row.get("pdb_id", "")).upper()
        method = str(row.get("experimental_method", "")).lower()
        if len(pdb_id) != 4 or pdb_id in seen or "x-ray" not in method:
            continue
        if number(row.get("resolution")) > max_resolution or number(row.get("polymer_count"), 0.0) <= 0:
            continue
        selected.append(pdb_id)
        seen.add(pdb_id)
        if target and len(selected) >= target:
            break
    return selected


def build_plan(*, index_path: Path, out_dir: Path, target: int, shard_size: int, max_resolution: float) -> dict[str, object]:
    out_dir.mkdir(parents=True, exist_ok=True)
    selected = select_experimental_ids(read_csv(index_path), target=target, max_resolution=max_resolution)
    shard_paths: list[str] = []
    for shard_index, start in enumerate(range(0, len(selected), shard_size), start=1):
        path = out_dir / "pdb_id_shards" / f"pdb_ids_{shard_index:04d}.txt"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(selected[start : start + shard_size]) + "\n", encoding="utf-8")
        shard_paths.append(str(path))
    commands = [
        "# Run one worker per shard. Each worker writes a resumable PDBe/mmCIF geometry shard.",
        "for ids in data/peg_coordinate_build_plan/pdb_id_shards/*.txt; do",
        "  name=$(basename \"$ids\" .txt)",
        "  python -m protein_ensemble.corpus.pdbe_experimental \\",
        "    --pdb-id-file \"$ids\" \\",
        "    --out-dir \"data/peg_coordinate_source_shards/$name\" \\",
        "    --mmcif-dir data/mmcif \\",
        "    --assembly-dir data/assemblies \\",
        "    --cache-dir data/pdbe_cache \\",
        f"    --max-resolution {max_resolution} --identity-threshold 0.25",
        "done",
        "# After all workers succeed, compile their geometry records into PEG 1.0 labels.",
        "sources=()",
        "for source in data/peg_coordinate_source_shards/*; do sources+=(--source-dir \"$source\"); done",
        "python scripts/build_coordinate_ensemble_corpus.py --out-dir data/peg_coordinate_training_corpus \"${sources[@]}\"",
    ]
    (out_dir / "run_coordinate_corpus_shards.sh").write_text("\n".join(commands) + "\n", encoding="utf-8")
    metadata = {"selected_pdb_entries": len(selected), "shard_count": len(shard_paths), "shard_size": shard_size, "max_resolution": max_resolution, "pdb_id_shards": shard_paths, "worker_script": str(out_dir / "run_coordinate_corpus_shards.sh")}
    (out_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return metadata


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prepare nonredundant experimental mmCIF worker shards for PEG 1.0.")
    parser.add_argument("--index", type=Path, default=Path("data/pdb/index/pdb_metadata_index.csv"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/peg_coordinate_build_plan"))
    parser.add_argument("--target", type=int, default=10000)
    parser.add_argument("--shard-size", type=int, default=250)
    parser.add_argument("--max-resolution", type=float, default=2.5)
    args = parser.parse_args(argv)
    print(json.dumps(build_plan(index_path=args.index, out_dir=args.out_dir, target=args.target, shard_size=args.shard_size, max_resolution=args.max_resolution), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
