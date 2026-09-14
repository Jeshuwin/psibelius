"""Prepare a compact, controlled ColabFold screen for the XRCC1 1--69 anchor fragment."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path


PILOT_IDS = (
    "XRCC1_wild_type_WT",
    "XRCC1_anchor_single_conservative_A36V",
    "XRCC1_anchor_single_conservative_G64A",
    "XRCC1_anchor_pair_conservative_A36V_G64A",
    "XRCC1_anchor_single_strong_A36D",
    "XRCC1_anchor_single_strong_G64P",
    "XRCC1_nearby_control_conservative_K37R",
    "XRCC1_nearby_control_conservative_F67Y",
)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_unix(path: Path, text: str) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mutagenesis-dir", type=Path, default=Path("data/peg_anchor_mutagenesis"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/peg_anchor_mutagenesis/xrcc1_anchor_pilot"))
    args = parser.parse_args()

    candidates = {row["variant_id"]: row for row in read_csv(args.mutagenesis_dir / "anchor_mutagenesis_candidates.csv")}
    missing = [variant_id for variant_id in PILOT_IDS if variant_id not in candidates]
    if missing:
        raise SystemExit(f"Missing expected XRCC1 pilot variants: {', '.join(missing)}")

    rows = [candidates[variant_id] for variant_id in PILOT_IDS]
    if any(row["sequence_length"] != "69" for row in rows):
        raise SystemExit("Pilot is defined only for the XRCC1 1-69 anchor fragment.")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    fasta = args.out_dir / "xrcc1_anchor_pilot.fasta"
    with fasta.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(f">{row['variant_id']}|XRCC1_fragment_1_69|{row['mutation_class']}\n")
            handle.write(f"{row['mutant_sequence']}\n")
    write_csv(args.out_dir / "xrcc1_anchor_pilot_manifest.csv", rows)

    command = args.out_dir / "run_xrcc1_anchor_pilot.sh"
    write_unix(
        command,
        """#!/usr/bin/env bash
set -euo pipefail

PEG_ROOT="${PEG_ROOT:-/mnt/d/jeshuwin_plm}"
PILOT_DIR="$PEG_ROOT/data/peg_anchor_mutagenesis/xrcc1_anchor_pilot"
OUT_DIR="${OUT_DIR:-$PILOT_DIR/colabfold_predictions}"

mkdir -p "$OUT_DIR"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION="${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.70}"
export TF_FORCE_GPU_ALLOW_GROWTH=true

colabfold_batch \\
  --msa-mode single_sequence \\
  --model-type alphafold2_ptm \\
  --num-models "${NUM_MODELS:-1}" \\
  --num-seeds "${NUM_SEEDS:-1}" \\
  --num-recycle "${NUM_RECYCLE:-1}" \\
  "$PILOT_DIR/xrcc1_anchor_pilot.fasta" "$OUT_DIR"
""",
    )
    smoke_fasta = args.out_dir / "xrcc1_anchor_smoke.fasta"
    wt = candidates["XRCC1_wild_type_WT"]
    write_unix(smoke_fasta, f">{wt['variant_id']}|XRCC1_fragment_1_69|smoke_test\n{wt['mutant_sequence']}\n")
    smoke_command = args.out_dir / "run_xrcc1_anchor_smoke.sh"
    write_unix(
        smoke_command,
        """#!/usr/bin/env bash
set -euo pipefail

PEG_ROOT="${PEG_ROOT:-/mnt/d/jeshuwin_plm}"
PILOT_DIR="$PEG_ROOT/data/peg_anchor_mutagenesis/xrcc1_anchor_pilot"
OUT_DIR="${OUT_DIR:-$PILOT_DIR/colabfold_smoke_wt}"

mkdir -p "$OUT_DIR"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION="${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.50}"
export TF_FORCE_GPU_ALLOW_GROWTH=true

# Deliberately minimal: establish whether the ColabFold runtime itself is stable.
colabfold_batch \\
  --msa-mode single_sequence \\
  --model-type alphafold2_ptm \\
  --num-models 1 \\
  --num-seeds 1 \\
  --num-recycle 1 \\
  "$PILOT_DIR/xrcc1_anchor_smoke.fasta" "$OUT_DIR"
""",
    )
    analysis = """# XRCC1 1-69 Anchor Pilot\n\n## Scope\n\nThis is a model-based perturbation screen of the XRCC1 N-terminal 1-69 fragment represented by 1XNT chain A and 3K75 chain B. It does not test full-length XRCC1, Arg399Gln, or a physical thermodynamic transition.\n\n## Design\n\n- Wild type: baseline.\n- A36V and G64A: conservative mutations at the top 36-64 transition-anchor pair.\n- A36V/G64A: pair perturbation.\n- A36D and G64P: disruptive anchor mutations.\n- K37R and F67Y: nearby conservative controls.\n\n## Predeclared interpretation\n\nA candidate anchor effect requires a reproducible shift relative to wild type that exceeds both nearby controls in local 30-69 geometry, shard assignment, and ensemble spread. Lower confidence alone is evidence of destabilization, not a transition-anchor result.\n\nThe run uses 2 models x 4 dropout seeds for 8 sequences (64 predictions). It is a small GPU screen; with weights already cached, an RTX 6000 Ada should handle it comfortably.\n"""
    write_unix(args.out_dir / "analysis_plan.md", analysis)
    metadata = {
        "protein": "XRCC1",
        "scope": "N-terminal fragment 1-69 only",
        "variants": len(rows),
        "predictions": "8 variants x 2 models x 4 dropout seeds = 64",
        "fasta": str(fasta).replace("\\", "/"),
        "command": str(command).replace("\\", "/"),
        "smoke_command": str(smoke_command).replace("\\", "/"),
    }
    write_unix(args.out_dir / "run_metadata.json", json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
