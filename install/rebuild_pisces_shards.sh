#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

FASTA="${PISCES_FASTA:-$ROOT/pisces/cullpdb_pc25.0_res0.0-2.0_noBrks_noDsdr_len40-1000_R0.25_Xray_d2026_05_28_chains3121.fasta}"
LIMIT="${PISCES_LIMIT:-0}"

if [[ ! -f "$FASTA" ]]; then
  echo "Missing PISCES snapshot: $FASTA" >&2
  echo "Run: python scripts/psibelius_assets.py fetch training-baseline" >&2
  exit 1
fi

args=(--fasta "$FASTA" --mmcif-dir data/mmcif --out-dir data/processed --download)
if [[ "$LIMIT" != "0" ]]; then args+=(--limit "$LIMIT"); fi

python scripts/preprocess_pisces.py "${args[@]}"
if [[ "$LIMIT" == "0" ]]; then
  python scripts/build_geometry_shards.py --geometry-limit 1000000000
else
  python scripts/build_geometry_shards.py --geometry-limit "$LIMIT"
fi
python scripts/build_generator_compression.py
python scripts/build_shard_grammar.py

echo "PISCES geometry records, shard atlas, compression, and grammar are complete."
