"""Run the flexible structural-architecture prototype on local mmCIF files."""

from __future__ import annotations

import argparse
from pathlib import Path

from protein_ensemble.benchmarks.architecture_similarity import (
    build_report,
    compare_mmcif_chains,
    write_comparison,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--reference-id", required=True)
    parser.add_argument("--reference-chain", required=True)
    parser.add_argument("--mobile", type=Path, required=True)
    parser.add_argument("--mobile-id", required=True)
    parser.add_argument("--mobile-chains", required=True, help="Comma-separated chain IDs")
    parser.add_argument("--out-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    chains = [chain.strip() for chain in args.mobile_chains.split(",") if chain.strip()]
    results = []
    alignments = {}
    for chain in chains:
        result, alignment = compare_mmcif_chains(
            args.reference,
            args.reference_id,
            args.reference_chain,
            args.mobile,
            args.mobile_id,
            chain,
        )
        results.append(result)
        alignments[f"{result['reference']}_vs_{result['mobile']}"] = alignment
    write_comparison(args.out_dir, results, alignments)
    build_report(
        results,
        args.out_dir,
        "Inputs: 9BK5 chain A (designed LNG binder) and each deposited 7DKK crystal-copy chain. Files were read from the local mmCIF archive; no biological assembly-wide comparison was performed.",
    )
    print(f"Wrote {len(results)} comparisons to {args.out_dir}")


if __name__ == "__main__":
    main()
