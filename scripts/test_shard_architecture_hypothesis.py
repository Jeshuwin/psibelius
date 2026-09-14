"""Test whether structure-profile metrics separate internal from cross-design pairs."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from protein_ensemble.benchmarks.architecture_hypothesis import exact_separation_test


METRICS = {
    "sse_type_order_similarity": True,
    "sse_order_similarity": True,
    "ramapath_shard_similarity": True,
    "continuous_shard_similarity": True,
    "contact_topology_similarity": True,
    "torsion_similarity": True,
    "tm_like": True,
    "rmsd_ca": False,
}


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cross", type=Path, required=True)
    parser.add_argument("--within", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cross_rows, within_rows = read_rows(args.cross), read_rows(args.within)
    results = []
    for metric, higher_is_better in METRICS.items():
        cross = [float(row[metric]) for row in cross_rows]
        within = [float(row[metric]) for row in within_rows]
        result = exact_separation_test(within, cross, higher_is_better=higher_is_better)
        results.append(
            {
                "metric": metric,
                "expected_within_relation": "higher" if higher_is_better else "lower",
                **result,
            }
        )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    fields = list(results[0])
    with (args.out_dir / "shard_architecture_hypothesis_test.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(results)
    lines = [
        "# Shard Architecture Hypothesis Test",
        "",
        "This is a descriptive exact permutation calculation contrasting three 7DKK crystal-copy pairs with four 9BK5-A vs 7DKK cross-design pairs. The rows are not independent biological samples; the p-values quantify rank separation in this small control only.",
        "",
        "| metric | within mean | cross mean | favorable difference | exact one-sided p |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in results:
        lines.append(
            "| {metric} | {within_mean:.3f} | {cross_mean:.3f} | {favourable_difference:.3f} | {exact_one_sided_p:.4f} |".format(**row)
        )
    lines.extend([
        "",
        "A metric is promising here only if it separates the internal structural copies from the cross-design comparison while preserving an interpretable definition. Independent proteins and predeclared negative controls are required before statistical inference or weight selection.",
    ])
    (args.out_dir / "shard_architecture_hypothesis_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {len(results)} metric tests to {args.out_dir}")


if __name__ == "__main__":
    main()
