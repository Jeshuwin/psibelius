"""Audit whether observed state transitions support an empirical shard groupoid."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from protein_ensemble.benchmarks.shard_groupoid import arrows_from_rows, composable_paths, groupoid_evidence_summary, reverse_pairs


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--transitions", type=Path, default=Path("data/peg_protein_language_atlas/state_sentence_differences.csv"))
    parser.add_argument("--out-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = read_csv(args.transitions)
    arrows = arrows_from_rows(rows)
    pairs = reverse_pairs(arrows)
    paths = composable_paths(arrows)
    summary = groupoid_evidence_summary(rows)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    summary_rows = [
        {"test": "finite_object_set", "status": "supported", "value": summary["canonical_objects"], "meaning": "The observed context-labelled state objects are finite in this corpus."},
        {"test": "measured_forward_arrows", "status": "measured", "value": summary["observed_arrows"], "meaning": "Forward transition evidence is present."},
        {"test": "measured_reverse_arrows", "status": "supported" if pairs else "not_observed", "value": summary["observed_reverse_pairs"], "meaning": "Requires A/context-1 -> B/context-2 and B/context-2 -> A/context-1."},
        {"test": "reverse_arrow_fraction", "status": "measured", "value": summary["reverse_arrow_fraction"], "meaning": "Only exact state-and-context reversals count; token reversals are not physical inverses."},
        {"test": "observed_composable_paths", "status": "supported" if paths else "not_observed", "value": summary["observed_length_two_paths"], "meaning": "A composable pair has an exactly matching intermediate protein, state node, and context."},
        {"test": "empirical_groupoid_verdict", "status": "provisionally_supported" if pairs and paths else "not_yet_supported", "value": "", "meaning": "A free path groupoid can always be defined formally; empirical support needs measured reversals and held-out composition recovery."},
    ]
    with (args.out_dir / "reversible_shard_groupoid_audit.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0]))
        writer.writeheader()
        writer.writerows(summary_rows)

    pair_rows = [
        {"protein": forward.protein, "forward_edge_id": forward.edge_id, "reverse_edge_id": reverse.edge_id, "source_state": forward.source_state, "target_state": forward.target_state, "source_context": forward.source_context, "target_context": forward.target_context}
        for forward, reverse in pairs
    ]
    fields = ["protein", "forward_edge_id", "reverse_edge_id", "source_state", "target_state", "source_context", "target_context"]
    with (args.out_dir / "measured_reversible_state_arrows.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(pair_rows)

    report = [
        "# Reversible Shard-State Groupoid Audit", "", "## Result", "",
        "This audit does not infer a group from the finite token vocabulary. It asks whether the observed state data contain the reversible, composable transformations needed for an empirical groupoid.", "", "## Measurements", "",
    ]
    report.extend(f"- `{row['test']}`: `{row['status']}` ({row['value']}) - {row['meaning']}" for row in summary_rows)
    report.extend(["", "## Decisive Follow-up Experiment", "", "For each candidate transition, measure an A -> B change under intervention u and a B -> A return under the inverse intervention u^-1. Canonicalize endpoints with a predeclared shard/frame tolerance. Hold out direct A -> C observations, then test whether the composed A -> B -> C path recovers C. Associativity is exact for path concatenation; the scientific test is whether endpoint canonicalization and composition predict held-out structures.", "", "## Interpretation Boundary", "", "Even a positive result establishes a context-labelled reversible transition groupoid, not that a shard family itself is a finite group. To connect family labels to algebra, show that the family partition is an orbit partition of a declared action on local shard frames."])
    (args.out_dir / "reversible_shard_groupoid_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"Wrote reversible shard groupoid audit to {args.out_dir}")


if __name__ == "__main__":
    main()
