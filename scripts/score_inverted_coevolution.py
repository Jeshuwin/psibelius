#!/usr/bin/env python3
"""Score high-coupling residue pairs that are spatially distant in reference folds.

This is the first PEG "inverted coevolution" test:
strong evolutionary coupling that is far in the dominant fold may be hidden
transition, alternate-fold, interface, or allosteric signal rather than noise.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists() or path.stat().st_size == 0:
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fieldnames})


def parse_float(value: object, default: float = 0.0) -> float:
    try:
        if value is None or value == "":
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def parse_int(value: object, default: int = 0) -> int:
    try:
        if value is None or value == "":
            return default
        return int(float(value))
    except (TypeError, ValueError):
        return default


def parse_pdb_ca_positions(path: Path) -> list[tuple[int, str, tuple[float, float, float]]]:
    positions: list[tuple[int, str, tuple[float, float, float]]] = []
    seen: set[tuple[str, str, str]] = set()
    if not path.exists():
        return positions
    with path.open("r", encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            if not line.startswith(("ATOM  ", "HETATM")):
                continue
            atom = line[12:16].strip()
            if atom != "CA":
                continue
            chain = line[21].strip()
            resseq = line[22:26].strip()
            icode = line[26].strip()
            key = (chain, resseq, icode)
            if key in seen:
                continue
            seen.add(key)
            try:
                x = float(line[30:38])
                y = float(line[38:46])
                z = float(line[46:54])
            except ValueError:
                continue
            positions.append((len(positions) + 1, f"{resseq}{icode}", (x, y, z)))
    return positions


def distance(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def distance_for_pair(positions: list[tuple[int, str, tuple[float, float, float]]], i: int, j: int) -> float | None:
    if i < 1 or j < 1 or i > len(positions) or j > len(positions):
        return None
    return distance(positions[i - 1][2], positions[j - 1][2])


def load_ace_pairs(ace_dir: Path) -> tuple[Path | None, list[dict[str, str]]]:
    candidates = [
        ace_dir / "df_filtered.csv",
        ace_dir / "df_super.csv",
    ]
    candidates.extend(sorted(ace_dir.rglob("df_filtered.csv")))
    candidates.extend(sorted(ace_dir.rglob("df_super.csv")))
    for path in candidates:
        rows = read_csv(path)
        if rows and {"i", "j"}.issubset(rows[0].keys()):
            return path, rows
    return None, []


def classify_pair(ref_a_dist: float | None, ref_b_dist: float | None, close_threshold: float, far_threshold: float) -> str:
    a_close = ref_a_dist is not None and ref_a_dist <= close_threshold
    b_close = ref_b_dist is not None and ref_b_dist <= close_threshold
    a_far = ref_a_dist is not None and ref_a_dist >= far_threshold
    b_far = ref_b_dist is not None and ref_b_dist >= far_threshold
    if a_close and b_close:
        return "common_structural_contact"
    if a_close and b_far:
        return "state_a_specific_contact"
    if a_far and b_close:
        return "state_b_specific_contact"
    if a_far and b_far:
        return "inverted_far_both_candidate"
    if a_close or b_close:
        return "weak_state_specific_contact"
    return "ambiguous_or_unmapped"


def build_scores(
    anchor_dir: Path,
    top_n: int,
    min_seq_sep: int,
    close_threshold: float,
    far_threshold: float,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    manifest = read_csv(anchor_dir / "msa_job_manifest.csv")
    rows_out: list[dict[str, object]] = []
    summary: list[dict[str, object]] = []

    for candidate in manifest:
        candidate_id = candidate["candidate_id"]
        ace_dir = anchor_dir / "ace_runs" / candidate_id
        ace_source, ace_rows = load_ace_pairs(ace_dir)
        ref_a_path = Path(candidate.get("reference_pdb1_path", ""))
        ref_b_path = Path(candidate.get("reference_pdb2_path", ""))
        ref_a_positions = parse_pdb_ca_positions(ref_a_path)
        ref_b_positions = parse_pdb_ca_positions(ref_b_path)

        sorted_pairs = sorted(ace_rows, key=lambda row: parse_float(row.get("zscore")), reverse=True)
        kept = 0
        label_counts: dict[str, int] = {}
        for pair in sorted_pairs:
            i = parse_int(pair.get("i"))
            j = parse_int(pair.get("j"))
            if i <= 0 or j <= 0 or abs(i - j) < min_seq_sep:
                continue
            zscore = parse_float(pair.get("zscore"))
            ref_a_dist = distance_for_pair(ref_a_positions, i, j)
            ref_b_dist = distance_for_pair(ref_b_positions, i, j)
            label = classify_pair(ref_a_dist, ref_b_dist, close_threshold, far_threshold)
            label_counts[label] = label_counts.get(label, 0) + 1
            inverted_score = zscore
            if label == "inverted_far_both_candidate":
                inverted_score *= 1.5
            elif label.endswith("_specific_contact"):
                inverted_score *= 1.25
            rows_out.append(
                {
                    "candidate_id": candidate_id,
                    "protein_id": candidate.get("protein_id", ""),
                    "uniprot_id": candidate.get("uniprot_id", ""),
                    "residue_i": i,
                    "residue_j": j,
                    "sequence_separation": abs(i - j),
                    "ace_zscore": round(zscore, 6),
                    "ace_group": pair.get("group", ""),
                    "ace_sort": pair.get("sort", ""),
                    "ace_radius": pair.get("r", ""),
                    "ref_a": f"{candidate.get('reference_pdb1', '')}_{candidate.get('reference_chain1', '')}",
                    "ref_b": f"{candidate.get('reference_pdb2', '')}_{candidate.get('reference_chain2', '')}",
                    "ref_a_ca_distance": "" if ref_a_dist is None else round(ref_a_dist, 3),
                    "ref_b_ca_distance": "" if ref_b_dist is None else round(ref_b_dist, 3),
                    "inverted_class": label,
                    "inverted_coevolution_score": round(inverted_score, 6),
                    "ace_source": "" if ace_source is None else ace_source.as_posix(),
                }
            )
            kept += 1
            if kept >= top_n:
                break
        summary.append(
            {
                "candidate_id": candidate_id,
                "protein_id": candidate.get("protein_id", ""),
                "uniprot_id": candidate.get("uniprot_id", ""),
                "ace_source": "" if ace_source is None else ace_source.as_posix(),
                "ace_pair_rows_loaded": len(ace_rows),
                "pairs_scored": kept,
                "common_structural_contact": label_counts.get("common_structural_contact", 0),
                "state_a_specific_contact": label_counts.get("state_a_specific_contact", 0),
                "state_b_specific_contact": label_counts.get("state_b_specific_contact", 0),
                "inverted_far_both_candidate": label_counts.get("inverted_far_both_candidate", 0),
                "ambiguous_or_unmapped": label_counts.get("ambiguous_or_unmapped", 0),
                "ref_a_ca_count": len(ref_a_positions),
                "ref_b_ca_count": len(ref_b_positions),
            }
        )
    return rows_out, summary


def write_report(out_dir: Path, summary: list[dict[str, object]]) -> None:
    lines = [
        "# Inverted Coevolution Report",
        "",
        "This scores ACE residue-pair couplings against CA distances in two reference states.",
        "",
        "Interpretation:",
        "- strong coupling + close in a reference fold: likely structural/contact signal",
        "- strong coupling + far in dominant but close in alternate: possible alternate-fold signal",
        "- strong coupling + far in both known references: possible hidden transition, interface, allosteric, or artifact signal",
        "",
        "Important controls:",
        "- check MSA quality and phylogenetic bias",
        "- compare against monomorphic/PISCES controls",
        "- check biological assemblies/interfaces before calling far-both pairs intrinsic transition anchors",
        "",
        "## Summary",
        "",
        "| candidate | pairs | common | state A | state B | far both | source |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for row in summary:
        lines.append(
            "| {candidate_id} | {pairs_scored} | {common_structural_contact} | {state_a_specific_contact} | "
            "{state_b_specific_contact} | {inverted_far_both_candidate} | {ace_source} |".format(**row)
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "inverted_coevolution_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--anchor-dir", type=Path, default=Path("data/peg_transition_anchor_atlas"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/peg_transition_anchor_atlas/inverted_coevolution"))
    parser.add_argument("--top-n", type=int, default=200)
    parser.add_argument("--min-seq-sep", type=int, default=6)
    parser.add_argument("--close-threshold", type=float, default=8.0)
    parser.add_argument("--far-threshold", type=float, default=14.0)
    args = parser.parse_args()

    scores, summary = build_scores(
        anchor_dir=args.anchor_dir,
        top_n=args.top_n,
        min_seq_sep=args.min_seq_sep,
        close_threshold=args.close_threshold,
        far_threshold=args.far_threshold,
    )
    score_fields = [
        "candidate_id",
        "protein_id",
        "uniprot_id",
        "residue_i",
        "residue_j",
        "sequence_separation",
        "ace_zscore",
        "ace_group",
        "ace_sort",
        "ace_radius",
        "ref_a",
        "ref_b",
        "ref_a_ca_distance",
        "ref_b_ca_distance",
        "inverted_class",
        "inverted_coevolution_score",
        "ace_source",
    ]
    summary_fields = [
        "candidate_id",
        "protein_id",
        "uniprot_id",
        "ace_source",
        "ace_pair_rows_loaded",
        "pairs_scored",
        "common_structural_contact",
        "state_a_specific_contact",
        "state_b_specific_contact",
        "inverted_far_both_candidate",
        "ambiguous_or_unmapped",
        "ref_a_ca_count",
        "ref_b_ca_count",
    ]
    write_csv(args.out_dir / "inverted_coevolution_scores.csv", scores, score_fields)
    write_csv(args.out_dir / "inverted_coevolution_summary.csv", summary, summary_fields)
    write_report(args.out_dir, summary)
    metadata = {
        "score_rows": len(scores),
        "summary_rows": len(summary),
        "out_dir": str(args.out_dir),
        "top_n": args.top_n,
        "min_seq_sep": args.min_seq_sep,
        "close_threshold": args.close_threshold,
        "far_threshold": args.far_threshold,
    }
    (args.out_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
