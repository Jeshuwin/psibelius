from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


DEFAULT_CASE_STUDIES = ("XCL1", "MMP13", "PDE5A", "COMT", "FN1", "CLIC1")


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


def row_float(value: object, default: float = 0.0) -> float:
    try:
        return float(str(value))
    except (TypeError, ValueError):
        return default


def summarize_contexts(context_rows: list[dict[str, str]]) -> dict[str, dict[str, object]]:
    grouped: dict[str, list[dict[str, str]]] = {}
    for row in context_rows:
        grouped.setdefault(row["chunk_id"], []).append(row)

    summaries: dict[str, dict[str, object]] = {}
    for chunk_id, rows in grouped.items():
        experimental = [row for row in rows if row.get("source") == "experimental_pdb"]
        alphafold = [row for row in rows if row.get("source") == "alphafold"]
        hetero = [row for row in rows if row.get("nearby_ligands_6A") or row.get("nearby_ions_6A")]
        zinc = [row for row in rows if row_float(row.get("zinc_context_residue_count")) > 0]
        external = [row for row in rows if row.get("neighboring_external_chains_6A")]
        first = rows[0]
        summaries[chunk_id] = {
            "chunk_id": chunk_id,
            "accession": first.get("accession", ""),
            "gene_name": first.get("gene_name", ""),
            "protein_name": first.get("protein_name", ""),
            "context_count": len(rows),
            "experimental_context_count": len(experimental),
            "alphafold_context_count": len(alphafold),
            "hetero_context_count": len(hetero),
            "zinc_context_count": len(zinc),
            "external_chain_context_count": len(external),
            "experimental_structures": ";".join(sorted({row.get("structure_id", "") for row in experimental if row.get("structure_id")})),
            "nearby_ligands": ";".join(sorted({value for row in rows for value in row.get("nearby_ligands_6A", "").split(";") if value})),
            "nearby_ions": ";".join(sorted({value for row in rows for value in row.get("nearby_ions_6A", "").split(";") if value})),
            "context_scopes": ";".join(sorted({row.get("context_scope", "") for row in rows if row.get("context_scope")})),
        }
    return summaries


def summarize_context_comparisons(path: Path) -> dict[str, dict[str, float]]:
    rows = read_csv(path)
    out: dict[str, dict[str, float]] = {}
    for row in rows:
        chunk_id = row.get("chunk_id", "")
        if not chunk_id:
            continue
        current = out.setdefault(chunk_id, {"max_context_change": 0.0, "mean_context_change": 0.0, "comparison_count": 0.0})
        current["max_context_change"] = max(current["max_context_change"], row_float(row.get("max_context_change_score")))
        current["mean_context_change"] += row_float(row.get("mean_context_change_score"))
        current["comparison_count"] += 1.0
    for values in out.values():
        count = values["comparison_count"]
        values["mean_context_change"] = values["mean_context_change"] / count if count else 0.0
    return out


def summarize_perturbations(paths: list[Path]) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for path in paths:
        for row in read_csv(path):
            chunk_id = row.get("chunk_id", "")
            if not chunk_id:
                continue
            current = out.setdefault(
                chunk_id,
                {
                    "perturbation_count": 0.0,
                    "max_perturbation_delta": 0.0,
                    "mean_perturbation_delta": 0.0,
                    "max_affected_6A": 0.0,
                    "max_coordination_candidates": 0.0,
                },
            )
            current["perturbation_count"] += 1.0
            current["max_perturbation_delta"] = max(
                current["max_perturbation_delta"],
                row_float(row.get("max_perturbation_delta_score")),
            )
            current["mean_perturbation_delta"] += row_float(row.get("mean_perturbation_delta_score"))
            current["max_affected_6A"] = max(current["max_affected_6A"], row_float(row.get("affected_residue_count_6A")))
            current["max_coordination_candidates"] = max(
                current["max_coordination_candidates"],
                row_float(row.get("coordination_candidate_count_3p2A")),
            )
    for values in out.values():
        count = values["perturbation_count"]
        values["mean_perturbation_delta"] = values["mean_perturbation_delta"] / count if count else 0.0
    return out


def priority_score(row: dict[str, object]) -> float:
    score = 0.0
    score += 5.0 * float(row["experimental_context_count"])
    score += 3.0 * float(row["hetero_context_count"])
    score += 3.0 * float(row["zinc_context_count"])
    score += 2.0 * float(row["external_chain_context_count"])
    score += 2.0 * float(row["max_context_change"])
    score += float(row["max_affected_6A"])
    score += float(row["max_coordination_candidates"])
    if row.get("case_study_seed"):
        score += 8.0
    return score


def build_priority_rows(
    context_dir: Path,
    perturbation_summaries: list[Path],
    *,
    case_studies: tuple[str, ...] = DEFAULT_CASE_STUDIES,
) -> list[dict[str, object]]:
    context_summaries = summarize_contexts(read_csv(context_dir / "candidate_context_manifest.csv"))
    comparison_summaries = summarize_context_comparisons(context_dir / "summary" / "chunk_context_summary.csv")
    perturbation = summarize_perturbations(perturbation_summaries)
    case_set = {gene.upper() for gene in case_studies}

    rows: list[dict[str, object]] = []
    for chunk_id, base in context_summaries.items():
        comparison = comparison_summaries.get(chunk_id, {})
        pert = perturbation.get(chunk_id, {})
        row: dict[str, object] = {
            **base,
            "case_study_seed": str(base.get("gene_name", "")).upper() in case_set,
            "max_context_change": comparison.get("max_context_change", 0.0),
            "mean_context_change": comparison.get("mean_context_change", 0.0),
            "comparison_count": comparison.get("comparison_count", 0.0),
            "perturbation_count": pert.get("perturbation_count", 0.0),
            "max_perturbation_delta": pert.get("max_perturbation_delta", 0.0),
            "mean_perturbation_delta": pert.get("mean_perturbation_delta", 0.0),
            "max_affected_6A": pert.get("max_affected_6A", 0.0),
            "max_coordination_candidates": pert.get("max_coordination_candidates", 0.0),
        }
        row["experimental_priority_score"] = priority_score(row)
        if int(row["experimental_context_count"]) > 0:
            tier = "experimental_ready"
        elif row["case_study_seed"]:
            tier = "case_study_af_only"
        else:
            tier = "af_coverage_only"
        row["priority_tier"] = tier
        rows.append(row)

    return sorted(rows, key=lambda row: (-float(row["experimental_priority_score"]), str(row["gene_name"]), str(row["chunk_id"])))


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Rank human candidate chunks with experimental context first.")
    parser.add_argument("--context-dir", type=Path, default=Path("data/human_candidate_context"))
    parser.add_argument("--perturbation-summary", action="append", type=Path, default=[])
    parser.add_argument("--out-dir", type=Path, default=Path("data/psibelius_case_studies"))
    parser.add_argument("--case-study", action="append", default=list(DEFAULT_CASE_STUDIES))
    parser.add_argument("--top-n", type=int, default=50)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    perturbation_summaries = args.perturbation_summary or [
        Path("data/human_candidate_context_perturbations/perturbation_summary.csv"),
        Path("data/human_candidate_context_perturbations_alphafold/perturbation_summary.csv"),
    ]
    rows = build_priority_rows(args.context_dir, perturbation_summaries, case_studies=tuple(args.case_study))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.out_dir / "experimental_priority_candidates.csv", rows)
    write_csv(args.out_dir / "case_study_manifest.csv", [row for row in rows if row["case_study_seed"]])
    write_csv(args.out_dir / "top_priority_candidates.csv", rows[: args.top_n])
    (args.out_dir / "run_metadata.json").write_text(
        json.dumps(
            {
                "context_dir": str(args.context_dir),
                "perturbation_summaries": [str(path) for path in perturbation_summaries],
                "candidate_count": len(rows),
                "case_study_count": sum(bool(row["case_study_seed"]) for row in rows),
                "top_n": args.top_n,
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    print(f"Done: {len(rows)} candidates ranked. Output: {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
