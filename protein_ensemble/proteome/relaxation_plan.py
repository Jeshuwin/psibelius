from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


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


def experiment_class(row: dict[str, str]) -> str:
    source = row.get("source", "")
    affected = row_float(row.get("affected_residue_count_6A"))
    coord = row_float(row.get("coordination_candidate_count_3p2A"))
    mean_score = row_float(row.get("mean_perturbation_delta_score"))
    baseline_ions = row.get("baseline_nearby_ions_6A", "")
    if source == "alphafold":
        return "af_local_minimize_then_validate_experimentally"
    if "ZN" in baseline_ions:
        return "experimental_zinc_site_control_or_mutation"
    if coord >= 2 or affected >= 6 or mean_score >= 0.6:
        return "experimental_local_minimize_then_short_md"
    return "experimental_local_minimize"


def priority_score(row: dict[str, str]) -> float:
    score = 0.0
    score += row_float(row.get("affected_residue_count_6A"))
    score += 2.0 * row_float(row.get("coordination_candidate_count_3p2A"))
    score += 5.0 * row_float(row.get("mean_perturbation_delta_score"))
    if row.get("source") == "experimental_pdb":
        score += 3.0
    if row.get("baseline_nearby_ions_6A"):
        score += 1.0
    return score


def build_plan_rows(paths: list[Path], *, top_n: int) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for path in paths:
        for row in read_csv(path):
            score = priority_score(row)
            klass = experiment_class(row)
            rows.append(
                {
                    "scenario_id": row.get("scenario_id", ""),
                    "chunk_id": row.get("chunk_id", ""),
                    "accession": row.get("accession", ""),
                    "gene_name": row.get("gene_name", ""),
                    "source": row.get("source", ""),
                    "structure_id": row.get("structure_id", ""),
                    "baseline_context_scope": row.get("baseline_context_scope", ""),
                    "anchor_uniprot_position": row.get("anchor_uniprot_position", ""),
                    "anchor_aa": row.get("anchor_aa", ""),
                    "perturbation_element": row.get("perturbation_element", ""),
                    "affected_residue_count_6A": row.get("affected_residue_count_6A", ""),
                    "coordination_candidate_count_3p2A": row.get("coordination_candidate_count_3p2A", ""),
                    "coordination_candidates_3p2A": row.get("coordination_candidates_3p2A", ""),
                    "mean_perturbation_delta_score": row.get("mean_perturbation_delta_score", ""),
                    "max_perturbation_delta_score": row.get("max_perturbation_delta_score", ""),
                    "nearest_residues": row.get("nearest_residues", ""),
                    "experiment_class": klass,
                    "relaxation_stage": "local_sidechain_and_ion_minimization",
                    "md_stage": "short_explicit_solvent_md_or_enhanced_sampling" if "md" in klass else "not_scheduled_initially",
                    "recommended_engine": "OpenMM_or_Rosetta_relax",
                    "validation_note": (
                        "AF-only scenario: use for hypothesis generation, then seek experimental/PDB or simulation validation."
                        if row.get("source") == "alphafold"
                        else "Experimental baseline: preferred for local relaxation and MD follow-up."
                    ),
                    "priority_score": score,
                }
            )
    rows.sort(key=lambda item: (-float(item["priority_score"]), str(item["gene_name"]), str(item["scenario_id"])))
    return rows[:top_n]


def write_json_tasks(out_dir: Path, rows: list[dict[str, object]]) -> None:
    task_dir = out_dir / "tasks"
    task_dir.mkdir(parents=True, exist_ok=True)
    for row in rows:
        task_path = task_dir / f"{row['scenario_id']}.json"
        task_path.write_text(json.dumps(row, indent=2, sort_keys=True), encoding="utf-8")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Plan local relaxation/MD follow-up experiments for context perturbations.")
    parser.add_argument("--perturbation-summary", action="append", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("data/psibelius_relaxation_plan"))
    parser.add_argument("--top-n", type=int, default=75)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    paths = args.perturbation_summary or [
        Path("data/human_candidate_context_perturbations/perturbation_summary.csv"),
        Path("data/human_candidate_context_perturbations_alphafold/perturbation_summary.csv"),
    ]
    rows = build_plan_rows(paths, top_n=args.top_n)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.out_dir / "relaxation_experiment_plan.csv", rows)
    write_json_tasks(args.out_dir, rows)
    (args.out_dir / "run_metadata.json").write_text(
        json.dumps(
            {
                "perturbation_summaries": [str(path) for path in paths],
                "planned_experiment_count": len(rows),
                "top_n": args.top_n,
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    print(f"Done: {len(rows)} relaxation/MD experiments planned. Output: {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
