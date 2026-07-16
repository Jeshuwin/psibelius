from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from protein_ensemble.corpus.experimental_atlas import ATLAS_CONTEXTS, DEFAULT_ATLAS_OUT
from protein_ensemble.corpus.pdbe_experimental import read_csv, write_csv
from protein_ensemble.ensemble.basin_occupancy import (
    BASINS,
    DEFAULT_OCCUPANCY_MODEL,
    compute_context_occupancy,
    ensure_model,
    load_model,
    row_float,
)
from protein_ensemble.ensemble.context_presets import build_context_imprint
from protein_ensemble.ensemble.peg_inference import infer_chunk_plan, run_peg_inference
from protein_ensemble.ensemble.torsion_path_sampler import safe_id


DEFAULT_HARD_BENCHMARK_OUT = Path("data/peg_hard_benchmark")
DEFAULT_FOLD_SWITCHER_MANIFEST = Path("data/fold_switchers/manifest/fold_switcher_manifest.csv")
DEFAULT_SWITCHABILITY = Path("data/switchability/switchability_scores.csv")
DEFAULT_CURRICULUM_OCCUPANCY_MODEL = Path("data/peg_training_pipeline/models/curriculum_basin_occupancy_model.json")
ANTIBODY_TERMS = ("antibody", "immunoglobulin", "fab", "nanobody", "heavy chain", "light chain", "variable domain")
EXTREMOPHILE_TERMS = (
    "thermus",
    "pyrococcus",
    "sulfolobus",
    "halobacter",
    "halophile",
    "acidithiobacillus",
    "thermotoga",
    "aquifex",
    "methanocaldococcus",
)


def boolish(value: object) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def load_switchability(path: Path = DEFAULT_SWITCHABILITY) -> dict[str, dict[str, str]]:
    rows = read_csv(path)
    output: dict[str, dict[str, str]] = {}
    for row in rows:
        key = row.get("protein_id", "")
        if key:
            output[key] = row
        for token in (row.get("state_a", ""), row.get("state_b", "")):
            if token:
                output[token] = row
    return output


def fold_switcher_benchmark_rows(
    *,
    manifest_path: Path = DEFAULT_FOLD_SWITCHER_MANIFEST,
    switchability_path: Path = DEFAULT_SWITCHABILITY,
    limit: int = 40,
) -> list[dict[str, object]]:
    switchability = load_switchability(switchability_path)
    rows: list[dict[str, object]] = []
    for row in read_csv(manifest_path):
        sequence = row.get("processed_sequence", "")
        if not sequence:
            continue
        sequence_id = row.get("sequence_id", "")
        switch = switchability.get(sequence_id, {})
        rows.append(
            {
                "benchmark_id": f"fold_switcher_{safe_id(sequence_id)}",
                "source": "fold_switcher_manifest",
                "category": "fold_switcher_positive",
                "expected_behavior": "context_sensitive_or_dual_basin",
                "protein_id": sequence_id,
                "chain_key": sequence_id,
                "sequence": sequence,
                "sequence_length": len(sequence),
                "pdb_id": row.get("state_pdb_chains", ""),
                "chain_id": "",
                "organism": "",
                "molecule_name": sequence_id,
                "gene_name": sequence_id,
                "cluster_id": "",
                "switchability_score": switch.get("switchability_score", ""),
                "classification": switch.get("classification", row.get("label", "")),
                "top_residue_hint": switch.get("top_switching_residues", ""),
                "holdout_reason": "known_fold_switcher_positive",
            }
        )
    return rows[:limit]


def atlas_category(row: dict[str, str]) -> str | None:
    text = " ".join(
        str(row.get(key, ""))
        for key in ("molecule_name", "gene_name", "organism", "assembly_class", "source_ligand_types", "source_ion_types")
    ).lower()
    if any(term in text for term in ANTIBODY_TERMS):
        return "antibody_like"
    if any(term in text for term in EXTREMOPHILE_TERMS):
        return "extreme_environment"
    if boolish(row.get("benchmark_preserve_flag")):
        return "preserved_special_case"
    if boolish(row.get("representative_selected")) and row.get("curriculum_stage") == "A_clean_high_confidence":
        return "stable_control"
    if boolish(row.get("representative_selected")):
        return "unseen_fold_proxy"
    return None


def atlas_benchmark_rows(
    *,
    atlas_dir: Path = DEFAULT_ATLAS_OUT,
    per_category_limit: int = 25,
) -> list[dict[str, object]]:
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in read_csv(atlas_dir / "corpus_manifest.csv"):
        category = atlas_category(row)
        if category:
            grouped[category].append(row)
    output: list[dict[str, object]] = []
    for category, rows in sorted(grouped.items()):
        ordered = sorted(
            rows,
            key=lambda row: (
                not boolish(row.get("heldout_benchmark_flag")),
                -row_float(row.get("interface_residue_count")),
                row.get("chain_key", ""),
            ),
        )
        for row in ordered[:per_category_limit]:
            chain_key = row.get("chain_key", "")
            expected = "stable_or_single_basin" if category == "stable_control" else "context_sensitive_or_diverse"
            output.append(
                {
                    "benchmark_id": f"{category}_{safe_id(chain_key)}",
                    "source": "psibelius_experimental_atlas",
                    "category": category,
                    "expected_behavior": expected,
                    "protein_id": chain_key,
                    "chain_key": chain_key,
                    "sequence": row.get("sequence", ""),
                    "sequence_length": row.get("sequence_length", ""),
                    "pdb_id": row.get("pdb_id", ""),
                    "chain_id": row.get("chain_id", ""),
                    "organism": row.get("organism", ""),
                    "molecule_name": row.get("molecule_name", ""),
                    "gene_name": row.get("gene_name", ""),
                    "cluster_id": row.get("cluster_id", ""),
                    "switchability_score": "",
                    "classification": row.get("curriculum_stage", ""),
                    "top_residue_hint": "",
                    "holdout_reason": row.get("representative_reason", ""),
                }
            )
    return output


def rank_context_drivers(occupancy_rows: list[dict[str, object]], *, benchmark_id: str) -> list[dict[str, object]]:
    output: list[dict[str, object]] = []
    for row in occupancy_rows:
        explanation = str(row.get("shift_explanation", ""))
        parts = [part.strip() for part in explanation.split(";") if part.strip()]
        for rank, part in enumerate(parts[:6], start=1):
            output.append(
                {
                    "benchmark_id": benchmark_id,
                    "context_preset": row.get("context_preset", ""),
                    "driver_rank": rank,
                    "driver": part,
                    "context_sensitivity_index": row.get("context_sensitivity_index", ""),
                }
            )
    return output


def top_chunks(sequence: str, benchmark_id: str) -> list[dict[str, object]]:
    query_id = safe_id(benchmark_id)
    return [{**row, "benchmark_id": benchmark_id} for row in infer_chunk_plan(sequence, query_id)]


def top_residue_rows(
    *,
    benchmark: dict[str, object],
    residue_annotations: list[dict[str, str]],
    limit: int = 12,
) -> list[dict[str, object]]:
    chain_key = str(benchmark.get("chain_key", ""))
    pdb_id = str(benchmark.get("pdb_id", "")).upper()
    chain_id = str(benchmark.get("chain_id", ""))
    rows = [
        row
        for row in residue_annotations
        if (not pdb_id or row.get("pdb_id", "").upper() == pdb_id) and (not chain_id or row.get("chain_id", "") == chain_id)
    ]
    scored: list[tuple[float, dict[str, str]]] = []
    for row in rows:
        score = 0.0
        if row.get("validation_outlier_types"):
            score += 3.0
        if boolish(row.get("is_modified_residue")):
            score += 3.0
        if row.get("pfam_ids") or row.get("cath_ids") or row.get("scop_ids"):
            score += 0.4
        observed = row_float(row.get("observed_ratio"), default=1.0)
        score += max(0.0, 1.0 - observed)
        scored.append((score, row))
    scored.sort(key=lambda item: (-item[0], row_float(item[1].get("residue_number"))))
    output: list[dict[str, object]] = []
    for rank, (score, row) in enumerate(scored[:limit], start=1):
        output.append(
            {
                "benchmark_id": benchmark.get("benchmark_id", ""),
                "chain_key": chain_key,
                "residue_rank": rank,
                "residue_number": row.get("residue_number", ""),
                "aa": row.get("aa", ""),
                "residue_name": row.get("residue_name", ""),
                "uniprot_accession": row.get("uniprot_accession", ""),
                "uniprot_residue_number": row.get("uniprot_residue_number", ""),
                "validation_outlier_types": row.get("validation_outlier_types", ""),
                "is_modified_residue": row.get("is_modified_residue", ""),
                "pfam_ids": row.get("pfam_ids", ""),
                "cath_ids": row.get("cath_ids", ""),
                "scop_ids": row.get("scop_ids", ""),
                "residue_priority_score": f"{score:.3f}",
            }
        )
    if not output and benchmark.get("top_residue_hint"):
        output.append(
            {
                "benchmark_id": benchmark.get("benchmark_id", ""),
                "chain_key": chain_key,
                "residue_rank": 1,
                "residue_number": "",
                "aa": "",
                "residue_name": "",
                "uniprot_accession": "",
                "uniprot_residue_number": "",
                "validation_outlier_types": "",
                "is_modified_residue": "",
                "pfam_ids": "",
                "cath_ids": "",
                "scop_ids": "",
                "residue_priority_score": "",
                "fold_switcher_hint": benchmark.get("top_residue_hint", ""),
            }
        )
    return output


def benchmark_metric_row(benchmark: dict[str, object], occupancy_rows: list[dict[str, object]]) -> dict[str, object]:
    if not occupancy_rows:
        return {
            "benchmark_id": benchmark.get("benchmark_id", ""),
            "category": benchmark.get("category", ""),
            "metric_status": "missing_occupancy",
        }
    max_row = max(occupancy_rows, key=lambda row: row_float(row.get("context_sensitivity_index")))
    swaps = [row for row in occupancy_rows[1:] if boolish(row.get("top_basin_swap"))]
    sorted_basins = sorted(
        ((basin, row_float(occupancy_rows[0].get(f"basin_{basin}_probability"))) for basin in BASINS),
        key=lambda item: item[1],
        reverse=True,
    )
    return {
        "benchmark_id": benchmark.get("benchmark_id", ""),
        "category": benchmark.get("category", ""),
        "expected_behavior": benchmark.get("expected_behavior", ""),
        "reference_top_basin": occupancy_rows[0].get("dominant_basin", ""),
        "reference_top_probability": occupancy_rows[0].get("dominant_probability", ""),
        "reference_top2_basins": ";".join(basin for basin, _ in sorted_basins[:2]),
        "max_context_sensitivity_index": max_row.get("context_sensitivity_index", ""),
        "max_csi_context": max_row.get("context_preset", ""),
        "mean_js_divergence_vs_reference": float(np.mean([row_float(row.get("js_divergence")) for row in occupancy_rows])),
        "mean_rank_displacement_vs_reference": float(np.mean([row_float(row.get("rank_displacement")) for row in occupancy_rows])),
        "basin_swap_rate": len(swaps) / max(1, len(occupancy_rows) - 1),
        "mean_uncertainty_score": float(np.mean([row_float(row.get("uncertainty_score")) for row in occupancy_rows])),
        "context_sensitive_prediction": row_float(max_row.get("context_sensitivity_index")) >= 0.06 or bool(swaps),
        "target_brier_score": "",
        "target_available": False,
    }


def write_category_summary(path: Path, metrics: list[dict[str, object]]) -> None:
    grouped: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in metrics:
        grouped[str(row.get("category", ""))].append(row)
    summary: list[dict[str, object]] = []
    for category, rows in sorted(grouped.items()):
        summary.append(
            {
                "category": category,
                "benchmark_count": len(rows),
                "mean_max_csi": float(np.mean([row_float(row.get("max_context_sensitivity_index")) for row in rows])),
                "mean_js_divergence": float(np.mean([row_float(row.get("mean_js_divergence_vs_reference")) for row in rows])),
                "mean_basin_swap_rate": float(np.mean([row_float(row.get("basin_swap_rate")) for row in rows])),
                "context_sensitive_prediction_fraction": float(
                    np.mean([1.0 if boolish(row.get("context_sensitive_prediction")) else 0.0 for row in rows])
                ),
            }
        )
    write_csv(path, summary)


def write_metric_catalog(path: Path) -> None:
    write_csv(
        path,
        [
            {"metric": "js_divergence", "meaning": "Probability divergence between context occupancy and the reference context."},
            {"metric": "brier_score", "meaning": "Mean squared probability error against target occupancy when targets are available."},
            {"metric": "top_k_basin_agreement", "meaning": "Whether target top basin appears within predicted top-k basins during supervised evaluation."},
            {"metric": "rank_displacement", "meaning": "Mean absolute basin rank movement relative to the reference context."},
            {"metric": "basin_swap_rate", "meaning": "Fraction of non-reference contexts whose top basin differs from reference."},
            {"metric": "context_sensitivity_index", "meaning": "Composite CSI from total occupancy shift, JS divergence, rank displacement, and top-basin swaps."},
        ],
    )


def build_hard_benchmark(
    *,
    atlas_dir: Path = DEFAULT_ATLAS_OUT,
    out_dir: Path = DEFAULT_HARD_BENCHMARK_OUT,
    model_path: Path = DEFAULT_CURRICULUM_OCCUPANCY_MODEL,
    context_ids: tuple[str, ...] = ATLAS_CONTEXTS,
    fold_switcher_limit: int = 40,
    per_category_limit: int = 25,
    run_peg: bool = False,
    peg_limit: int = 0,
) -> dict[str, object]:
    out_dir.mkdir(parents=True, exist_ok=True)
    benchmarks = fold_switcher_benchmark_rows(limit=fold_switcher_limit)
    benchmarks.extend(atlas_benchmark_rows(atlas_dir=atlas_dir, per_category_limit=per_category_limit))
    deduped: dict[str, dict[str, object]] = {}
    for row in benchmarks:
        if row.get("sequence"):
            deduped.setdefault(str(row.get("benchmark_id")), row)
    benchmarks = sorted(deduped.values(), key=lambda row: (str(row.get("category")), str(row.get("benchmark_id"))))

    residue_annotations = read_csv(atlas_dir / "residue_annotations.csv")
    model = load_model(model_path) if model_path.exists() else ensure_model(DEFAULT_OCCUPANCY_MODEL)
    occupancy_vectors: list[dict[str, object]] = []
    shift_rows: list[dict[str, object]] = []
    metric_rows: list[dict[str, object]] = []
    driver_rows: list[dict[str, object]] = []
    chunk_rows: list[dict[str, object]] = []
    residue_rows: list[dict[str, object]] = []
    accepted_rows: list[dict[str, object]] = []

    for index, benchmark in enumerate(benchmarks, start=1):
        benchmark_id = str(benchmark["benchmark_id"])
        sequence = str(benchmark.get("sequence", ""))
        report_dir = out_dir / "reports" / safe_id(benchmark_id)
        report_dir.mkdir(parents=True, exist_ok=True)
        occ_rows, occ_shift_rows = compute_context_occupancy(sequence=sequence, context_ids=context_ids, model=model)
        occ_rows = [{**row, "benchmark_id": benchmark_id, "category": benchmark.get("category", "")} for row in occ_rows]
        occ_shift_rows = [{**row, "benchmark_id": benchmark_id, "category": benchmark.get("category", "")} for row in occ_shift_rows]
        occupancy_vectors.extend(occ_rows)
        shift_rows.extend(occ_shift_rows)
        metrics = benchmark_metric_row(benchmark, occ_rows)
        metric_rows.append(metrics)
        drivers = rank_context_drivers(occ_rows, benchmark_id=benchmark_id)
        chunks = top_chunks(sequence, benchmark_id)
        residues = top_residue_rows(benchmark=benchmark, residue_annotations=residue_annotations)
        driver_rows.extend(drivers)
        chunk_rows.extend(chunks)
        residue_rows.extend(residues)
        write_csv(report_dir / "occupancy_vector.csv", occ_rows)
        write_csv(report_dir / "context_drivers.csv", drivers)
        write_csv(report_dir / "top_chunks.csv", chunks)
        write_csv(report_dir / "top_residues.csv", residues)
        if run_peg and (peg_limit <= 0 or index <= peg_limit):
            peg_dir = report_dir / "accepted_ensemble"
            peg_meta = run_peg_inference(
                sequence=sequence,
                out_dir=peg_dir,
                context_preset=build_context_imprint(str(occ_rows[0].get("context_preset", "default_cellular"))),
                num_candidates=3,
                fallback_mode="learned",
                report_occupancy=False,
                max_plot_groups=1,
            )
            accepted_rows.append(
                {
                    "benchmark_id": benchmark_id,
                    "peg_output_dir": str(peg_dir),
                    "ranked_structure_count": peg_meta.get("ranked_structure_count", 0),
                    "mode": peg_meta.get("mode", ""),
                }
            )
        else:
            accepted_rows.append(
                {
                    "benchmark_id": benchmark_id,
                    "peg_output_dir": "",
                    "ranked_structure_count": 0,
                    "mode": "not_run",
                }
            )

    write_csv(out_dir / "benchmark_manifest.csv", benchmarks)
    write_csv(out_dir / "benchmark_occupancy_vectors.csv", occupancy_vectors)
    write_csv(out_dir / "benchmark_occupancy_shifts.csv", shift_rows)
    write_csv(out_dir / "occupancy_metrics.csv", metric_rows)
    write_csv(out_dir / "context_drivers.csv", driver_rows)
    write_csv(out_dir / "top_chunks.csv", chunk_rows)
    write_csv(out_dir / "top_residues.csv", residue_rows)
    write_csv(out_dir / "accepted_ensemble_manifest.csv", accepted_rows)
    write_metric_catalog(out_dir / "occupancy_metric_catalog.csv")
    write_category_summary(out_dir / "benchmark_summary.csv", metric_rows)
    metadata = {
        "benchmark_count": len(benchmarks),
        "context_count": len(context_ids),
        "context_ids": list(context_ids),
        "model_path": str(model_path if model_path.exists() else DEFAULT_OCCUPANCY_MODEL),
        "run_peg": run_peg,
        "peg_limit": peg_limit,
        "outputs": {
            "benchmark_manifest": str(out_dir / "benchmark_manifest.csv"),
            "benchmark_occupancy_vectors": str(out_dir / "benchmark_occupancy_vectors.csv"),
            "occupancy_metrics": str(out_dir / "occupancy_metrics.csv"),
            "benchmark_summary": str(out_dir / "benchmark_summary.csv"),
            "accepted_ensemble_manifest": str(out_dir / "accepted_ensemble_manifest.csv"),
        },
    }
    (out_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")
    return metadata


def parse_context_ids(value: str) -> tuple[str, ...]:
    return tuple(part.strip() for part in str(value or "").split(",") if part.strip()) or ATLAS_CONTEXTS


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build the PEG hard benchmark and occupancy-first reports.")
    parser.add_argument("--atlas-dir", type=Path, default=DEFAULT_ATLAS_OUT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_HARD_BENCHMARK_OUT)
    parser.add_argument("--model-path", type=Path, default=DEFAULT_CURRICULUM_OCCUPANCY_MODEL)
    parser.add_argument("--contexts", type=str, default=",".join(ATLAS_CONTEXTS))
    parser.add_argument("--fold-switcher-limit", type=int, default=40)
    parser.add_argument("--per-category-limit", type=int, default=25)
    parser.add_argument("--run-peg", action="store_true")
    parser.add_argument("--peg-limit", type=int, default=0)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    metadata = build_hard_benchmark(
        atlas_dir=args.atlas_dir,
        out_dir=args.out_dir,
        model_path=args.model_path,
        context_ids=parse_context_ids(args.contexts),
        fold_switcher_limit=args.fold_switcher_limit,
        per_category_limit=args.per_category_limit,
        run_peg=args.run_peg,
        peg_limit=args.peg_limit,
    )
    print(
        "Done: "
        f"{metadata['benchmark_count']} benchmark proteins, "
        f"{metadata['context_count']} contexts. "
        f"Output: {args.out_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
