"""Evaluate a learned PEG torsion ensemble against held-out observed states.

The evaluator intentionally separates what can be measured from deposited
coordinates (state coverage and torsion diversity) from what cannot (equilibrium
occupancy calibration without population measurements).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from protein_ensemble.ensemble.latent_torsion_ensemble import read_csv, sample_latent_torsion_ensemble
from protein_ensemble.ensemble.torsion_path_sampler import reconstruct_backbone_from_torsions, validate_geometry


def circular_distance(left: np.ndarray, right: np.ndarray, mask: np.ndarray) -> float:
    if not np.any(mask):
        return math.nan
    delta = np.angle(np.exp(1j * (left - right)))
    return float(np.mean(np.abs(delta[mask])) / math.pi)


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def evaluate_ensemble_generator(*, corpus_csv: Path, model_path: Path, out_dir: Path, candidates: int = 10, threshold: float = 0.35, device: str = "auto", limit: int = 0) -> dict[str, object]:
    rows = [row for row in read_csv(corpus_csv) if row.get("split") in {"test", "benchmark"}]
    if limit:
        rows = rows[:limit]
    result_rows: list[dict[str, object]] = []
    for index, row in enumerate(rows):
        path = Path(row.get("geometry_npz", ""))
        if not path.exists():
            continue
        with np.load(path, allow_pickle=False) as data:
            target = np.asarray(data["torsion_angles"], dtype=np.float32)
            target_mask = np.asarray(data["torsion_mask"], dtype=bool)
        try:
            context = np.asarray([float(value) for value in row.get("context_vector", "").split()], dtype=np.float32)
            samples = sample_latent_torsion_ensemble(model_path=model_path, sequence=row.get("sequence", ""), context=context, num_candidates=candidates, device=device, seed=17 + index)
        except ValueError as exc:
            result_rows.append({"example_id": row.get("example_id", ""), "status": "skipped", "reason": str(exc)})
            continue
        distances: list[float] = []
        geometry_passes = 0
        for sample in samples:
            angles = np.asarray(sample["torsion_angles"], dtype=np.float32)
            mask = target_mask & np.asarray(sample["torsion_mask"], dtype=bool)
            distances.append(circular_distance(target, angles, mask))
            geometry_passes += int(bool(validate_geometry(row.get("sequence", ""), reconstruct_backbone_from_torsions(angles), angles).get("geometry_pass")))
        result_rows.append(
            {
                "example_id": row.get("example_id", ""),
                "split": row.get("split", ""),
                "same_sequence_group_id": row.get("same_sequence_group_id", ""),
                "empirical_basin_id": row.get("empirical_basin_id", ""),
                "sequence_length": row.get("sequence_length", ""),
                "best_sample_torsion_distance": min(distances),
                "mean_sample_torsion_distance": float(np.mean(distances)),
                "state_recovered_at_threshold": min(distances) <= threshold,
                "geometry_valid_sample_fraction": geometry_passes / max(1, len(samples)),
                "occupancy_calibration_status": "not_identifiable_from_deposition_counts",
                "fold_switch_region_status": "requires_explicit_region_annotations",
                "status": "evaluated",
            }
        )
    summary: list[dict[str, object]] = []
    by_split: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in result_rows:
        if row.get("status") == "evaluated":
            by_split[str(row.get("split", ""))].append(row)
    for split, items in sorted(by_split.items()):
        summary.append({"split": split, "examples": len(items), "state_recall": float(np.mean([bool(row["state_recovered_at_threshold"]) for row in items])), "mean_best_torsion_distance": float(np.mean([float(row["best_sample_torsion_distance"]) for row in items])), "mean_geometry_valid_fraction": float(np.mean([float(row["geometry_valid_sample_fraction"]) for row in items]))})
    write_csv(out_dir / "ensemble_generation_benchmark.csv", result_rows)
    write_csv(out_dir / "ensemble_generation_benchmark_summary.csv", summary)
    metadata = {"evaluated_examples": sum(len(items) for items in by_split.values()), "candidate_count": candidates, "torsion_recovery_threshold": threshold, "occupancy_calibration": "not reported: PDB observation counts are not thermodynamic populations", "outputs": {"benchmark": str(out_dir / "ensemble_generation_benchmark.csv"), "summary": str(out_dir / "ensemble_generation_benchmark_summary.csv")}}
    (out_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return metadata


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate PEG's learned torsion ensemble on family-disjoint observed states.")
    parser.add_argument("--corpus-csv", type=Path, default=Path("data/peg_coordinate_training_corpus/torsion_training_examples.csv"))
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("data/peg_ensemble_generation_benchmark"))
    parser.add_argument("--candidates", type=int, default=10)
    parser.add_argument("--threshold", type=float, default=0.35)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args(argv)
    print(json.dumps(evaluate_ensemble_generator(corpus_csv=args.corpus_csv, model_path=args.model, out_dir=args.out_dir, candidates=args.candidates, threshold=args.threshold, device=args.device, limit=args.limit), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
