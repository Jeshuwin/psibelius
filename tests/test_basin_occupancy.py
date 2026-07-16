from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from protein_ensemble.ensemble.basin_occupancy import (
    OCCUPANCY_FEATURE_NAMES,
    add_interaction_features,
    candidate_feature_dict,
    compute_context_occupancy,
    estimate_occupancy,
    fallback_basin_rows,
    save_model,
    train_occupancy_model,
    write_occupancy_report,
)
from protein_ensemble.ensemble.context_presets import build_context_imprint
from protein_ensemble.ensemble.peg_inference import read_csv, run_peg_inference


def synthetic_occupancy_model(tmp_path: Path):
    sequence = "ACDEFGHIKLMNPQRSTVWYACDEFGHIK"
    preset = build_context_imprint("extracellular")
    candidates = fallback_basin_rows(sequence, preset)
    rows = []
    for repeat in range(12):
        for candidate in candidates:
            features = candidate_feature_dict(candidate, sequence=sequence, preset=preset)
            features = add_interaction_features(features)
            rows.append(
                {
                    "target_occupancy": 0.65 if candidate["basin_id"] == "B" else 0.0875,
                    "fold_id": 1,
                    "group_key": f"toy_{repeat}",
                    **{name: features.get(name, 0.0) for name in OCCUPANCY_FEATURE_NAMES},
                }
            )
    model = train_occupancy_model(rows, holdout_fold=0)
    path = tmp_path / "occupancy_model.json"
    save_model(model, path)
    return sequence, model, path


class BasinOccupancyTests(unittest.TestCase):
    def test_estimate_occupancy_normalizes_probabilities(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sequence, model, _ = synthetic_occupancy_model(Path(tmp))
            probs, metadata = estimate_occupancy(
                sequence=sequence,
                preset=build_context_imprint("extracellular"),
                model=model,
            )

            self.assertAlmostEqual(sum(probs.values()), 1.0, places=6)
            self.assertEqual(metadata["dominant_basin"], "B")

    def test_context_occupancy_outputs_context_sensitivity_rows(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sequence, model, _ = synthetic_occupancy_model(Path(tmp))
            rows, shifts = compute_context_occupancy(
                sequence=sequence,
                context_ids=("default_cellular", "extracellular"),
                model=model,
            )

            self.assertEqual(len(rows), 2)
            self.assertEqual(len(shifts), 10)
            self.assertIn("context_sensitivity_index", rows[1])

    def test_write_report_and_peg_integration(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            sequence, _, model_path = synthetic_occupancy_model(tmp_path)
            report_dir = tmp_path / "report"
            write_occupancy_report(
                sequence=sequence,
                out_dir=report_dir,
                context_ids=("default_cellular", "extracellular"),
                model_path=model_path,
                occupancy_mode="model",
            )

            self.assertTrue((report_dir / "basin_occupancy_summary.csv").exists())
            self.assertEqual(len(read_csv(report_dir / "basin_occupancy_summary.csv")), 2)

            peg_dir = tmp_path / "peg"
            metadata = run_peg_inference(
                sequence=sequence,
                out_dir=peg_dir,
                context_preset=build_context_imprint("extracellular"),
                num_candidates=2,
                fallback_mode="heuristic",
                report_occupancy=True,
                occupancy_contexts=("default_cellular", "extracellular"),
                occupancy_model_path=model_path,
                occupancy_mode="model",
                max_plot_groups=1,
            )

            self.assertTrue(metadata["occupancy_report_enabled"])
            self.assertTrue((peg_dir / "occupancy" / "basin_occupancy_summary.csv").exists())


if __name__ == "__main__":
    unittest.main()
