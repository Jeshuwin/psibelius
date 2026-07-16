from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from protein_ensemble.corpus.data_expansion import read_csv, write_csv
from protein_ensemble.ensemble.basin_occupancy import BASINS, OCCUPANCY_FEATURE_NAMES, save_model as save_raw_model, train_occupancy_model
from protein_ensemble.ensemble.generator_family_fusion import (
    fuse_distributions,
    run_generator_family_fusion,
    sharpen_or_soften,
)
from protein_ensemble.ensemble.generator_family_training import save_family_model, train_family_model


def toy_rows() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    targets = {"A": 0.55, "B": 0.25, "C": 0.1, "D": 0.06, "E": 0.04}
    for group, heldout, ligand in (("train_default", False, 0.0), ("train_ligand", False, 1.0), ("heldout_ligand", True, 1.0)):
        for basin, target in targets.items():
            row: dict[str, object] = {
                "group_key": group,
                "protein": "toy",
                "chunk_id": group,
                "context_preset": "ligand_bound" if ligand else "default_cellular",
                "context_imprint": "ligand_bound" if ligand else "default_cellular",
                "basin_id": basin,
                "target_occupancy": target,
                "heldout_benchmark_flag": heldout,
                "ligand_count_scaled": ligand,
                "ligand_support": ligand,
                "family_signal": 1.0 if basin == "A" else 0.0,
            }
            for candidate in BASINS:
                row[f"basin_{candidate}"] = 1.0 if candidate == basin else 0.0
            row["template_occupancy"] = target
            rows.append(row)
    return rows


class GeneratorFamilyFusionTests(unittest.TestCase):
    def test_sharpen_or_soften_normalizes_probabilities(self) -> None:
        probs = {"A": 0.7, "B": 0.1, "C": 0.1, "D": 0.05, "E": 0.05}
        calibrated = sharpen_or_soften(probs, temperature=2.0, shrinkage=0.05)
        self.assertAlmostEqual(sum(calibrated.values()), 1.0)
        self.assertGreater(calibrated["A"], calibrated["D"])
        fused, family = fuse_distributions(probs, calibrated, family_weight=0.25, temperature=1.0, shrinkage=0.0)
        self.assertAlmostEqual(sum(fused.values()), 1.0)
        self.assertAlmostEqual(sum(family.values()), 1.0)

    def test_end_to_end_fusion_writes_calibration_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = toy_rows()
            examples = root / "family_examples.csv"
            write_csv(examples, rows)
            raw_model = train_occupancy_model(rows, holdout_fold=-1)
            raw_path = root / "raw.json"
            save_raw_model(raw_model, raw_path)
            family_features = list(OCCUPANCY_FEATURE_NAMES) + ["family_signal"]
            family_model = train_family_model(rows, family_features, ["family_toy"], ["subfamily_toy"], ridge_lambda=1e-3)
            family_path = root / "family.json"
            save_family_model(family_model, family_path)

            metadata = run_generator_family_fusion(
                out_dir=root / "out",
                family_examples_path=examples,
                raw_model_path=raw_path,
                family_model_path=family_path,
            )

            self.assertEqual(metadata["heldout_group_count"], 1)
            self.assertTrue((root / "out" / "calibrated_generator_family_fusion_model.json").exists())
            self.assertTrue((root / "out" / "calibration_diagnostics.csv").exists())
            self.assertTrue((root / "out" / "family_fusion_interpretability.csv").exists())
            comparison = read_csv(root / "out" / "raw_family_fusion_comparison.csv")
            self.assertGreaterEqual(len(comparison), 1)


if __name__ == "__main__":
    unittest.main()
