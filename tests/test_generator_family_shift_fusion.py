from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from protein_ensemble.corpus.data_expansion import read_csv
from protein_ensemble.corpus.same_sequence_context import build_same_sequence_context_explorer
from protein_ensemble.ensemble.generator_family_shift_fusion import (
    build_generator_family_shift_fusion,
    distribution_metrics,
    normalize,
)
from protein_ensemble.ensemble.same_sequence_shift_supervision import build_context_shift_supervision
from tests.test_same_sequence_context import write_toy_inputs


class GeneratorFamilyShiftFusionTests(unittest.TestCase):
    def test_distribution_metrics_tracks_top_hits(self) -> None:
        metrics = distribution_metrics(normalize({"A": 0.9, "B": 0.1}), normalize({"A": 0.6, "B": 0.4}))
        self.assertEqual(metrics["top_basin_hit"], 1.0)
        self.assertLess(metrics["brier_score"], 0.1)

    def test_end_to_end_shift_prior_fusion(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = write_toy_inputs(root)
            explorer = root / "explorer"
            build_same_sequence_context_explorer(
                out_dir=explorer,
                family_examples_path=paths["family_examples"],
                fusion_benchmark_path=paths["fusion"],
                compressed_benchmark_path=paths["compressed"],
                taxonomy_path=paths["taxonomy"],
                shard_path=paths["shards"],
            )
            supervision = root / "shift_supervision"
            build_context_shift_supervision(explorer_dir=explorer, out_dir=supervision, epochs=25)
            out_dir = root / "shift_fusion"
            metadata = build_generator_family_shift_fusion(
                out_dir=out_dir,
                fusion_benchmark_path=paths["fusion"],
                compressed_benchmark_path=paths["compressed"],
                shift_labels_path=supervision / "same_sequence_context_shift_labels.csv",
            )
            self.assertEqual(metadata["row_count"], 2)
            self.assertTrue((out_dir / "generator_family_shift_fusion_outputs.csv").exists())
            self.assertTrue((out_dir / "fused_generator_family_scores.csv").exists())
            self.assertTrue((out_dir / "shift_attribution.csv").exists())
            self.assertTrue((out_dir / "shift_prior_benchmark.csv").exists())
            self.assertTrue((out_dir / "fusion_decision_policy.json").exists())
            self.assertTrue((out_dir / "shift_prior_interpretability.md").exists())
            benchmark = read_csv(out_dir / "shift_prior_benchmark.csv")
            methods = {row["method"] for row in benchmark}
            self.assertIn("raw_occupancy", methods)
            self.assertIn("full_fusion", methods)


if __name__ == "__main__":
    unittest.main()
