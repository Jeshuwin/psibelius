from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from protein_ensemble.corpus.data_expansion import read_csv
from protein_ensemble.corpus.same_sequence_context import build_same_sequence_context_explorer
from protein_ensemble.ensemble.fusion_routing import build_fusion_routing, choose_route
from protein_ensemble.ensemble.generator_family_shift_fusion import build_generator_family_shift_fusion
from protein_ensemble.ensemble.same_sequence_shift_supervision import build_context_shift_supervision
from tests.test_same_sequence_context import write_toy_inputs


class FusionRoutingTests(unittest.TestCase):
    def test_low_shift_prior_routes_to_family_fusion(self) -> None:
        mode, reason, widened = choose_route(
            {"context_category": "general", "recommended_fusion_action": "retain_as_uncertain_context_signal"},
            {
                "shift_prior_magnitude": 0.1,
                "shift_confidence": 0.2,
                "shift_uncertainty": 0.3,
                "full_fusion_top1_top2_gap": 0.2,
                "raw_top1_top2_gap": 0.1,
                "context_novelty": 0.0,
            },
        )
        self.assertEqual(mode, "family_fusion")
        self.assertFalse(widened)
        self.assertIn("low context-shift", reason)

    def test_end_to_end_fusion_routing(self) -> None:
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
            shift_fusion = root / "shift_fusion"
            build_generator_family_shift_fusion(
                out_dir=shift_fusion,
                fusion_benchmark_path=paths["fusion"],
                compressed_benchmark_path=paths["compressed"],
                shift_labels_path=supervision / "same_sequence_context_shift_labels.csv",
            )
            out_dir = root / "routing"
            metadata = build_fusion_routing(
                out_dir=out_dir,
                shift_fusion_outputs_path=shift_fusion / "generator_family_shift_fusion_outputs.csv",
                family_scores_path=shift_fusion / "fused_generator_family_scores.csv",
            )
            self.assertEqual(metadata["decision_count"], 2)
            self.assertTrue((out_dir / "fusion_routing_decisions.csv").exists())
            self.assertTrue((out_dir / "fusion_routing_features.csv").exists())
            self.assertTrue((out_dir / "fusion_routing_benchmark.csv").exists())
            self.assertTrue((out_dir / "fusion_routing_policy.json").exists())
            self.assertTrue((out_dir / "fusion_routing_report.md").exists())
            decisions = read_csv(out_dir / "fusion_routing_decisions.csv")
            self.assertIn(decisions[0]["chosen_fusion_mode"], {"family_fusion", "full_fusion", "conservative_mode", "raw_calibrated_occupancy", "shift_prior_fusion", "widen_candidate_basins"})


if __name__ == "__main__":
    unittest.main()
