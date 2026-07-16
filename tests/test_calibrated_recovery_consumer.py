from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from protein_ensemble.corpus.data_expansion import read_csv
from protein_ensemble.corpus.same_sequence_context import build_same_sequence_context_explorer
from protein_ensemble.ensemble.calibrated_recovery_consumer import build_calibrated_recovery_consumer, blend_three
from protein_ensemble.ensemble.fusion_routing import build_fusion_routing
from protein_ensemble.ensemble.fusion_routing_stress import build_routing_stress_test
from protein_ensemble.ensemble.generator_family_shift_fusion import build_generator_family_shift_fusion
from protein_ensemble.ensemble.recovery_fusion_handoff import build_recovery_fusion_handoff
from protein_ensemble.ensemble.same_sequence_shift_supervision import build_context_shift_supervision
from protein_ensemble.ensemble.same_sequence_transition_recovery import build_transition_recovery
from tests.test_same_sequence_context import write_toy_inputs


class CalibratedRecoveryConsumerTests(unittest.TestCase):
    def test_blend_three_normalizes(self) -> None:
        base = {"A": 0.8, "B": 0.2, "C": 0.0, "D": 0.0, "E": 0.0}
        support = {"A": 0.0, "B": 1.0, "C": 0.0, "D": 0.0, "E": 0.0}
        routed = {"A": 0.5, "B": 0.5, "C": 0.0, "D": 0.0, "E": 0.0}
        out = blend_three(base, support, routed, recovery_weight=0.1, routing_weight=0.2)
        self.assertAlmostEqual(sum(out.values()), 1.0)
        self.assertGreater(out["B"], base["B"])

    def test_end_to_end_calibrated_recovery_consumer(self) -> None:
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
            routing = root / "routing"
            build_fusion_routing(
                out_dir=routing,
                shift_fusion_outputs_path=shift_fusion / "generator_family_shift_fusion_outputs.csv",
                family_scores_path=shift_fusion / "fused_generator_family_scores.csv",
            )
            stress = root / "stress"
            build_routing_stress_test(
                out_dir=stress,
                shift_fusion_outputs_path=shift_fusion / "generator_family_shift_fusion_outputs.csv",
                routing_decisions_path=routing / "fusion_routing_decisions.csv",
                routing_features_path=routing / "fusion_routing_features.csv",
            )
            recovery = root / "recovery"
            build_transition_recovery(
                out_dir=recovery,
                shift_labels_path=supervision / "same_sequence_context_shift_labels.csv",
                shift_fusion_outputs_path=shift_fusion / "generator_family_shift_fusion_outputs.csv",
                routing_decisions_path=routing / "fusion_routing_decisions.csv",
                routing_stress_path=stress / "routing_stress_suite.csv",
                routing_failures_path=stress / "routing_failure_analysis.csv",
            )
            handoff = root / "handoff"
            build_recovery_fusion_handoff(
                out_dir=handoff,
                recovery_outputs_path=recovery / "transition_recovery_outputs.csv",
                recovery_candidates_path=recovery / "transition_recovery_candidates.csv",
                recovery_errors_path=recovery / "transition_misread_error_analysis.csv",
                shift_fusion_outputs_path=shift_fusion / "generator_family_shift_fusion_outputs.csv",
                routing_decisions_path=routing / "fusion_routing_decisions.csv",
            )
            out_dir = root / "consumer"
            metadata = build_calibrated_recovery_consumer(
                out_dir=out_dir,
                handoff_path=handoff / "recovery_fusion_handoff.csv",
                shift_fusion_outputs_path=shift_fusion / "generator_family_shift_fusion_outputs.csv",
                routing_decisions_path=routing / "fusion_routing_decisions.csv",
            )
            self.assertEqual(metadata["training_examples"], 2)
            self.assertEqual(metadata["frontdoor_default_update"], "not_applied")
            self.assertTrue((out_dir / "calibrated_recovery_consumer_training_examples.csv").exists())
            self.assertTrue((out_dir / "calibrated_recovery_consumer_outputs.csv").exists())
            self.assertTrue((out_dir / "recovery_consumer_comparison.csv").exists())
            self.assertTrue((out_dir / "calibrated_recovery_consumer_benchmark.csv").exists())
            self.assertTrue((out_dir / "calibrated_recovery_consumer_model.json").exists())
            self.assertTrue((out_dir / "recovery_consumer_policy.json").exists())
            self.assertTrue((out_dir / "calibrated_consumer_report.md").exists())
            benchmark = read_csv(out_dir / "calibrated_recovery_consumer_benchmark.csv")
            self.assertIn("calibrated_consumer", {row["model"] for row in benchmark})
            outputs = read_csv(out_dir / "calibrated_recovery_consumer_outputs.csv")
            self.assertIn("consumer_decision", outputs[0])
            self.assertIn("final_ensemble_rank_order", outputs[0])


if __name__ == "__main__":
    unittest.main()
