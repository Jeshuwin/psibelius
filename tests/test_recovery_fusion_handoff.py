from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from protein_ensemble.corpus.data_expansion import read_csv
from protein_ensemble.corpus.same_sequence_context import build_same_sequence_context_explorer
from protein_ensemble.ensemble.fusion_routing import build_fusion_routing
from protein_ensemble.ensemble.fusion_routing_stress import build_routing_stress_test
from protein_ensemble.ensemble.generator_family_shift_fusion import build_generator_family_shift_fusion
from protein_ensemble.ensemble.recovery_fusion_handoff import build_recovery_fusion_handoff, recovery_action
from protein_ensemble.ensemble.same_sequence_shift_supervision import build_context_shift_supervision
from protein_ensemble.ensemble.same_sequence_transition_recovery import build_transition_recovery
from tests.test_same_sequence_context import write_toy_inputs


class RecoveryFusionHandoffTests(unittest.TestCase):
    def test_recovery_action_policy(self) -> None:
        action, reason, widened = recovery_action(
            {
                "transition_confidence": "0.82",
                "transition_top5_hit": "True",
                "candidate_set_widened": "False",
                "transition_miss": "False",
                "target_transition_rank": "1",
                "candidate_count": "8",
            }
        )
        self.assertEqual(action, "use_transition_recovery")
        self.assertIn("high-confidence", reason)
        self.assertFalse(widened)

        action, _, widened = recovery_action(
            {
                "transition_confidence": "0.91",
                "transition_miss": "True",
                "candidate_count": "0",
            }
        )
        self.assertEqual(action, "conservative_mode")
        self.assertTrue(widened)

    def test_end_to_end_recovery_fusion_handoff(self) -> None:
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
            out_dir = root / "handoff"
            metadata = build_recovery_fusion_handoff(
                out_dir=out_dir,
                recovery_outputs_path=recovery / "transition_recovery_outputs.csv",
                recovery_candidates_path=recovery / "transition_recovery_candidates.csv",
                recovery_errors_path=recovery / "transition_misread_error_analysis.csv",
                shift_fusion_outputs_path=shift_fusion / "generator_family_shift_fusion_outputs.csv",
                routing_decisions_path=routing / "fusion_routing_decisions.csv",
            )
            self.assertEqual(metadata["handoff_rows"], 2)
            self.assertEqual(metadata["frontdoor_default_update"], "not_applied")
            self.assertTrue((out_dir / "recovery_fusion_handoff.csv").exists())
            self.assertTrue((out_dir / "recovery_fusion_comparison.csv").exists())
            self.assertTrue((out_dir / "recovery_fusion_benchmark.csv").exists())
            self.assertTrue((out_dir / "recovery_fusion_failure_analysis.csv").exists())
            self.assertTrue((out_dir / "recovery_fusion_policy.json").exists())
            self.assertTrue((out_dir / "recovery_fusion_report.md").exists())
            comparison = read_csv(out_dir / "recovery_fusion_comparison.csv")
            self.assertIn("recovery_guided_fusion", {row["model"] for row in comparison})
            handoff = read_csv(out_dir / "recovery_fusion_handoff.csv")
            self.assertIn("recovered_candidate_set", handoff[0])
            self.assertIn("candidate_support_A", handoff[0])


if __name__ == "__main__":
    unittest.main()
