from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from protein_ensemble.corpus.data_expansion import read_csv
from protein_ensemble.corpus.same_sequence_context import build_same_sequence_context_explorer
from protein_ensemble.ensemble.calibrated_recovery_consumer import build_calibrated_recovery_consumer
from protein_ensemble.ensemble.fusion_routing import build_fusion_routing
from protein_ensemble.ensemble.fusion_routing_stress import build_routing_stress_test
from protein_ensemble.ensemble.generator_family_shift_fusion import build_generator_family_shift_fusion
from protein_ensemble.ensemble.recovery_fusion_handoff import build_recovery_fusion_handoff
from protein_ensemble.ensemble.release_candidate_benchmark import build_release_candidate_benchmark
from protein_ensemble.ensemble.same_sequence_shift_supervision import build_context_shift_supervision
from protein_ensemble.ensemble.same_sequence_transition_recovery import build_transition_recovery
from tests.test_same_sequence_context import write_toy_inputs


class ReleaseCandidateBenchmarkTests(unittest.TestCase):
    def test_end_to_end_release_candidate_benchmark(self) -> None:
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
            consumer = root / "consumer"
            build_calibrated_recovery_consumer(
                out_dir=consumer,
                handoff_path=handoff / "recovery_fusion_handoff.csv",
                shift_fusion_outputs_path=shift_fusion / "generator_family_shift_fusion_outputs.csv",
                routing_decisions_path=routing / "fusion_routing_decisions.csv",
            )
            out_dir = root / "release_candidate"
            metadata = build_release_candidate_benchmark(
                out_dir=out_dir,
                shift_fusion_outputs_path=shift_fusion / "generator_family_shift_fusion_outputs.csv",
                routing_decisions_path=routing / "fusion_routing_decisions.csv",
                routing_stress_suite_path=stress / "routing_stress_suite.csv",
                consumer_outputs_path=consumer / "calibrated_recovery_consumer_outputs.csv",
            )
            self.assertEqual(metadata["frontdoor_default_update"], "not_applied")
            self.assertEqual(metadata["model_retraining_or_retuning"], "not_performed")
            self.assertTrue((out_dir / "release_candidate_snapshot.json").exists())
            self.assertTrue((out_dir / "release_candidate_manifest.csv").exists())
            self.assertTrue((out_dir / "release_candidate_external_suite.csv").exists())
            self.assertTrue((out_dir / "release_candidate_path_comparison.csv").exists())
            self.assertTrue((out_dir / "release_candidate_failures.csv").exists())
            self.assertTrue((out_dir / "release_candidate_decision_report.md").exists())
            self.assertTrue((out_dir / "release_candidate_summary.md").exists())
            comparison = read_csv(out_dir / "release_candidate_path_comparison.csv")
            self.assertIn("calibrated_recovery_consumer", {row["path"] for row in comparison})
            snapshot = read_csv(out_dir / "release_candidate_manifest.csv")
            self.assertGreaterEqual(len(snapshot), 4)


if __name__ == "__main__":
    unittest.main()
