from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from protein_ensemble.corpus.data_expansion import read_csv
from protein_ensemble.corpus.same_sequence_context import build_same_sequence_context_explorer
from protein_ensemble.ensemble.fusion_routing import build_fusion_routing
from protein_ensemble.ensemble.fusion_routing_stress import build_routing_stress_test
from protein_ensemble.ensemble.generator_family_shift_fusion import build_generator_family_shift_fusion
from protein_ensemble.ensemble.same_sequence_shift_supervision import build_context_shift_supervision
from protein_ensemble.ensemble.same_sequence_transition_recovery import build_transition_recovery, directed_candidate
from tests.test_same_sequence_context import write_toy_inputs


class SameSequenceTransitionRecoveryTests(unittest.TestCase):
    def test_directed_candidate_reverses_transition(self) -> None:
        row = {
            "pair_id": "pair1",
            "processed_segment": "PTEST_1_20",
            "context_a": "apo",
            "context_b": "holo",
            "context_category_a": "general",
            "context_category_b": "apo_holo_or_ligand",
            "shard_a": "shard_a",
            "shard_b": "shard_b",
            "family_a": "family_a",
            "family_b": "family_b",
            "subfamily_a": "sub_a",
            "subfamily_b": "sub_b",
            "basin_a": "A",
            "basin_b": "B",
        }
        candidate = directed_candidate(row, "b")
        self.assertEqual(candidate["source_context"], "holo")
        self.assertEqual(candidate["target_context"], "apo")
        self.assertEqual(candidate["source_basin"], "B")
        self.assertEqual(candidate["target_basin"], "A")

    def test_end_to_end_transition_recovery(self) -> None:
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
            out_dir = root / "recovery"
            metadata = build_transition_recovery(
                out_dir=out_dir,
                shift_labels_path=supervision / "same_sequence_context_shift_labels.csv",
                shift_fusion_outputs_path=shift_fusion / "generator_family_shift_fusion_outputs.csv",
                routing_decisions_path=routing / "fusion_routing_decisions.csv",
                routing_stress_path=stress / "routing_stress_suite.csv",
                routing_failures_path=stress / "routing_failure_analysis.csv",
            )
            self.assertEqual(metadata["recovery_row_count"], 2)
            self.assertTrue((out_dir / "transition_recovery_outputs.csv").exists())
            self.assertTrue((out_dir / "transition_recovery_candidates.csv").exists())
            self.assertTrue((out_dir / "transition_misread_error_analysis.csv").exists())
            self.assertTrue((out_dir / "transition_recovery_benchmark.csv").exists())
            self.assertTrue((out_dir / "transition_recovery_policy.json").exists())
            self.assertTrue((out_dir / "transition_recovery_report.md").exists())
            candidates = read_csv(out_dir / "transition_recovery_candidates.csv")
            self.assertGreaterEqual(len(candidates), 2)


if __name__ == "__main__":
    unittest.main()
