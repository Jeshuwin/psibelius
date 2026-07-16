from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from protein_ensemble.corpus.data_expansion import read_csv
from protein_ensemble.corpus.same_sequence_context import build_same_sequence_context_explorer
from protein_ensemble.ensemble.fusion_routing import build_fusion_routing
from protein_ensemble.ensemble.fusion_routing_stress import build_routing_stress_test, classify_context_family
from protein_ensemble.ensemble.generator_family_shift_fusion import build_generator_family_shift_fusion
from protein_ensemble.ensemble.same_sequence_shift_supervision import build_context_shift_supervision
from tests.test_same_sequence_context import write_toy_inputs


class FusionRoutingStressTests(unittest.TestCase):
    def test_context_family_classification(self) -> None:
        broad, detail = classify_context_family(
            {"context_category": "apo_holo_or_ligand", "context_id": "ligand_bound", "top_context_driver": "ligand_difference"},
            {},
        )
        self.assertEqual(broad, "apo_holo_or_ligand_pattern")
        self.assertIn("ligand_difference", detail)

    def test_end_to_end_routing_stress(self) -> None:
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
            out_dir = root / "stress"
            metadata = build_routing_stress_test(
                out_dir=out_dir,
                shift_fusion_outputs_path=shift_fusion / "generator_family_shift_fusion_outputs.csv",
                routing_decisions_path=routing / "fusion_routing_decisions.csv",
                routing_features_path=routing / "fusion_routing_features.csv",
            )
            self.assertEqual(metadata["stress_row_count"], 2)
            self.assertTrue((out_dir / "routing_stress_suite.csv").exists())
            self.assertTrue((out_dir / "routing_stress_benchmark.csv").exists())
            self.assertTrue((out_dir / "routing_failure_analysis.csv").exists())
            self.assertTrue((out_dir / "routing_default_policy_gate.json").exists())
            self.assertTrue((out_dir / "routing_stress_report.md").exists())
            benchmark = read_csv(out_dir / "routing_stress_benchmark.csv")
            self.assertIn("routed_fusion", {row["model"] for row in benchmark})


if __name__ == "__main__":
    unittest.main()
