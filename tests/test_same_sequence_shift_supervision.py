from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from protein_ensemble.corpus.data_expansion import read_csv
from protein_ensemble.corpus.same_sequence_context import build_same_sequence_context_explorer
from protein_ensemble.ensemble.same_sequence_shift_supervision import (
    build_context_shift_supervision,
    classify_transition,
    geometry_shift_score,
)
from tests.test_same_sequence_context import write_toy_inputs


class SameSequenceShiftSupervisionTests(unittest.TestCase):
    def test_label_rules_mark_context_driven_geometry_shift(self) -> None:
        pair = {
            "context_delta_score": 0.5,
            "occupancy_shift": 0.2,
            "sequence_identity": 1.0,
            "shard_delta": 1,
            "generator_family_shift": True,
            "generator_subfamily_shift": True,
            "basin_shift": True,
            "secondary_structure_delta": 1.0,
            "contact_map_delta": 1.0,
            "ramapath_delta": 0.0,
        }
        score = geometry_shift_score(pair)
        label, significance = classify_transition(pair, score)
        self.assertEqual(label, "likely_meaningful_context_shift")
        self.assertGreater(significance, 0.3)

    def test_end_to_end_context_shift_supervision(self) -> None:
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
            out_dir = root / "shift"
            metadata = build_context_shift_supervision(explorer_dir=explorer, out_dir=out_dir, epochs=25)
            self.assertEqual(metadata["transition_count"], 1)
            self.assertTrue((out_dir / "same_sequence_context_shift_labels.csv").exists())
            self.assertTrue((out_dir / "same_sequence_transition_significance_model.json").exists())
            self.assertTrue((out_dir / "same_sequence_shift_attribution.csv").exists())
            self.assertTrue((out_dir / "same_sequence_shift_benchmark.csv").exists())
            self.assertTrue((out_dir / "same_sequence_shift_report.md").exists())
            labels = read_csv(out_dir / "same_sequence_context_shift_labels.csv")
            self.assertEqual(labels[0]["transition_significance"], "likely_meaningful_context_shift")
            self.assertEqual(labels[0]["occupancy_gain_basin"], "B")
            self.assertIn("boost", labels[0]["recommended_fusion_action"])


if __name__ == "__main__":
    unittest.main()
