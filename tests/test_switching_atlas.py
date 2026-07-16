from __future__ import annotations

import unittest

from protein_ensemble.corpus.switching_atlas import (
    build_training_examples,
    morpheus_literature_rows,
    occupancy_labels_for,
    propagation_features,
    ramapath_features,
)


class SwitchingAtlasTests(unittest.TestCase):
    def test_occupancy_labels_separate_positive_and_negative_examples(self) -> None:
        positive = occupancy_labels_for({"label": "positive", "switchability_score": 0.8})
        negative = occupancy_labels_for({"label": "negative"})

        self.assertGreater(positive["B"], negative["B"])
        self.assertGreater(negative["A"], positive["A"])
        self.assertAlmostEqual(sum(positive.values()), 1.0, places=6)

    def test_training_examples_include_context_and_path_features(self) -> None:
        rows = build_training_examples(
            [
                {
                    "atlas_id": "toy",
                    "protein_id": "toy",
                    "label": "context_sensitive",
                    "subclass": "toy",
                    "sequence": "ACDEFGHIKLMNPQRSTVWY" * 4,
                    "state_a": "A",
                    "state_b": "B",
                    "state_pair": "A;B",
                    "context_sensitivity_index": 0.1,
                }
            ],
            ("default_cellular", "extracellular"),
        )

        self.assertEqual(len(rows), 2)
        self.assertIn("ramapath_features", rows[0])
        self.assertIn("propagation_features", rows[0])
        self.assertGreater(float(rows[0]["occupancy_B"]), 0.0)

    def test_morpheus_literature_rows_are_biological_examples_not_classifier_outputs(self) -> None:
        rows = morpheus_literature_rows()
        xcl1 = next(row for row in rows if row["protein_id"] == "XCL1")
        ubiquitin = next(row for row in rows if row["protein_id"] == "Ubiquitin")

        self.assertEqual(xcl1["label"], "positive")
        self.assertEqual(ubiquitin["label"], "negative")
        self.assertEqual(xcl1["sequence_status"], "missing_optional_morpheus_sequence_table")

    def test_rama_and_propagation_features_reflect_labels(self) -> None:
        positive = {"label": "positive", "switchability_score": 0.75}
        negative = {"label": "negative", "switchability_score": 0.0}

        self.assertGreater(ramapath_features(positive)["ramapath_shift_score"], ramapath_features(negative)["ramapath_shift_score"])
        self.assertGreater(propagation_features(positive, 4)["propagation_confidence"], propagation_features(negative, 4)["propagation_confidence"])


if __name__ == "__main__":
    unittest.main()
