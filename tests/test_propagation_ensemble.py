from __future__ import annotations

import unittest

from protein_ensemble.ensemble.propagation_ensemble import (
    basin_transition_label,
    confidence_score,
    generate_ensemble_candidates,
    strongest_context_trigger,
)


class PropagationEnsembleTests(unittest.TestCase):
    def test_strongest_context_trigger_uses_largest_collapse(self) -> None:
        trigger, delta = strongest_context_trigger(
            [
                {"scenario": "baseline", "affected_residue_delta_vs_baseline": "0"},
                {"scenario": "interface_removed", "affected_residue_delta_vs_baseline": "-12"},
                {"scenario": "ligand_removed", "affected_residue_delta_vs_baseline": "-3"},
            ]
        )

        self.assertEqual(trigger, "interface_removed")
        self.assertEqual(delta, -12.0)

    def test_confidence_score_is_bounded(self) -> None:
        score = confidence_score(
            {"nucleation_score": "0.9", "affected_residue_count": "80", "cascade_length": "20"},
            {"basin_b_probability": "0.8"},
            -20,
        )

        self.assertGreater(score, 0.0)
        self.assertLessEqual(score, 1.0)

    def test_basin_transition_label_marks_strong_alternate(self) -> None:
        label = basin_transition_label(
            {"affected_residue_count": "40", "endpoint_basin": "beta_extended:8"},
            {"basin_b_probability": "0.8"},
        )

        self.assertTrue(label.startswith("strong_alternate_shift"))

    def test_generate_ensemble_candidates_keeps_common_first(self) -> None:
        basin_candidates = [
            {
                "protein": "X",
                "chunk_id": "C",
                "accession": "P",
                "state_pair": "A->B",
                "basin_rank": 2,
                "basin_id": "B",
                "basin_role": "alternate",
                "context_imprint": "baseline",
                "representative_state": "B",
                "representative_chunk": "chunk",
                "representative_basin_summary": "beta",
                "occupancy_estimate": 0.4,
                "diversity_score": 0.8,
                "context_plausibility": 0.7,
                "physical_plausibility": 0.6,
                "rank_score": 0.7,
            },
            {
                "protein": "X",
                "chunk_id": "C",
                "accession": "P",
                "state_pair": "A->B",
                "basin_rank": 1,
                "basin_id": "A",
                "basin_role": "dominant",
                "context_imprint": "baseline",
                "representative_state": "A",
                "representative_chunk": "",
                "representative_basin_summary": "start",
                "occupancy_estimate": 0.6,
                "diversity_score": 0.0,
                "context_plausibility": 1.0,
                "physical_plausibility": 0.8,
                "rank_score": 0.6,
            },
        ]

        rows = generate_ensemble_candidates(basin_candidates, {"C": "ACDE"})

        self.assertEqual(rows[0]["basin_id"], "A")
        self.assertEqual(rows[1]["basin_id"], "B")
        self.assertEqual(rows[0]["input_sequence"], "ACDE")


if __name__ == "__main__":
    unittest.main()
