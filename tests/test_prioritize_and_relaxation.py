from __future__ import annotations

import unittest

from protein_ensemble.proteome.prioritize_candidates import priority_score
from protein_ensemble.proteome.relaxation_plan import experiment_class


class PriorityAndRelaxationTests(unittest.TestCase):
    def test_priority_score_prefers_experimental_case_study(self) -> None:
        row = {
            "experimental_context_count": 2,
            "hetero_context_count": 1,
            "zinc_context_count": 1,
            "external_chain_context_count": 0,
            "max_context_change": 2.5,
            "max_affected_6A": 4,
            "max_coordination_candidates": 1,
            "case_study_seed": True,
        }
        self.assertGreater(priority_score(row), 20)

    def test_relaxation_class_for_af_is_validation_first(self) -> None:
        row = {"source": "alphafold", "affected_residue_count_6A": "10"}
        self.assertEqual(experiment_class(row), "af_local_minimize_then_validate_experimentally")

    def test_relaxation_class_for_experimental_md_candidate(self) -> None:
        row = {
            "source": "experimental_pdb",
            "affected_residue_count_6A": "7",
            "coordination_candidate_count_3p2A": "1",
            "mean_perturbation_delta_score": "0.7",
        }
        self.assertEqual(experiment_class(row), "experimental_local_minimize_then_short_md")


if __name__ == "__main__":
    unittest.main()
