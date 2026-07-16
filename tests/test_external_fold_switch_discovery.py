from __future__ import annotations

import unittest

from protein_ensemble.corpus.external_fold_switch_discovery import coverage_class, score_candidate


class ExternalFoldSwitchDiscoveryTests(unittest.TestCase):
    def test_coverage_class_distinguishes_known_and_novel_pairs(self) -> None:
        known = {
            "known_transition_pairs": {"family_a->family_b"},
            "known_generator_families": {"family_a", "family_b", "family_c"},
            "precursor_families": {"family_a"},
            "known_neighborhoods": set(),
        }
        self.assertEqual(coverage_class("family_a->family_b", known)[0], "already_represented_transition")
        self.assertEqual(coverage_class("family_a->family_c", known)[0], "near_neighbor_known_families_new_transition")
        self.assertEqual(coverage_class("family_x->family_y", known)[0], "truly_novel_family_pair")

    def test_score_candidate_rewards_external_novel_transition_signal(self) -> None:
        known = {
            "known_transition_pairs": set(),
            "known_generator_families": {"family_a"},
            "precursor_families": {"family_a"},
            "known_neighborhoods": set(),
        }
        row = {
            "transition_family_pair": "family_a->family_x",
            "neural_transition_score": "0.9",
            "hybrid_target_rank": "1",
            "deterministic_target_rank": "0",
            "neural_target_rank": "1",
            "used_neural_reranking": "True",
            "benchmark_class": "external_same_sequence_transition_family",
            "externality_status": "truly_external_proxy",
            "failure_mode": "no_error_or_neural_helped",
        }
        scored = score_candidate(row, known)
        self.assertEqual(scored["coverage_class"], "partial_neighbor_single_known_family")
        self.assertGreater(scored["fold_switch_likelihood"], 0.5)
        self.assertEqual(scored["precursor_family_signal"], 1.0)


if __name__ == "__main__":
    unittest.main()
