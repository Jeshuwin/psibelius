from __future__ import annotations

import unittest

from protein_ensemble.corpus.shard_transition_specialist import (
    build_hard_case_curriculum,
    hard_case_role,
    hybrid_rank_candidates,
    should_use_neural_gate,
)


class ShardTransitionSpecialistTests(unittest.TestCase):
    def test_hard_case_curriculum_prioritizes_fold_switches(self) -> None:
        fold_role, fold_weight = hard_case_role({"example_type": "fold_switch_transition_path"})
        local_role, local_weight = hard_case_role({"example_type": "local_shard_window"})
        self.assertEqual(fold_role, "fold_switch_exact_path")
        self.assertGreater(fold_weight, local_weight)
        rows = build_hard_case_curriculum(
            [
                {
                    "example_id": "x",
                    "example_type": "fold_switch_transition_path",
                    "shard_tokens": "a b c",
                }
            ]
        )
        self.assertEqual(rows[0]["curriculum_role"], "fold_switch_exact_path")
        self.assertGreater(rows[0]["curriculum_weight"], 1)

    def test_gate_uses_neural_only_for_hard_or_uncertain_cases(self) -> None:
        use, reason, strength = should_use_neural_gate(
            row={"example_type": "same_sequence_shard_transition"},
            det_ranked=[("a", 0.9), ("b", 0.05)],
            neural_transition_score=0.1,
        )
        self.assertTrue(use)
        self.assertEqual(reason, "same_sequence_or_recovery_candidate")
        self.assertGreater(strength, 0.0)
        use, reason, strength = should_use_neural_gate(
            row={"example_type": "local_shard_window"},
            det_ranked=[("a", 0.9), ("b", 0.05)],
            neural_transition_score=0.1,
        )
        self.assertFalse(use)
        self.assertEqual(reason, "stable_or_easy_case")
        self.assertEqual(strength, 0.0)

    def test_hybrid_keeps_deterministic_backbone_for_easy_case(self) -> None:
        ranked, trace = hybrid_rank_candidates(
            row={"example_type": "local_shard_window"},
            det_ranked=[("det", 0.8), ("alt", 0.1)],
            neural_score={
                "neural_probs": {"neural": 0.95, "det": 0.01},
                "neural_transition_score": 0.1,
                "family_probs": [0.0, 1.0],
            },
            transition_prior={"neural": 1.0},
            token_family={"neural": "[UNK]", "det": "[UNK]"},
            family_to_id={"[UNK]": 1},
        )
        self.assertFalse(trace["use_neural"])
        self.assertEqual(ranked[0][0], "det")


if __name__ == "__main__":
    unittest.main()
