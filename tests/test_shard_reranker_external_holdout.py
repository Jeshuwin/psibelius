from __future__ import annotations

import unittest

from protein_ensemble.corpus.shard_reranker_external_holdout import classify_externality, choose_recommendation


class ShardRerankerExternalHoldoutTests(unittest.TestCase):
    def test_classify_externality_marks_unseen_source_and_transition(self) -> None:
        row = {
            "example_type": "same_sequence_shard_transition",
            "source_id": "NEWSEQ:A",
            "generator_family": "fam_a fam_b",
            "context_flags": "geometry_only",
        }
        labels, status, external = classify_externality(
            row,
            {
                "train_families": {"fam_a", "fam_b"},
                "train_sources": {"OLDSEQ"},
                "train_contexts": {"geometry_only"},
                "train_pairs": {("fam_b", "fam_a")},
            },
        )
        self.assertIn("unseen_sequence_family", labels)
        self.assertIn("unseen_transition_family", labels)
        self.assertIn("external_same_sequence_transition_family", labels)
        self.assertEqual(status, "truly_external_proxy")
        self.assertTrue(external)

    def test_recommendation_remains_optional_when_hybrid_preserves_external(self) -> None:
        benchmark = [
            {
                "model": "deterministic_grammar",
                "benchmark_suite": "strict_external_proxy",
                "top5": 0.8,
            },
            {
                "model": "gated_hybrid_reranker",
                "benchmark_suite": "strict_external_proxy",
                "top5": 0.8,
            },
            {
                "model": "deterministic_grammar",
                "benchmark_suite": "all_external_holdout",
                "top5": 0.75,
            },
            {
                "model": "gated_hybrid_reranker",
                "benchmark_suite": "all_external_holdout",
                "top5": 0.76,
            },
            {
                "model": "deterministic_grammar",
                "benchmark_suite": "external_same_sequence_transition_family",
                "same_sequence_miss_rate": 0.1,
            },
            {
                "model": "gated_hybrid_reranker",
                "benchmark_suite": "external_same_sequence_transition_family",
                "same_sequence_miss_rate": 0.05,
            },
        ]
        self.assertEqual(choose_recommendation(benchmark), "keep_neural_reranker_optional_only")


if __name__ == "__main__":
    unittest.main()
