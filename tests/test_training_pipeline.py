from __future__ import annotations

import unittest

from protein_ensemble.ensemble.training_pipeline import (
    balanced_sample,
    fixed_benchmark_flag,
    pseudo_label_rows,
    stage_for_example,
)


class TrainingPipelineTests(unittest.TestCase):
    def test_stage_assignment_separates_curriculum_buckets(self) -> None:
        self.assertEqual(
            stage_for_example(
                {
                    "source_supervision": "pdbe_experimental_pseudo_label",
                    "curriculum_stage": "B_switch_context_sensitive",
                    "accepted_fraction": 0.95,
                    "context_complexity": 0.8,
                }
            ),
            "B_switch_context_sensitive",
        )
        self.assertEqual(
            stage_for_example(
                {
                    "accepted_fraction": 0.95,
                    "switchability_score": 0.1,
                    "max_context_sensitivity_index": 0.01,
                    "context_complexity": 0.1,
                    "final_acceptance_status": "accepted_clean",
                }
            ),
            "A_clean_high_confidence",
        )
        self.assertEqual(
            stage_for_example(
                {
                    "protein": "XCL1",
                    "accepted_fraction": 0.65,
                    "switchability_score": 0.72,
                    "context_complexity": 0.2,
                }
            ),
            "B_switch_context_sensitive",
        )
        self.assertEqual(
            stage_for_example(
                {
                    "accepted_fraction": 0.25,
                    "switchability_score": 0.1,
                    "context_complexity": 0.8,
                    "final_acceptance_status": "rejected_clashing",
                }
            ),
            "C_hard_uncertain",
        )

    def test_fixed_benchmark_keeps_some_key_switchers_trainable(self) -> None:
        flags = [
            fixed_benchmark_flag(
                {
                    "protein": "XCL1",
                    "chunk_id": f"XCL1_{idx}",
                    "group_key": f"xcl1_group_{idx}",
                    "switchability_score": 0.8,
                    "accepted_fraction": 0.7,
                    "context_complexity": 0.3,
                }
            )
            for idx in range(80)
        ]

        self.assertTrue(any(flags))
        self.assertTrue(any(not flag for flag in flags))

    def test_balanced_sample_caps_strata_and_excludes_heldout(self) -> None:
        rows = [
            {
                "diversity_stratum": "A|short|stable|low|A",
                "target_occupancy": 1.0 - idx * 0.1,
                "ensemble_id": f"ens_{idx}",
                "context_preset": "default_cellular",
                "heldout_benchmark_flag": False,
            }
            for idx in range(5)
        ]
        rows.append(
            {
                "diversity_stratum": "A|short|stable|low|A",
                "target_occupancy": 2.0,
                "ensemble_id": "heldout",
                "context_preset": "default_cellular",
                "heldout_benchmark_flag": True,
            }
        )

        selected = balanced_sample(rows, max_per_stratum=2)

        self.assertEqual(len(selected), 2)
        self.assertNotIn("heldout", {row["ensemble_id"] for row in selected})

    def test_pseudo_labels_require_refinement_support(self) -> None:
        rows = pseudo_label_rows(
            [
                {
                    "protein": "accepted",
                    "chunk_id": "accepted_chunk",
                    "accession": "P00001",
                    "accepted_fraction": 0.8,
                    "context_complexity": 0.2,
                    "resolved_coverage_max": 1.0,
                    "context_record_count": 3,
                },
                {
                    "protein": "rejected",
                    "chunk_id": "rejected_chunk",
                    "accession": "P00002",
                    "accepted_fraction": 0.2,
                    "context_complexity": 0.2,
                    "resolved_coverage_max": 1.0,
                    "context_record_count": 3,
                },
            ],
            max_rows=4,
            min_support=0.1,
            max_uncertainty=1.0,
        )

        self.assertGreater(len(rows), 0)
        self.assertEqual({row["chunk_id"] for row in rows}, {"accepted_chunk"})
        self.assertEqual({row["physical_gate"] for row in rows}, {"accepted_refinement_survivor"})


if __name__ == "__main__":
    unittest.main()
