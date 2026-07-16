from __future__ import annotations

import unittest

from protein_ensemble.corpus.experimental_atlas import ATLAS_CONTEXTS, build_seed_list
from protein_ensemble.corpus.hard_benchmark import atlas_category, benchmark_metric_row, rank_context_drivers
from protein_ensemble.ensemble.context_presets import build_context_imprint


class ExperimentalAtlasAndHardBenchmarkTests(unittest.TestCase):
    def test_seed_list_deduplicates_curated_and_manual_ids(self) -> None:
        pdb_ids, rows = build_seed_list(
            seed_sets=("starter", "hard"),
            extra_pdb_ids=("1CBS", "2N0A"),
            query_rcsb=False,
        )

        self.assertEqual(len(pdb_ids), len(set(pdb_ids)))
        self.assertIn("1cbs", pdb_ids)
        self.assertIn("2n0a", pdb_ids)
        self.assertGreater(len(rows), 5)

    def test_atlas_context_panel_contains_ecological_and_antibody_contexts(self) -> None:
        self.assertIn("thermophile_like", ATLAS_CONTEXTS)
        self.assertIn("halophile_like", ATLAS_CONTEXTS)
        self.assertIn("antigen_bound", ATLAS_CONTEXTS)
        self.assertEqual(build_context_imprint("deep-sea").preset_id, "deep_sea_like")
        self.assertEqual(build_context_imprint("antigen-free").preset_id, "antigen_free")

    def test_atlas_category_detects_controls_antibodies_and_extremophiles(self) -> None:
        self.assertEqual(
            atlas_category({"molecule_name": "Fab antibody fragment", "representative_selected": "True"}),
            "antibody_like",
        )
        self.assertEqual(
            atlas_category({"organism": "Thermus aquaticus", "representative_selected": "True"}),
            "extreme_environment",
        )
        self.assertEqual(
            atlas_category(
                {
                    "representative_selected": "True",
                    "curriculum_stage": "A_clean_high_confidence",
                    "molecule_name": "stable enzyme",
                }
            ),
            "stable_control",
        )

    def test_benchmark_metrics_track_csi_and_basin_swaps(self) -> None:
        occupancy_rows = [
            {
                "context_preset": "default_cellular",
                "dominant_basin": "A",
                "dominant_probability": 0.7,
                "context_sensitivity_index": 0.0,
                "js_divergence": 0.0,
                "rank_displacement": 0.0,
                "top_basin_swap": False,
                "uncertainty_score": 0.2,
                "basin_A_probability": 0.7,
                "basin_B_probability": 0.2,
                "basin_C_probability": 0.05,
                "basin_D_probability": 0.03,
                "basin_E_probability": 0.02,
            },
            {
                "context_preset": "acidophile_like",
                "dominant_basin": "B",
                "dominant_probability": 0.45,
                "context_sensitivity_index": 0.2,
                "js_divergence": 0.08,
                "rank_displacement": 1.2,
                "top_basin_swap": True,
                "uncertainty_score": 0.5,
                "shift_explanation": "pH scaled decreased; basin B up 0.20",
            },
        ]

        metric = benchmark_metric_row(
            {"benchmark_id": "toy", "category": "fold_switcher_positive", "expected_behavior": "context_sensitive_or_dual_basin"},
            occupancy_rows,
        )
        drivers = rank_context_drivers(occupancy_rows, benchmark_id="toy")

        self.assertEqual(metric["reference_top_basin"], "A")
        self.assertEqual(metric["basin_swap_rate"], 1.0)
        self.assertTrue(metric["context_sensitive_prediction"])
        self.assertEqual(drivers[0]["driver"], "pH scaled decreased")


if __name__ == "__main__":
    unittest.main()
