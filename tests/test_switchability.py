from __future__ import annotations

import unittest

from protein_ensemble.benchmarks.switchability import (
    classify_switchability,
    geometry_separation_score,
    torsion_manifold_score,
)


class SwitchabilityUtilityTests(unittest.TestCase):
    def test_geometry_score_increases_with_separation(self) -> None:
        low = geometry_separation_score(
            {
                "aligned_tm_score_approx": "0.8",
                "ca_rmsd_aligned": "2.0",
                "mean_torsion_displacement_deg": "10.0",
            }
        )
        high = geometry_separation_score(
            {
                "aligned_tm_score_approx": "0.1",
                "ca_rmsd_aligned": "12.0",
                "mean_torsion_displacement_deg": "100.0",
            }
        )
        self.assertGreater(high, low)

    def test_torsion_score_uses_boundary_fraction(self) -> None:
        base = {
            "mean_torsion_displacement_deg": "60.0",
            "fraction_displacement_gt_60deg": "0.25",
            "rama_region_shift_fraction": "0.25",
        }
        self.assertGreater(torsion_manifold_score(base, 0.8), torsion_manifold_score(base, 0.0))

    def test_classification(self) -> None:
        self.assertEqual(
            classify_switchability(0.8, 0.7, 0.3, 0.2),
            "context_dependent_dual_fold",
        )
        self.assertEqual(
            classify_switchability(0.8, 0.2, 0.6, 0.2),
            "likely_intrinsic_dual_fold",
        )
        self.assertEqual(
            classify_switchability(0.4, 0.2, 0.2, 0.7),
            "possible_misfold_or_fragment_artifact",
        )


if __name__ == "__main__":
    unittest.main()

