from __future__ import annotations

import math
import unittest

import numpy as np

from protein_ensemble.ensemble.torsion_path_sampler import (
    circular_interpolate,
    contact_similarity,
    reconstruct_backbone_from_torsions,
    validate_geometry,
)
from protein_ensemble.preprocessing.geometry import compute_backbone_torsions


class TorsionPathSamplerTests(unittest.TestCase):
    def test_circular_interpolate_wraps_angles(self) -> None:
        value = circular_interpolate(math.radians(170.0), math.radians(-170.0), 0.5)
        self.assertAlmostEqual(abs(math.degrees(value)), 180.0, places=5)

    def test_reconstruct_backbone_preserves_input_torsions(self) -> None:
        length = 6
        angles = np.zeros((length, 3), dtype=np.float32)
        angles[:, 0] = math.radians(-60.0)
        angles[:, 1] = math.radians(-45.0)
        angles[:, 2] = math.pi
        angles[0, 0] = np.nan
        angles[-1, 1:] = np.nan

        coords = reconstruct_backbone_from_torsions(angles)
        rebuilt, _, mask = compute_backbone_torsions(coords)

        self.assertEqual(coords.shape, (length, 4, 3))
        self.assertTrue(mask[1:-1].all())
        self.assertTrue(np.allclose(rebuilt[1:, 0][~np.isnan(angles[1:, 0])], angles[1:, 0][~np.isnan(angles[1:, 0])], atol=1e-5))
        self.assertTrue(np.allclose(rebuilt[:-1, 1][~np.isnan(angles[:-1, 1])], angles[:-1, 1][~np.isnan(angles[:-1, 1])], atol=1e-5))

    def test_validation_passes_ideal_bond_geometry(self) -> None:
        length = 5
        angles = np.zeros((length, 3), dtype=np.float32)
        angles[:, 0] = math.radians(-60.0)
        angles[:, 1] = math.radians(-45.0)
        angles[:, 2] = math.pi
        angles[0, 0] = np.nan
        angles[-1, 1:] = np.nan
        coords = reconstruct_backbone_from_torsions(angles)

        validation = validate_geometry("AAAAA", coords, angles)

        self.assertTrue(validation["geometry_pass"])
        self.assertLess(validation["max_bond_length_error_A"], 0.01)

    def test_contact_similarity_identity(self) -> None:
        length = 6
        angles = np.zeros((length, 3), dtype=np.float32)
        angles[:, 0] = math.radians(-60.0)
        angles[:, 1] = math.radians(-45.0)
        angles[:, 2] = math.pi
        angles[0, 0] = np.nan
        angles[-1, 1:] = np.nan
        coords = reconstruct_backbone_from_torsions(angles)

        self.assertEqual(contact_similarity(coords, coords), 1.0)


if __name__ == "__main__":
    unittest.main()
