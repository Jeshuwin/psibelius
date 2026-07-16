from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from protein_ensemble.ensemble.physics_refinement import (
    ACCEPTED_STATUSES,
    classify_candidate,
    find_backbone_clashes,
    local_torsion_refine,
    refine_sampler_outputs,
)
from protein_ensemble.ensemble.torsion_path_sampler import (
    reconstruct_backbone_from_torsions,
    validate_geometry,
    write_csv,
    write_npz_record,
    write_pdb,
)
from protein_ensemble.preprocessing.geometry import CA_IDX


def simple_torsions(length: int) -> tuple[np.ndarray, np.ndarray]:
    angles = np.zeros((length, 3), dtype=np.float32)
    angles[:, 0] = math.radians(-60.0)
    angles[:, 1] = math.radians(-45.0)
    angles[:, 2] = math.pi
    angles[0, 0] = np.nan
    angles[-1, 1:] = np.nan
    mask = ~np.isnan(angles)
    return angles, mask


class PhysicsRefinementTests(unittest.TestCase):
    def test_clash_detector_finds_nonlocal_ca_overlap(self) -> None:
        angles, _ = simple_torsions(6)
        coords = reconstruct_backbone_from_torsions(angles)
        coords[4] += coords[1, CA_IDX] - coords[4, CA_IDX]

        report = find_backbone_clashes(coords)

        self.assertGreaterEqual(report.ca_clash_count, 1)
        self.assertLess(report.clean_fraction, 1.0)

    def test_clean_candidate_is_accepted(self) -> None:
        angles, _ = simple_torsions(6)
        coords = reconstruct_backbone_from_torsions(angles)
        validation = validate_geometry("AAAAAA", coords, angles)
        report = find_backbone_clashes(coords)

        status, reasons = classify_candidate(validation, report)

        self.assertIn(status, ACCEPTED_STATUSES)
        self.assertIn("no_clashes", reasons)

    def test_local_refine_leaves_clean_structure_unchanged(self) -> None:
        angles, mask = simple_torsions(6)
        coords = reconstruct_backbone_from_torsions(angles)

        result = local_torsion_refine("AAAAAA", coords, angles, mask)

        self.assertFalse(result.attempted)
        self.assertEqual(result.accepted_moves, 0)
        self.assertTrue(np.allclose(coords, result.coords))

    def test_refine_sampler_outputs_exports_accepted_ensemble(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sampler_dir = root / "sampler"
            structure_dir = sampler_dir / "ensemble_structures" / "toy" / "stateA-stateB"
            out_dir = root / "refined"
            structure_dir.mkdir(parents=True)

            sequence = "AAAAAA"
            angles, mask = simple_torsions(len(sequence))
            coords = reconstruct_backbone_from_torsions(angles)
            npz_path = structure_dir / "basin_1_A.npz"
            pdb_path = structure_dir / "basin_1_A.pdb"
            write_npz_record(sequence, coords, angles, mask, npz_path, {"test": True})
            write_pdb(sequence, coords, pdb_path, model_name="toy")

            ensemble_id = "toy__stateA-stateB__basin_A"
            write_csv(
                sampler_dir / "generated_structures.csv",
                [
                    {
                        "ensemble_id": ensemble_id,
                        "protein": "toy",
                        "chunk_id": "toy",
                        "state_pair": "stateA->stateB",
                        "ensemble_rank": "1",
                        "basin_id": "A",
                        "basin_role": "dominant_or_start_state",
                        "pdb_path": str(pdb_path),
                        "geometry_npz": str(npz_path),
                    }
                ],
            )
            validation = validate_geometry(sequence, coords, angles)
            write_csv(
                sampler_dir / "geometry_validation.csv",
                [
                    {
                        "ensemble_id": ensemble_id,
                        "protein": "toy",
                        "chunk_id": "toy",
                        "state_pair": "stateA->stateB",
                        "basin_id": "A",
                        **validation,
                    }
                ],
            )

            metadata = refine_sampler_outputs(sampler_dir=sampler_dir, out_dir=out_dir, max_plot_groups=1)

            self.assertEqual(metadata["structure_count"], 1)
            self.assertEqual(metadata["accepted_structure_count"], 1)
            self.assertTrue((out_dir / "ensemble_acceptance.csv").exists())
            self.assertTrue((out_dir / "accepted_ensemble.csv").exists())


if __name__ == "__main__":
    unittest.main()
