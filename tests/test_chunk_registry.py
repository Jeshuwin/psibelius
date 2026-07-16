from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from protein_ensemble.chunking.registry import (
    GeometryRecord,
    build_registry,
    range_chunks,
    ramachandran_basin,
    sequence_window_chunks,
    write_csv,
)


class ChunkRegistryTests(unittest.TestCase):
    def test_ramachandran_basin_labels_alpha_and_beta(self) -> None:
        self.assertEqual(ramachandran_basin(np.deg2rad(-60.0), np.deg2rad(-45.0), "A"), "alpha_right")
        self.assertEqual(ramachandran_basin(np.deg2rad(-120.0), np.deg2rad(130.0), "V"), "beta_extended")

    def test_range_chunks_min_length(self) -> None:
        mask = np.asarray([True, True, False, True, True, True, False])
        self.assertEqual(range_chunks(mask, min_len=3), [(3, 6)])

    def test_sequence_window_chunks_cover_record_end(self) -> None:
        record = GeometryRecord(
            source_dataset="test",
            record_id="toy",
            geometry_path=Path("toy.npz"),
            sequence="A" * 30,
            coords=np.zeros((30, 4, 3), dtype=np.float32),
            torsion_angles=np.zeros((30, 3), dtype=np.float32),
            torsion_mask=np.ones((30, 3), dtype=bool),
            metadata={},
        )

        chunks = sequence_window_chunks(record, window=12, stride=10)

        self.assertEqual(chunks[-1].offsets[-1], 29)

    def test_build_registry_writes_context_chunk(self) -> None:
        length = 6
        coords = np.zeros((length, 4, 3), dtype=np.float32)
        coords[:, 1, 0] = np.arange(length)
        torsions = np.zeros((length, 3), dtype=np.float32)
        torsions[:, 0] = np.deg2rad(-60.0)
        torsions[:, 1] = np.deg2rad(-45.0)
        mask = np.ones((length, 3), dtype=bool)
        features = tuple(
            {
                "residue_offset": str(index),
                "uniprot_position": str(10 + index),
                "external_interface_flag": "True" if 2 <= index <= 4 else "False",
                "hetero_context_flag": "False",
                "metal_context_flag": "False",
                "zinc_context_flag": "False",
                "protein_packing_density_8A": "0",
            }
            for index in range(length)
        )
        record = GeometryRecord(
            source_dataset="human_experimental_context",
            record_id="toy_context",
            geometry_path=Path("toy.npz"),
            sequence="AAAAAA",
            coords=coords,
            torsion_angles=torsions,
            torsion_mask=mask,
            metadata={},
            context_manifest={"resolved_uniprot_start": "10", "source": "experimental_pdb"},
            context_features=features,
        )

        chunks, residues, edges = build_registry(
            [record],
            sequence_window=8,
            sequence_stride=4,
            include_hbond_motifs=False,
        )

        self.assertTrue(any(row["chunk_type"] == "interface_context_segment" for row in chunks))
        self.assertTrue(any(row["role"] == "interface_residue" for row in residues))
        self.assertIsInstance(edges, list)

    def test_write_csv_handles_empty(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "empty.csv"
            write_csv(path, [])
            self.assertEqual(path.read_text(encoding="utf-8"), "")


if __name__ == "__main__":
    unittest.main()
