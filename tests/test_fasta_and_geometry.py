from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from protein_ensemble.preprocessing.fasta import read_pisces_fasta, split_pisces_chain
from protein_ensemble.preprocessing.geometry import (
    build_backbone_graph,
    compute_backbone_torsions,
    compute_residue_frames,
)


class PiscesFastaTests(unittest.TestCase):
    def test_split_pisces_chain_keeps_multi_character_chain(self) -> None:
        self.assertEqual(split_pisces_chain("5D8VA"), ("5D8V", "A"))
        self.assertEqual(split_pisces_chain("7AF2AAA"), ("7AF2", "AAA"))

    def test_read_pisces_fasta(self) -> None:
        text = (
            ">5D8VA HASH 3 XRAY 1.0 0.1 0.2 FLAGS Example protein\n"
            "AC\n"
            "D\n"
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "sample.fasta"
            path.write_text(text, encoding="utf-8")
            records = read_pisces_fasta(path)

        self.assertEqual(len(records), 1)
        self.assertEqual(records[0].pdb_id, "5D8V")
        self.assertEqual(records[0].chain_id, "A")
        self.assertEqual(records[0].sequence, "ACD")
        self.assertEqual(records[0].description, "Example protein")


class GeometryTests(unittest.TestCase):
    def test_torsion_shapes_and_masks(self) -> None:
        coords = np.array(
            [
                [[0.0, 1.0, 0.0], [0.0, 0.0, 0.0], [1.4, 0.0, 0.0], [2.0, 0.5, 0.0]],
                [[2.4, -0.2, 0.1], [3.4, 0.1, 0.2], [4.7, -0.1, 0.1], [5.3, 0.3, 0.0]],
                [[5.7, -0.2, -0.1], [6.7, 0.0, 0.0], [8.0, 0.2, 0.2], [8.6, 0.5, 0.0]],
            ],
            dtype=np.float32,
        )

        angles, sincos, mask = compute_backbone_torsions(coords)

        self.assertEqual(angles.shape, (3, 3))
        self.assertEqual(sincos.shape, (3, 3, 2))
        self.assertEqual(mask.shape, (3, 3))
        self.assertFalse(mask[0, 0])
        self.assertFalse(mask[-1, 1])
        self.assertFalse(mask[-1, 2])
        norms = np.linalg.norm(sincos[mask], axis=-1)
        self.assertTrue(np.allclose(norms, 1.0, atol=1e-5))

    def test_frames_and_graph(self) -> None:
        coords = np.array(
            [
                [[0.0, 1.0, 0.0], [0.0, 0.0, 0.0], [1.4, 0.0, 0.0], [2.0, 0.5, 0.0]],
                [[2.4, -0.2, 0.1], [3.4, 0.1, 0.2], [4.7, -0.1, 0.1], [5.3, 0.3, 0.0]],
                [[5.7, -0.2, -0.1], [6.7, 0.0, 0.0], [8.0, 0.2, 0.2], [8.6, 0.5, 0.0]],
            ],
            dtype=np.float32,
        )

        frames, origins = compute_residue_frames(coords)
        graph = build_backbone_graph(coords, k_neighbors=1)

        self.assertEqual(frames.shape, (3, 3, 3))
        self.assertEqual(origins.shape, (3, 3))
        self.assertTrue(np.allclose(np.linalg.norm(frames, axis=-1), 1.0, atol=1e-5))
        self.assertEqual(graph.edge_index.shape[0], 2)
        sequential_pairs = {tuple(pair) for pair in graph.edge_index.T[graph.edge_kind & 1 > 0]}
        self.assertIn((0, 1), sequential_pairs)
        self.assertIn((1, 0), sequential_pairs)


if __name__ == "__main__":
    unittest.main()

