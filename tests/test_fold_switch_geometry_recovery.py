from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from protein_ensemble.corpus.fold_switch_geometry_recovery import (
    build_window_from_backbone,
    select_window,
)
from protein_ensemble.preprocessing.structure import BackboneChain


def toy_backbone() -> BackboneChain:
    coords = []
    for index in range(10):
        x = float(index) * 3.6
        coords.append(
            [
                [x - 0.5, 0.7, 0.1],
                [x, 0.0, 0.0],
                [x + 0.8, 0.7, 0.2],
                [x + 1.1, 1.3, 0.4],
            ]
        )
    return BackboneChain(
        pdb_id="1ABC",
        chain_id="A",
        sequence="ACDEFGHIKL",
        coords=np.asarray(coords, dtype=np.float32),
        residue_names=["ALA", "CYS", "ASP", "GLU", "PHE", "GLY", "HIS", "ILE", "LYS", "LEU"],
        residue_numbers=list(range(101, 111)),
        insertion_codes=[""] * 10,
        warnings=[],
    )


class FoldSwitchGeometryRecoveryTests(unittest.TestCase):
    def test_select_window_prefers_predicted_residue_numbers(self) -> None:
        selected = select_window(
            toy_backbone(),
            predicted_range="103-107",
            switching_range="1-5",
        )
        self.assertEqual(selected.start_index, 2)
        self.assertEqual(selected.end_index, 7)
        self.assertEqual(selected.basis, "predicted_residue_numbers")

    def test_build_window_from_backbone_outputs_real_shard(self) -> None:
        taxonomy = [
            {
                "family_id": "family_turn",
                "family_name": "turn_inversion_or_closure_generator:turn:context_unspecified",
                "subfamily_id": "subfamily_turn",
                "subfamily_name": "turn:local",
                "generator_id": "generator_turn",
                "generator_type": "turn_inversion_or_closure_generator",
                "member_count": "5",
                "secondary_class": "turn",
                "context_class": "context_unspecified",
            },
            {
                "family_id": "family_helix",
                "family_name": "backbone_hbond_generator:helix:context_unspecified",
                "subfamily_id": "subfamily_helix",
                "subfamily_name": "helix:local",
                "generator_id": "generator_helix",
                "generator_type": "backbone_hbond_generator",
                "member_count": "10",
                "secondary_class": "helix",
                "context_class": "context_unspecified",
            },
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            recovered = build_window_from_backbone(
                pair={
                    "pair_id": "pair_1",
                    "pdb_chain_a": "1ABCA",
                    "switching_start_a": 1,
                    "switching_end_a": 5,
                    "switching_length_a": 5,
                },
                side="A",
                backbone=toy_backbone(),
                cif_path=Path("1abc.cif.gz"),
                predicted_range="104-108",
                switching_range="1-5",
                out_dir=Path(tmpdir),
                taxonomy_rows=taxonomy,
                prototypes_by_family={},
                basin_by_chain={},
                context_by_chain={},
                graph_k=4,
                pre_switch_window=3,
            )
            self.assertEqual(recovered.manifest["recovery_status"], "recovered_geometry_window")
            self.assertEqual(recovered.manifest["residue_start"], 104)
            self.assertEqual(recovered.manifest["residue_end"], 108)
            self.assertTrue(str(recovered.shard["shard_id"]).startswith("fsgeom_"))
            self.assertEqual(len(recovered.residue_rows), 5)
            self.assertTrue(Path(str(recovered.manifest["geometry_npz"])).exists())
            self.assertIsNotNone(recovered.pre_switch_shard)


if __name__ == "__main__":
    unittest.main()
