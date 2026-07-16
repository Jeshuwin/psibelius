from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from protein_ensemble.corpus.basin_context_atlas import (
    basin_distance_components,
    build_basin_context_program,
    build_basin_space,
    build_context_atlas,
    context_proxy_features,
    ligand_class,
    metals,
)
from protein_ensemble.corpus.data_expansion import read_csv, write_csv


def metadata_rows() -> list[dict[str, object]]:
    return [
        {
            "pdb_id": "1AAA",
            "mmcif_path": "1aaa.cif.gz",
            "experimental_method": "X-RAY DIFFRACTION",
            "resolution": "1.5",
            "chain_ids": "A",
            "polymer_count": "1",
            "ligands": "",
            "modified_residues": "",
            "ions": "",
            "water_count": "20",
            "assembly_count": "1",
        },
        {
            "pdb_id": "1AAB",
            "mmcif_path": "1aab.cif.gz",
            "experimental_method": "X-RAY DIFFRACTION",
            "resolution": "1.7",
            "chain_ids": "A;B",
            "polymer_count": "2",
            "ligands": "ATP",
            "modified_residues": "",
            "ions": "ZN",
            "water_count": "250",
            "assembly_count": "2",
        },
        {
            "pdb_id": "1AAC",
            "mmcif_path": "1aac.cif.gz",
            "experimental_method": "ELECTRON MICROSCOPY",
            "resolution": "3.2",
            "chain_ids": "A;B;C",
            "polymer_count": "3",
            "ligands": "",
            "modified_residues": "MSE",
            "ions": "",
            "water_count": "0",
            "assembly_count": "1",
        },
    ]


class BasinContextAtlasTests(unittest.TestCase):
    def test_context_proxies_capture_ligand_metal_water_and_interface(self) -> None:
        row = metadata_rows()[1]
        features = context_proxy_features(row)

        self.assertEqual(ligand_class(row), "ligand_and_metal_bound")
        self.assertEqual(metals(row), ["ZN"])
        self.assertGreater(features["metal_support"], 0)
        self.assertGreater(features["ligand_support"], 0)
        self.assertGreater(features["water_support"], 0)
        self.assertGreater(features["interface_support"], 0)

    def test_basin_distance_components_include_context_and_contacts(self) -> None:
        left, right = metadata_rows()[0], metadata_rows()[1]
        components = basin_distance_components(left, right)

        self.assertGreater(components["context_difference"], 0)
        self.assertGreater(components["contact_map_difference"], 0)
        self.assertIn("secondary_structure_difference", components)

    def test_build_basin_and_context_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            metadata = root / "pdb_metadata_index.csv"
            write_csv(metadata, metadata_rows())

            basin_meta = build_basin_space(metadata_index=metadata, out_dir=root / "basins", max_distance_pairs=10)
            context_meta = build_context_atlas(metadata_index=metadata, out_dir=root / "contexts")

            self.assertEqual(basin_meta["structure_count"], 3)
            self.assertGreaterEqual(basin_meta["basin_count"], 2)
            self.assertEqual(context_meta["context_count"], 3)
            self.assertTrue((root / "basins" / "basin_distance_components.csv").exists())
            self.assertTrue((root / "contexts" / "context_feature_schema.json").exists())

    def test_program_writes_benchmark_upgrade_even_without_shift(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            metadata = root / "pdb_metadata_index.csv"
            transitions = root / "transitions.csv"
            write_csv(metadata, metadata_rows())
            write_csv(
                transitions,
                [
                    {
                        "transition_id": "toy_transition",
                        "transition_type": "apo_holo",
                        "protein_id": "toy",
                        "state_a": "1AAA",
                        "state_b": "1AAB",
                        "context_a": "apo_or_unliganded",
                        "context_b": "holo_or_ligand_bound",
                        "context_driver": "ATP",
                    }
                ],
            )

            result = build_basin_context_program(
                metadata_index=metadata,
                basin_out=root / "basins",
                context_out=root / "contexts",
                shift_out=root / "shifts",
                benchmark_out=root / "benchmark",
                transition_source=transitions,
                skip_shift=True,
            )

            self.assertEqual(result["basin_space"]["structure_count"], 3)
            self.assertGreaterEqual(len(read_csv(root / "benchmark" / "benchmark_upgrade_manifest.csv")), 1)


if __name__ == "__main__":
    unittest.main()
