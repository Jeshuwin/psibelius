from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from protein_ensemble.corpus.data_expansion import (
    build_context_transition_atlas,
    build_master_atlas,
    create_pdb_filtered_views,
    ingest_apo2mol_tables,
    ingest_sabdab_tables,
    iter_mmcif_files,
    mine_context_transitions_from_atlas,
    pdb_rsync_command,
)
from protein_ensemble.corpus.pdbe_experimental import read_csv, write_csv


class DataExpansionProgramTests(unittest.TestCase):
    def test_rsync_command_targets_mmcif_archive_without_running(self) -> None:
        command = pdb_rsync_command(Path("data/pdb/mmcif"))

        self.assertIn("rsync.rcsb.org::ftp_data/structures/divided/mmCIF/", command)
        self.assertIn("--port=33444", command)
        self.assertTrue(command.endswith("data/pdb/mmcif/"))

    def test_mmcif_iterator_ignores_tilde_and_dedupes_flat_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "ab").mkdir()
            (root / "~" / "ab").mkdir(parents=True)
            (root / "ab" / "1abc.cif.gz").write_text("gz placeholder", encoding="utf-8")
            (root / "1ABC.cif").write_text("flat duplicate", encoding="utf-8")
            (root / "~" / "ab" / "2abc.cif.gz").write_text("accidental duplicate", encoding="utf-8")

            files = iter_mmcif_files(root)

            self.assertEqual([path.name for path in files], ["1abc.cif.gz"])

    def test_filtered_views_separate_core_expanded_and_context_rows(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            atlas = root / "atlas"
            index = root / "index"
            atlas.mkdir()
            write_csv(
                atlas / "corpus_manifest.csv",
                [
                    {
                        "chain_key": "core",
                        "sequence_length": 100,
                        "resolution": 1.5,
                        "experimental_method": "X-RAY DIFFRACTION",
                        "representative_selected": True,
                        "validation_outlier_fraction": 0.01,
                        "warnings": "",
                        "source_ligand_count": 0,
                    },
                    {
                        "chain_key": "expanded",
                        "sequence_length": 110,
                        "resolution": 2.8,
                        "experimental_method": "X-RAY DIFFRACTION",
                        "representative_selected": True,
                        "validation_outlier_fraction": 0.02,
                        "warnings": "",
                        "source_ligand_count": 0,
                    },
                    {
                        "chain_key": "context",
                        "sequence_length": 90,
                        "resolution": 3.4,
                        "experimental_method": "X-RAY DIFFRACTION",
                        "representative_selected": False,
                        "validation_outlier_fraction": 0.02,
                        "warnings": "",
                        "source_ligand_count": 1,
                        "source_ligand_types": "ZNX",
                    },
                ],
            )

            metadata = create_pdb_filtered_views(out_dir=index, experimental_atlas_dir=atlas, index_dir=index)

            self.assertEqual(metadata["core_view_count"], 1)
            self.assertEqual(metadata["expanded_view_count"], 2)
            self.assertEqual(metadata["context_view_count"], 1)

    def test_context_transition_mining_finds_ligand_metal_and_assembly_pairs(self) -> None:
        rows = [
            {
                "chain_key": "apo",
                "pdb_id": "1AAA",
                "chain_id": "A",
                "uniprot_accession": "P00001",
                "sequence": "ACDEFGHIKLMNPQRSTVWY",
                "source_ligand_count": 0,
                "source_ligand_types": "",
                "source_ion_types": "",
                "assembly_chain_count": 1,
                "representative_selected": True,
            },
            {
                "chain_key": "holo",
                "pdb_id": "1AAB",
                "chain_id": "A",
                "uniprot_accession": "P00001",
                "sequence": "ACDEFGHIKLMNPQRSTVWY",
                "source_ligand_count": 1,
                "source_ligand_types": "ATP",
                "source_ion_types": "",
                "assembly_chain_count": 1,
                "representative_selected": True,
            },
            {
                "chain_key": "metal_complex",
                "pdb_id": "1AAC",
                "chain_id": "A",
                "uniprot_accession": "P00001",
                "sequence": "ACDEFGHIKLMNPQRSTVWY",
                "source_ligand_count": 0,
                "source_ligand_types": "",
                "source_ion_types": "ZN",
                "assembly_chain_count": 2,
                "representative_selected": True,
            },
        ]

        transitions = mine_context_transitions_from_atlas(rows)
        transition_types = {row["transition_type"] for row in transitions}

        self.assertIn("apo_holo", transition_types)
        self.assertIn("metal", transition_types)
        self.assertIn("assembly", transition_types)

    def test_optional_apo2mol_and_sabdab_tables_are_ingested_as_biological_pairs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            apo2mol = root / "apo2mol"
            sabdab = root / "sabdab"
            apo2mol.mkdir()
            sabdab.mkdir()
            write_csv(
                apo2mol / "pairs.csv",
                [
                    {
                        "apo_pdb": "1AAA",
                        "holo_pdb": "2BBB",
                        "apo_chain": "A",
                        "holo_chain": "B",
                        "ligand": "ATP",
                        "sequence": "ACDEFGHIK",
                    }
                ],
            )
            write_csv(
                sabdab / "summary.tsv",
                [
                    {
                        "heavy_sequence": "QVQLVQSG",
                        "light_sequence": "DIQMTQSP",
                        "pdb": "3CCC",
                        "Hchain": "H",
                        "Lchain": "L",
                        "antigen_chain": "",
                    },
                    {
                        "heavy_sequence": "QVQLVQSG",
                        "light_sequence": "DIQMTQSP",
                        "pdb": "4DDD",
                        "Hchain": "H",
                        "Lchain": "L",
                        "antigen_chain": "A",
                    },
                ],
            )

            apo_rows = ingest_apo2mol_tables(apo2mol)
            sabdab_rows = ingest_sabdab_tables(sabdab)

            self.assertEqual(apo_rows[0]["transition_type"], "apo_holo")
            self.assertEqual(sabdab_rows[0]["transition_type"], "antibody")
            self.assertEqual(sabdab_rows[0]["context_a"], "antigen_free")
            self.assertEqual(sabdab_rows[0]["context_b"], "antigen_bound")

    def test_context_and_master_atlases_write_expected_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            atlas = root / "atlas"
            transition = root / "transition"
            tier1 = root / "tier1"
            tier3 = root / "tier3"
            master = root / "master"
            atlas.mkdir()
            tier1.mkdir()
            tier3.mkdir()
            write_csv(
                atlas / "corpus_manifest.csv",
                [
                    {
                        "chain_key": "apo",
                        "pdb_id": "1AAA",
                        "chain_id": "A",
                        "uniprot_accession": "P00001",
                        "sequence": "ACDEFGHIKLMNPQRSTVWY",
                        "sequence_length": 20,
                        "source_ligand_count": 0,
                        "source_ligand_types": "",
                        "source_ion_types": "",
                        "assembly_chain_count": 1,
                        "representative_selected": True,
                    },
                    {
                        "chain_key": "holo",
                        "pdb_id": "1AAB",
                        "chain_id": "A",
                        "uniprot_accession": "P00001",
                        "sequence": "ACDEFGHIKLMNPQRSTVWY",
                        "sequence_length": 20,
                        "source_ligand_count": 1,
                        "source_ligand_types": "ATP",
                        "source_ion_types": "",
                        "assembly_chain_count": 1,
                        "representative_selected": True,
                    },
                ],
            )
            write_csv(tier1 / "corpus_manifest.csv", read_csv(atlas / "corpus_manifest.csv"))
            write_csv(tier1 / "peg_training_examples.csv", [{"ensemble_id": "tier1_example", "target_occupancy": 0.8}])
            write_csv(
                tier3 / "switching_atlas_manifest.csv",
                [{"atlas_id": "switch", "protein_id": "switch", "sequence": "ACDEFGHIK", "label": "positive"}],
            )
            write_csv(tier3 / "switching_atlas_training_examples.csv", [{"atlas_id": "switch", "occupancy_A": 0.5}])

            transition_metadata = build_context_transition_atlas(out_dir=transition, experimental_atlas_dir=atlas)
            master_metadata = build_master_atlas(out_dir=master, tier1_dir=tier1, tier2_dir=transition, tier3_dir=tier3)

            self.assertGreaterEqual(transition_metadata["transition_count"], 1)
            self.assertGreaterEqual(master_metadata["master_row_count"], 4)
            self.assertTrue((master / "training_integration_plan.json").exists())


if __name__ == "__main__":
    unittest.main()
