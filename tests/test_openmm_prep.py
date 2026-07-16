from __future__ import annotations

import unittest
from pathlib import Path

from protein_ensemble.simulation.openmm_prep import (
    build_openmm_jobs,
    parameterization_reasons,
    write_job_configs,
)


class OpenMMPrepTests(unittest.TestCase):
    def test_parameterization_reasons_flags_full_context_chemistry(self) -> None:
        row = {
            "source_ligand_types": "GSH;IBM",
            "source_ion_types": "ZN;CL",
            "neighboring_external_chains_6A": "B",
            "source_has_waters": "True",
            "context_scope": "experimental_complex_with_hetero",
        }

        reasons = parameterization_reasons(row)

        self.assertIn("ligand_parameters_required", reasons)
        self.assertIn("metal_or_ion_model_required", reasons)
        self.assertIn("multichain_interface_context_stripped_for_smoke", reasons)
        self.assertIn("crystallographic_or_model_waters_stripped_for_smoke", reasons)
        self.assertIn("hetero_context_requires_full_parameterization", reasons)

    def test_build_openmm_jobs_filters_experimental_and_writes_configs(self) -> None:
        import tempfile

        context_rows = [
            {
                "context_id": "P47992_41_114_experimental_pdb_1J8I_A",
                "chunk_id": "P47992_41_114",
                "accession": "P47992",
                "gene_name": "XCL1",
                "protein_name": "Lymphotactin",
                "source": "experimental_pdb",
                "context_scope": "experimental_monomer",
                "structure_id": "1J8I",
                "chain_id": "A",
                "cif_path": "data/mmcif/1J8I.cif",
                "geometry_npz": "geometry.npz",
                "source_ligand_types": "",
                "source_ion_types": "",
                "source_has_waters": "False",
                "neighboring_external_chains_6A": "",
            },
            {
                "context_id": "P47992_41_114_alphafold_AF-P47992-F1_A",
                "chunk_id": "P47992_41_114",
                "accession": "P47992",
                "gene_name": "XCL1",
                "source": "alphafold",
                "chain_id": "A",
                "cif_path": "af.cif",
            },
        ]

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            jobs = build_openmm_jobs(context_rows, out_dir=tmp_path, steps=25)
            write_job_configs(tmp_path, jobs, prepare_pdbs=False)

            self.assertEqual(len(jobs), 1)
            self.assertEqual(jobs[0]["job_id"], "P47992_41_114_experimental_pdb_1J8I_A_protein_smoke")
            self.assertEqual(jobs[0]["simulation_class"], "protein_only_minimize_short_md")
            self.assertIs(jobs[0]["requires_full_context_parameterization"], False)
            self.assertTrue(Path(jobs[0]["config_path"]).exists())
            self.assertTrue((tmp_path / "openmm_job_manifest.csv").exists())


if __name__ == "__main__":
    unittest.main()
