from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from protein_ensemble.benchmarks.context_layer import ResidueRecord
from protein_ensemble.proteome.candidate_context import (
    context_scope,
    load_candidate_structures,
)


class CandidateContextTests(unittest.TestCase):
    def test_load_candidate_structures_keeps_successful_existing_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            cif = root / "model.cif"
            npz = root / "geom.npz"
            cif.write_text("placeholder", encoding="utf-8")
            npz.write_bytes(b"placeholder")
            manifest = root / "manifest.csv"
            manifest.write_text(
                "chunk_id,accession,gene_name,protein_name,source,structure_id,chain_id,"
                "cif_path,geometry_npz,torsion_csv,chunk_start_1based,chunk_end_1based,"
                "resolved_uniprot_start,resolved_uniprot_end,sequence_length,slice_mode,"
                "slice_sequence_identity,best_proteome_hit_score,signature_ids,match_classes,status\n"
                f"P47992_41_114,P47992,XCL1,Lymphotactin,alphafold,AF-P47992-F1,A,"
                f"{cif},{npz},,41,114,41,114,74,exact_sequence,1.0,0.84,sig,calibration,success\n"
                f"P00000_1_10,P00000,NOPE,Nope,alphafold,AF-P00000-F1,A,"
                f"{cif},{npz},,1,10,1,10,10,exact_sequence,1.0,0.1,sig,test,failed\n",
                encoding="utf-8",
            )
            structures = load_candidate_structures([manifest])

        self.assertEqual(len(structures), 1)
        self.assertEqual(structures[0].context_id, "P47992_41_114_alphafold_AF-P47992-F1_A")

    def test_context_scope_for_alphafold(self) -> None:
        class FakeStructure:
            source = "alphafold"
            chain_id = "A"

        self.assertEqual(
            context_scope(FakeStructure(), tuple()),  # type: ignore[arg-type]
            "alphafold_full_monomer",
        )

    def test_context_scope_labels_experimental_complex(self) -> None:
        class FakeStructure:
            source = "experimental_pdb"
            chain_id = "A"

        residues = (
            ResidueRecord("A:1:ALA:0", "A", "ALA", 1, "", "protein", "A", tuple()),
            ResidueRecord("B:2:GLY:0", "B", "GLY", 2, "", "protein", "G", tuple()),
            ResidueRecord("A:3:ZN:0", "A", "ZN", 3, "", "ion", "", tuple()),
        )
        self.assertEqual(
            context_scope(FakeStructure(), residues),  # type: ignore[arg-type]
            "experimental_complex_with_hetero",
        )


if __name__ == "__main__":
    unittest.main()
