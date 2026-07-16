from __future__ import annotations

import unittest

from protein_ensemble.benchmarks.context_layer import assembly_class, classify_residue_kind


class ContextLayerUtilityTests(unittest.TestCase):
    def test_classify_residue_kind(self) -> None:
        self.assertEqual(classify_residue_kind("ALA"), "protein")
        self.assertEqual(classify_residue_kind("DG"), "nucleic_acid")
        self.assertEqual(classify_residue_kind("MG"), "ion")
        self.assertEqual(classify_residue_kind("HOH"), "water")
        self.assertEqual(classify_residue_kind("GCP"), "ligand")

    def test_assembly_class(self) -> None:
        self.assertEqual(
            assembly_class(
                nearby_protein_chains=set(),
                nearby_nucleic_chains=set(),
                nearby_ligands=set(),
                nearby_ions=set(),
            ),
            "monomeric",
        )
        self.assertEqual(
            assembly_class(
                nearby_protein_chains={"B"},
                nearby_nucleic_chains=set(),
                nearby_ligands=set(),
                nearby_ions=set(),
            ),
            "oligomeric",
        )
        self.assertEqual(
            assembly_class(
                nearby_protein_chains={"B"},
                nearby_nucleic_chains={"R"},
                nearby_ligands=set(),
                nearby_ions={"MG"},
            ),
            "protein_nucleic_acid_complex",
        )


if __name__ == "__main__":
    unittest.main()

