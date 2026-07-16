from __future__ import annotations

import unittest

from protein_ensemble.chemistry.components import default_components, infer_component


class ChemistryComponentTests(unittest.TestCase):
    def test_default_registry_contains_zinc_and_cos(self) -> None:
        registry = default_components()
        self.assertEqual(registry["ZN"].kind, "metal_ion")
        self.assertEqual(registry["COS"].base_aa, "C")
        self.assertTrue(registry["COS"].is_noncanonical)

    def test_infer_unknown_component(self) -> None:
        component = infer_component("ABC")
        self.assertEqual(component.kind, "ligand_or_unknown")
        self.assertTrue(component.is_noncanonical)


if __name__ == "__main__":
    unittest.main()
