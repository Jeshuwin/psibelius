from __future__ import annotations

import unittest

from protein_ensemble.corpus.precursor_control_validation import (
    coverage_audit,
    fisher_one_sided_greater,
    safe_divide,
)


class PrecursorControlValidationTests(unittest.TestCase):
    def test_safe_divide(self) -> None:
        self.assertEqual(safe_divide(3, 0), 0.0)
        self.assertEqual(safe_divide(3, 6), 0.5)

    def test_fisher_one_sided_enrichment(self) -> None:
        enriched = fisher_one_sided_greater(8, 2, 2, 8)
        depleted = fisher_one_sided_greater(2, 8, 8, 2)
        self.assertLess(enriched, 0.05)
        self.assertGreater(depleted, 0.9)

    def test_coverage_requires_all_families_and_components(self) -> None:
        controls = [
            {"generator_family": "family_a", "nearest_precursor_component": "component_1"}
            for _ in range(30)
        ] + [
            {"generator_family": "family_b", "nearest_precursor_component": "component_2"}
            for _ in range(30)
        ] + [
            {"generator_family": "background", "nearest_precursor_component": "component_1"}
            for _ in range(240)
        ]
        _, adequate = coverage_audit(
            controls=controls,
            target_families={"family_a", "family_b"},
            component_ids={"component_1", "component_2"},
        )
        self.assertTrue(adequate)
        _, inadequate = coverage_audit(
            controls=controls,
            target_families={"family_a", "family_b", "family_c"},
            component_ids={"component_1", "component_2"},
        )
        self.assertFalse(inadequate)


if __name__ == "__main__":
    unittest.main()
