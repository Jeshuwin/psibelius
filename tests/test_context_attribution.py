from __future__ import annotations

import unittest

from protein_ensemble.ensemble.context_attribution import (
    attribution_for_sequence,
    counterfactual_presets,
    ramapath_region_for,
    residue_feature_weight,
)
from protein_ensemble.ensemble.context_presets import build_context_imprint


class TinyContextModel:
    feature_names = [
        "basin_A",
        "basin_B",
        "basin_C",
        "basin_D",
        "basin_E",
        "metal_support",
        "interface_support",
        "pH_scaled",
    ]
    temperature = 0.35

    def predict_score(self, features):
        data = dict(zip(self.feature_names, features))
        basin_a = data.get("basin_A", 0.0)
        basin_b = data.get("basin_B", 0.0)
        basin_c = data.get("basin_C", 0.0)
        basin_e = data.get("basin_E", 0.0)
        return (
            0.15
            + 0.30 * basin_a
            + 0.20 * basin_b * data.get("metal_support", 0.0)
            + 0.18 * basin_c * data.get("interface_support", 0.0)
            + 0.12 * basin_e * (1.0 - data.get("pH_scaled", 0.0))
        )


class ContextAttributionTests(unittest.TestCase):
    def test_counterfactual_presets_include_removing_zinc_and_interface(self) -> None:
        preset = build_context_imprint("antigen_bound")
        variants = counterfactual_presets(preset)
        features = {str(row["feature"]) for row in variants}

        self.assertIn("zinc", features)
        self.assertIn("interface", features)
        self.assertIn("pH", features)

    def test_residue_weights_match_chemical_intuition(self) -> None:
        self.assertGreater(residue_feature_weight("C", "zinc"), residue_feature_weight("A", "zinc"))
        self.assertGreater(residue_feature_weight("H", "pH"), residue_feature_weight("L", "pH"))
        self.assertIn("metal_ligating", ramapath_region_for("metals", "B"))

    def test_attribution_for_sequence_emits_counterfactuals_chunks_and_residues(self) -> None:
        result = attribution_for_sequence(
            sequence="ACDEHIKLMNPQRSTVWY" * 5,
            protein_id="toy",
            base_context=build_context_imprint("antigen_bound"),
            model=TinyContextModel(),
        )

        self.assertGreater(len(result["counterfactuals"]), 0)
        self.assertGreater(len(result["attributions"]), 0)
        self.assertGreater(len(result["chunks"]), 0)
        self.assertGreater(len(result["residues"]), 0)
        self.assertTrue(any(row["feature"] in {"zinc", "metals", "interface"} for row in result["attributions"]))


if __name__ == "__main__":
    unittest.main()
