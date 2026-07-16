from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from protein_ensemble.ensemble.context_presets import build_context_imprint
from protein_ensemble.ensemble.peg_inference import (
    clean_sequence,
    context_compatibility_score,
    read_csv,
    run_peg_inference,
)


class PegInferenceTests(unittest.TestCase):
    def test_context_preset_alias_and_custom_override(self) -> None:
        antibody = build_context_imprint("antibody")
        self.assertEqual(antibody.preset_id, "stable_soluble_antibody")
        self.assertEqual(antibody.redox_state, "oxidizing")

        custom = build_context_imprint("custom", pH=6.1, metals=("Zn",), redox_state="mixed_redox")
        self.assertEqual(custom.preset_id, "custom_user_defined")
        self.assertAlmostEqual(custom.pH, 6.1)
        self.assertEqual(custom.metals, ("Zn",))

    def test_clean_sequence_parses_fasta(self) -> None:
        parsed = clean_sequence(">toy\nACD E\n123fgx\n")
        self.assertEqual(parsed, "ACDEFGX")

    def test_context_score_changes_for_acidic_alternate_basin(self) -> None:
        sequence = "DEDEHHPGACDEDEHHPGAC"
        row = {
            "context_plausibility": "0.7",
            "basin_id": "B",
            "basin_role": "alternate_propagated_state",
            "representative_basin_summary": "beta_turn_boundary",
        }
        default_score, _ = context_compatibility_score(row, build_context_imprint("default_cellular"), sequence)
        acidic_score, labels = context_compatibility_score(row, build_context_imprint("acidic_endosomal"), sequence)

        self.assertGreater(acidic_score, default_score)
        self.assertIn("acidic_pressure", labels)

    def test_run_peg_inference_heuristic_exports_ranked_structures(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "peg"
            metadata = run_peg_inference(
                sequence="ACDEFGHIKLMNPQRSTVWYACDEFGHIK",
                out_dir=out_dir,
                context_preset=build_context_imprint("extracellular"),
                num_candidates=3,
                force_heuristic=True,
                max_plot_groups=1,
            )

            ranked = read_csv(out_dir / "ranked_ensemble.csv")
            self.assertEqual(metadata["mode"], "front_door_heuristic_fallback")
            self.assertEqual(len(ranked), 3)
            self.assertTrue((out_dir / "context_imprint.json").exists())
            self.assertEqual(len(list((out_dir / "structures").glob("*.pdb"))), 3)


if __name__ == "__main__":
    unittest.main()
