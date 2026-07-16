from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from protein_ensemble.corpus.cf_random_blind_validation import (
    build_cf_random_blind_validation,
    xrcc1_r399q_sequence,
)
from protein_ensemble.corpus.data_expansion import read_csv, write_csv


class CFRandomBlindValidationTests(unittest.TestCase):
    def test_xrcc1_r399q_mapping_blocks_when_outside_segment(self) -> None:
        sequence, status, local = xrcc1_r399q_sequence("MPEIRLR", "P18887_1_69")
        self.assertEqual(sequence, "MPEIRLR")
        self.assertEqual(status, "mutation_outside_current_segment")
        self.assertEqual(local, 0)

    def test_xrcc1_r399q_mapping_mutates_when_inside_segment(self) -> None:
        sequence, status, local = xrcc1_r399q_sequence("AAARAAA", "P18887_396_402")
        self.assertEqual(sequence, "AAAQAAA")
        self.assertEqual(status, "mutation_applied")
        self.assertEqual(local, 4)

    def test_build_adds_xrcc1_variant_row_as_same_family_state(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            unique = root / "unique"
            cf = root / "cf"
            code = root / "cf_random"
            out = root / "out"
            unique.mkdir()
            cf.mkdir()
            (code / "code").mkdir(parents=True)
            (code / "code" / "main.py").write_text("print('stub')\n", encoding="utf-8")
            write_csv(
                unique / "deduplicated_candidate_representatives.csv",
                [
                    {
                        "candidate_id": "xrcc1_rep",
                        "protein_id": "XRCC1",
                        "uniprot_id": "P18887",
                        "reference_pdb1": "",
                        "reference_chain1": "",
                        "novelty_class": "partial_neighbor_single_known_family",
                        "validation_tier": "Tier 3",
                    }
                ],
            )
            write_csv(
                cf / "cf_random_validation_candidates.csv",
                [
                    {
                        "candidate_id": "xrcc1_rep",
                        "sequence": "MPEIRLR",
                        "processed_segment": "P18887_1_69",
                        "switching_region": "1-69",
                    }
                ],
            )
            metadata = build_cf_random_blind_validation(
                uniqueness_dir=unique,
                cf_random_validation_dir=cf,
                cf_random_dir=code,
                out_dir=out,
            )
            self.assertEqual(metadata["blind_mode_candidates"], 2)
            rows = read_csv(out / "blind_mode_inputs.csv")
            variant = [row for row in rows if row["sequence_state"] == "Arg399Gln"][0]
            self.assertEqual(variant["variant_status"], "mutation_outside_current_segment")
            self.assertEqual(variant["blind_run_status"], "blocked_variant_outside_current_segment")


if __name__ == "__main__":
    unittest.main()
