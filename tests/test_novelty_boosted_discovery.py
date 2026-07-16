from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from protein_ensemble.corpus.data_expansion import read_csv, write_csv
from protein_ensemble.corpus.novelty_boosted_discovery import (
    build_novelty_boosted_discovery,
    geometry_plausibility,
    novelty_boosted_score,
    support_counts,
)


class NoveltyBoostedDiscoveryTests(unittest.TestCase):
    def token_attributes(self) -> dict[str, dict[str, str]]:
        return {
            "tok_a": {
                "token_id": "tok_a",
                "generator_family": "family_a",
                "torsion_signature": "alpha_right:8;beta_extended:2;phi_neg_mid;psi_near_zero;omega_trans_24",
                "secondary_structure_signature": "helix_like_window",
                "contact_signature": "local_sequential_topology",
            },
            "tok_b": {
                "token_id": "tok_b",
                "generator_family": "family_x",
                "torsion_signature": "alpha_right:7;beta_extended:3;phi_neg_mid;psi_near_zero;omega_trans_24",
                "secondary_structure_signature": "helix_like_window",
                "contact_signature": "local_sequential_topology",
            },
        }

    def candidate_row(self) -> dict[str, str]:
        return {
            "example_id": "candidate_1",
            "source_family": "source_1",
            "shard_tokens": "tok_a tok_b",
            "generator_family": "family_a family_x",
            "transition_family_pair": "family_a->family_x",
            "coverage_class": "partial_neighbor_single_known_family",
            "context_flags": "metal_flag;precursor_flag",
            "benchmark_class": "external_same_sequence_transition_family",
            "fold_switch_likelihood": "0.52",
            "atlas_gap_score": "0.70",
            "neural_transition_score": "0.65",
            "same_sequence_ambiguity_signal": "0.7",
            "precursor_family_signal": "1.0",
            "precursor_label": "True",
            "transition_prone_label": "True",
            "deterministic_target_rank": "0",
            "neural_target_rank": "2",
            "hybrid_target_rank": "1",
            "used_neural_reranking": "True",
        }

    def test_geometry_gate_accepts_consistent_shard_path(self) -> None:
        geom = geometry_plausibility(self.candidate_row(), self.token_attributes())
        self.assertTrue(geom["geometry_gate_pass"])
        self.assertGreaterEqual(geom["geometry_plausibility_score"], 0.56)
        self.assertEqual(geom["geometry_reason_codes"], "geometry_plausible")

    def test_geometry_gate_blocks_missing_shard_tokens(self) -> None:
        row = dict(self.candidate_row())
        row["shard_tokens"] = "tok_missing tok_b"
        geom = geometry_plausibility(row, self.token_attributes())
        self.assertFalse(geom["geometry_gate_pass"])
        self.assertIn("missing_shard_tokens", geom["geometry_reason_codes"])

    def test_novelty_score_boosts_context_but_keeps_geometry_gate(self) -> None:
        rows = [self.candidate_row()]
        scored = novelty_boosted_score(rows[0], support_counts(rows), self.token_attributes())
        self.assertTrue(scored["geometry_gate_pass"])
        self.assertGreater(scored["context_shift_evidence_score"], 0.25)
        self.assertGreater(scored["novelty_boosted_score"], 0.4)
        self.assertIn("plausible", scored["novelty_discovery_label"])

    def test_build_writes_required_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            previous = root / "previous"
            grammar = root / "grammar"
            out = root / "out"
            previous.mkdir()
            grammar.mkdir()
            row = self.candidate_row()
            weak = dict(row)
            weak.update(
                {
                    "example_id": "candidate_missing",
                    "source_family": "source_2",
                    "shard_tokens": "tok_missing",
                    "generator_family": "family_y",
                    "transition_family_pair": "family_y->family_z",
                    "coverage_class": "truly_novel_family_pair",
                    "context_flags": "geometry_only",
                    "fold_switch_likelihood": "0.7",
                }
            )
            write_csv(previous / "external_fold_switch_candidate_scores.csv", [row, weak])
            write_csv(previous / "external_fold_switch_candidate_shortlist.csv", [row])
            write_csv(
                grammar / "shard_tokenization_manifest.csv",
                [
                    {"token_id": key, **value}
                    for key, value in self.token_attributes().items()
                ],
            )

            metadata = build_novelty_boosted_discovery(
                previous_discovery_dir=previous,
                shard_grammar_dir=grammar,
                out_dir=out,
                shortlist_limit=10,
            )
            self.assertEqual(metadata["scored_candidates"], 2)
            self.assertEqual(metadata["shortlist_rows"], 1)
            self.assertTrue((out / "novelty_threshold_report.md").exists())
            self.assertTrue((out / "novelty_context_transition_report.md").exists())
            shortlist = read_csv(out / "novelty_boosted_candidate_shortlist.csv")
            self.assertEqual(shortlist[0]["example_id"], "candidate_1")


if __name__ == "__main__":
    unittest.main()
