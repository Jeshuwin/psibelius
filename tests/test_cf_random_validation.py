from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from protein_ensemble.corpus.cf_random_validation import build_cf_random_validation
from protein_ensemble.corpus.data_expansion import read_csv, write_csv


class CFRandomValidationTests(unittest.TestCase):
    def write_fixture(self, root: Path) -> tuple[Path, Path, Path, Path, Path]:
        novelty = root / "novelty"
        same = root / "same"
        grammar = root / "grammar"
        cf_random = root / "cf_random"
        msa_root = root / "msa"
        for path in (novelty, same, grammar, cf_random / "code", msa_root):
            path.mkdir(parents=True, exist_ok=True)
        (cf_random / "code" / "main.py").write_text("print('cf-random stub')\n", encoding="utf-8")
        shortlist = [
            {
                "example_id": "novel_1",
                "source_id": "ss_pair_1",
                "source_family": "ss_pair_1",
                "shard_tokens": "tok_a tok_b",
                "generator_family": "family_a family_b",
                "target_family": "family_b",
                "transition_family_pair": "family_a->family_b",
                "coverage_class": "truly_novel_family_pair",
                "novelty_boosted_score": "0.62",
                "novelty_boosted_priority_score": "0.51",
                "geometry_gate_pass": "True",
                "geometry_plausibility_score": "0.9",
            },
            {
                "example_id": "near_1",
                "source_id": "ss_pair_1",
                "source_family": "ss_pair_1",
                "shard_tokens": "tok_a tok_b",
                "generator_family": "family_a family_c",
                "target_family": "family_c",
                "transition_family_pair": "family_a->family_c",
                "coverage_class": "near_neighbor_known_families_new_transition",
                "novelty_boosted_score": "0.58",
                "novelty_boosted_priority_score": "0.47",
                "geometry_gate_pass": "True",
                "geometry_plausibility_score": "0.85",
            },
            {
                "example_id": "partial_1",
                "source_id": "ss_pair_1",
                "source_family": "ss_pair_1",
                "shard_tokens": "tok_a tok_b",
                "generator_family": "family_a family_d",
                "target_family": "family_d",
                "transition_family_pair": "family_a->family_d",
                "coverage_class": "partial_neighbor_single_known_family",
                "novelty_boosted_score": "0.56",
                "novelty_boosted_priority_score": "0.45",
                "geometry_gate_pass": "True",
                "geometry_plausibility_score": "0.83",
            },
        ]
        write_csv(novelty / "novelty_boosted_candidate_shortlist.csv", shortlist)
        write_csv(
            novelty / "novelty_context_family_clusters.csv",
            [
                {
                    "cluster_id": "cluster_1",
                    "example_ids": "novel_1;near_1;partial_1",
                }
            ],
        )
        write_csv(
            same / "same_sequence_shard_manifest.csv",
            [
                {
                    "node_id": "node_a",
                    "sequence": "ACDEFGHIKLMNPQRSTVWY",
                    "protein": "TESTP",
                    "uniprot_id": "PTEST",
                    "processed_segment": "PTEST_1_20",
                    "segment_start": "1",
                    "segment_end": "20",
                    "state_a_pdb": "1ABC",
                    "state_a_chain": "A",
                    "state_b_pdb": "2ABC",
                    "state_b_chain": "B",
                },
                {
                    "node_id": "node_b",
                    "sequence": "ACDEFGHIKLMNPQRSTVWY",
                    "protein": "TESTP",
                    "uniprot_id": "PTEST",
                    "processed_segment": "PTEST_1_20",
                    "segment_start": "1",
                    "segment_end": "20",
                    "state_a_pdb": "1ABC",
                    "state_a_chain": "A",
                    "state_b_pdb": "2ABC",
                    "state_b_chain": "B",
                },
            ],
        )
        write_csv(
            same / "same_sequence_shard_pairs.csv",
            [
                {
                    "pair_id": "ss_pair_1",
                    "node_a": "node_a",
                    "node_b": "node_b",
                    "processed_segment": "PTEST_1_20",
                    "context_a": "apo",
                    "context_b": "metal_bound",
                    "context_delta_score": "0.8",
                    "transition_interpretation": "likely_context_driven_geometry_shift",
                }
            ],
        )
        write_csv(
            grammar / "shard_tokenization_manifest.csv",
            [
                {
                    "token_id": "tok_a",
                    "residue_start": "1",
                    "residue_end": "12",
                    "sequence": "ACDEFGHIKLMN",
                    "source_structure": "1ABCA",
                },
                {
                    "token_id": "tok_b",
                    "residue_start": "9",
                    "residue_end": "20",
                    "sequence": "KLMNPQRSTVWY",
                    "source_structure": "2ABCB",
                },
            ],
        )
        msa_dir = msa_root / "novel_1-search"
        msa_dir.mkdir()
        (msa_dir / "0.a3m").write_text("\n".join(f">seq{i}\nACDEFGHIKLMNPQRSTVWY" for i in range(10)), encoding="utf-8")
        return novelty, same, grammar, cf_random, msa_root

    def test_build_validation_candidates_and_triage_without_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            novelty, same, grammar, cf_random, msa_root = self.write_fixture(root)
            out = root / "out"
            metadata = build_cf_random_validation(
                novelty_dir=novelty,
                same_sequence_dir=same,
                shard_grammar_dir=grammar,
                cf_random_dir=cf_random,
                msa_root=msa_root,
                out_dir=out,
                max_partial_neighbor=1,
            )
            self.assertEqual(metadata["validation_candidates"], 3)
            candidates = read_csv(out / "cf_random_validation_candidates.csv")
            self.assertEqual(candidates[0]["validation_priority_bucket"], "truly_novel_family_pair")
            self.assertEqual(candidates[0]["sequence"], "ACDEFGHIKLMNPQRSTVWY")
            self.assertEqual(candidates[0]["msa_status"], "usable_msa")
            triage = read_csv(out / "cf_random_candidate_triage.csv")
            self.assertEqual(triage[0]["triage_label"], "ambiguous_insufficient_msa")

    def test_ingests_fake_cf_random_tm_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            novelty, same, grammar, cf_random, msa_root = self.write_fixture(root)
            out = root / "out"
            result_root = root / "results"
            result_dir = result_root / "novel_1"
            result_dir.mkdir(parents=True)
            write_csv(
                result_dir / "TMScore_fs_random-MSA_novel_1.csv",
                [
                    {"tm_ref1": "0.82", "tm_ref2": "0.35", "plddt": "80"},
                    {"tm_ref1": "0.38", "tm_ref2": "0.76", "plddt": "78"},
                ],
            )
            build_cf_random_validation(
                novelty_dir=novelty,
                same_sequence_dir=same,
                shard_grammar_dir=grammar,
                cf_random_dir=cf_random,
                msa_root=msa_root,
                result_root=result_root,
                out_dir=out,
                max_partial_neighbor=1,
            )
            results = read_csv(out / "cf_random_results.csv")
            self.assertEqual(results[0]["cf_random_execution_status"], "completed_outputs_parsed")
            self.assertEqual(results[0]["cf_random_recovered_two_conformations"], "True")
            triage = read_csv(out / "cf_random_candidate_triage.csv")
            self.assertEqual(triage[0]["triage_label"], "PEG + CF-random supported")


if __name__ == "__main__":
    unittest.main()
