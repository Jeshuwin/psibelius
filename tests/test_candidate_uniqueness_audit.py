from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from protein_ensemble.corpus.candidate_uniqueness_audit import build_candidate_uniqueness_audit
from protein_ensemble.corpus.data_expansion import read_csv, write_csv


class CandidateUniquenessAuditTests(unittest.TestCase):
    def test_collapses_multiple_novel_rows_to_one_uniprot_representative(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cf_dir = root / "cf"
            external_dir = root / "external"
            novelty_dir = root / "novelty"
            out_dir = root / "out"
            cf_dir.mkdir()
            external_dir.mkdir()
            novelty_dir.mkdir()
            rows = []
            for index in range(6):
                rows.append(
                    {
                        "candidate_id": f"xcl1_{index}",
                        "example_id": f"xcl1_{index}",
                        "protein": "XCL1",
                        "uniprot_id": "P47992",
                        "sequence": "ACDEFG",
                        "source_family": f"ss_pair_{index}",
                        "context_cluster_id": "cluster_x",
                        "novelty_class": "truly_novel_family_pair",
                        "validation_priority_bucket": "truly_novel_family_pair",
                        "peg_novelty_score": "0.45",
                        "peg_priority_score": "0.36",
                        "geometry_plausibility_score": "1.0",
                        "precursor_ambiguity_score": "0.2",
                        "context_shift_evidence_score": "0.54",
                        "neural_transition_score": "0.01",
                        "transition_family_pair": "family_a->family_a",
                        "reference_pdb1": "1AAA",
                        "reference_chain1": "A",
                        "reference_pdb2": "2AAA",
                        "reference_chain2": "A",
                    }
                )
            rows.append(
                {
                    "candidate_id": "snca_1",
                    "example_id": "snca_1",
                    "protein": "SNCA",
                    "uniprot_id": "P37840",
                    "sequence": "HHHHHH",
                    "source_family": "ss_pair_snca",
                    "context_cluster_id": "cluster_s",
                    "novelty_class": "near_neighbor_known_families_new_transition",
                    "validation_priority_bucket": "near_neighbor_known_family_new_transition",
                    "peg_novelty_score": "0.55",
                    "peg_priority_score": "0.43",
                    "geometry_plausibility_score": "0.84",
                    "precursor_ambiguity_score": "0.6",
                    "context_shift_evidence_score": "0.76",
                    "neural_transition_score": "0.02",
                    "transition_family_pair": "family_b->family_c",
                }
            )
            write_csv(cf_dir / "cf_random_validation_candidates.csv", rows)
            write_csv(external_dir / "external_fold_switch_candidate_shortlist.csv", rows[:1])
            write_csv(
                external_dir / "external_discovery_ranking.csv",
                [{"source_family": "ss_pair_snca", "rank": "1", "recommendation": "queue"}],
            )
            write_csv(novelty_dir / "novelty_boosted_candidate_shortlist.csv", rows)
            write_csv(
                novelty_dir / "novelty_context_family_clusters.csv",
                [{"cluster_id": "cluster_x", "example_ids": ";".join(f"xcl1_{i}" for i in range(6))}],
            )

            metadata = build_candidate_uniqueness_audit(
                cf_random_dir=cf_dir,
                external_discovery_dir=external_dir,
                novelty_dir=novelty_dir,
                out_dir=out_dir,
            )
            self.assertEqual(metadata["transition_rows_audited"], 7)
            self.assertEqual(metadata["unique_representative_candidates"], 2)
            reps = read_csv(out_dir / "deduplicated_candidate_representatives.csv")
            self.assertEqual(len(reps), 2)
            xcl1 = [row for row in reps if row["uniprot_id"] == "P47992"][0]
            self.assertEqual(xcl1["candidate_row_count"], "6")
            review = (out_dir / "xcl1_novelty_review.md").read_text(encoding="utf-8")
            self.assertIn("not six independent candidate proteins", review)


if __name__ == "__main__":
    unittest.main()
