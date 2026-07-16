from __future__ import annotations

import unittest

from protein_ensemble.corpus.pdbe_experimental import (
    assign_nonredundant_clusters,
    build_residue_annotations,
    context_summary_to_peg_row,
    parse_domain_mappings,
    parse_uniprot_mappings,
    stage_for_corpus_row,
)


def sample_bundle():
    return {
        "uniprot": {
            "1abc": {
                "UniProt": {
                    "P00001": {
                        "name": "TOY_HUMAN",
                        "identifier": "TOY_HUMAN",
                        "mappings": [
                            {
                                "entity_id": 1,
                                "chain_id": "A",
                                "struct_asym_id": "A",
                                "unp_start": 10,
                                "unp_end": 12,
                                "start": {"residue_number": 1, "author_residue_number": 101},
                                "end": {"residue_number": 3, "author_residue_number": 103},
                                "identity": 0.99,
                                "coverage": 0.75,
                            }
                        ],
                    }
                }
            }
        },
        "pfam": {
            "1abc": {
                "Pfam": {
                    "PF00001": {
                        "name": "Toy domain",
                        "mappings": [
                            {
                                "entity_id": 1,
                                "chain_id": "A",
                                "struct_asym_id": "A",
                                "start": {"residue_number": 2},
                                "end": {"residue_number": 3},
                            }
                        ],
                    }
                }
            }
        },
        "cath": {"1abc": {"CATH": {}}},
        "scop": {"1abc": {"SCOP": {}}},
        "residues": {
            "1abc": {
                "molecules": [
                    {
                        "entity_id": 1,
                        "chains": [
                            {
                                "struct_asym_id": "A",
                                "residues": [
                                    {"residue_number": 1, "residue_name": "ALA", "author_residue_number": 101, "observed_ratio": 1.0},
                                    {"residue_number": 2, "residue_name": "MSE", "author_residue_number": 102, "observed_ratio": 1.0},
                                    {"residue_number": 3, "residue_name": "GLY", "author_residue_number": 103, "observed_ratio": 0.5},
                                ],
                            }
                        ],
                    }
                ]
            }
        },
        "validation": {
            "1abc": {
                "molecules": [
                    {
                        "entity_id": 1,
                        "chains": [
                            {
                                "chain_id": "A",
                                "models": [
                                    {
                                        "model_id": 1,
                                        "residues": [
                                            {"residue_number": 2, "outlier_types": ["clashes", "rama"]}
                                        ],
                                    }
                                ],
                            }
                        ],
                    }
                ]
            }
        },
    }


class PDBeExperimentalCorpusTests(unittest.TestCase):
    def test_sifts_and_domain_parsers_extract_ranges(self) -> None:
        bundle = sample_bundle()
        mappings = parse_uniprot_mappings(bundle, "1abc")
        domains = parse_domain_mappings(bundle, "1abc")

        self.assertEqual(mappings[0]["uniprot_accession"], "P00001")
        self.assertEqual(mappings[0]["unp_start"], 10)
        self.assertEqual(domains[0]["domain_id"], "PF00001")
        self.assertEqual(domains[0]["pdb_start"], 2)

    def test_residue_annotations_map_sifts_domains_and_validation(self) -> None:
        rows = build_residue_annotations(pdb_id="1abc", bundle=sample_bundle(), chain_id="A")

        self.assertEqual(rows[0]["uniprot_residue_number"], 10)
        self.assertEqual(rows[1]["uniprot_residue_number"], 11)
        self.assertEqual(rows[1]["pfam_ids"], "PF00001")
        self.assertIn("clashes", rows[1]["validation_outlier_types"])
        self.assertTrue(rows[1]["is_modified_residue"])

    def test_nonredundant_clustering_preserves_benchmark_cases(self) -> None:
        rows = [
            {
                "chain_key": "rep",
                "sequence": "ACDEFGHIKLMNPQRSTVWY",
                "resolution": 1.5,
                "benchmark_preserve_flag": False,
            },
            {
                "chain_key": "redundant",
                "sequence": "ACDEFGHIKLMNPQRSTVWY",
                "resolution": 2.0,
                "benchmark_preserve_flag": False,
            },
            {
                "chain_key": "preserved",
                "sequence": "ACDEFGHIKLMNPQRSTVWY",
                "resolution": 2.5,
                "benchmark_preserve_flag": True,
            },
        ]

        clustered, assignments = assign_nonredundant_clusters(rows, identity_threshold=0.9)

        by_key = {row["chain_key"]: row for row in clustered}
        self.assertTrue(by_key["rep"]["representative_selected"])
        self.assertFalse(by_key["redundant"]["representative_selected"])
        self.assertTrue(by_key["preserved"]["representative_selected"])
        self.assertEqual(len({row["cluster_id"] for row in assignments}), 2)

    def test_stage_and_peg_context_bridge(self) -> None:
        row = {
            "chain_key": "1ABC_A",
            "pdb_id": "1ABC",
            "chain_id": "A",
            "sequence_length": 100,
            "source_ligand_count": 1,
            "source_ion_count": 0,
            "source_has_waters": True,
            "representative_selected": True,
            "validation_outlier_fraction": 0.01,
            "resolution": 1.8,
            "source_ligand_types": "ATP",
            "source_ion_types": "",
            "cluster_id": "nr_000001",
            "curriculum_stage": "B_switch_context_sensitive",
            "uniprot_accession": "P00001",
        }
        self.assertEqual(stage_for_corpus_row(row), "B_switch_context_sensitive")

        bridge = context_summary_to_peg_row(
            row,
            {"biological_assembly_used": "biological_assembly_1", "interface_residue_count": 4},
            chunk_id="1ABC_A",
        )
        self.assertEqual(bridge["source"], "pdbe_experimental_mmcif")
        self.assertEqual(bridge["external_interface_residue_count"], 4)
        self.assertEqual(bridge["chunk_end_1based"], 100)


if __name__ == "__main__":
    unittest.main()
