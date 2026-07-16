from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from protein_ensemble.proteome.resolve_structures import (
    load_candidate_chunks,
    parse_pdb_chain_ranges,
    parse_uniprot_pdb_xrefs,
)


class ProteomeResolveStructureTests(unittest.TestCase):
    def test_load_candidate_chunks_deduplicates_signatures(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "hits.csv"
            path.write_text(
                "accession,gene_name,protein_name,protein_length,signature_id,match_class,"
                "identity,proteome_hit_score,chunk_start_1based,chunk_end_1based,chunk_sequence\n"
                "P47992,XCL1,Lymphotactin,114,xcl1_seed,calibration_xcl1,1.0,0.84,41,114,ABCDE\n"
                "P47992,XCL1,Lymphotactin,114,extant_2hdmA_2n54B,calibration_xcl1,0.95,0.64,41,114,ABCDE\n",
                encoding="utf-8",
            )
            chunks = load_candidate_chunks(path)

        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0].accession, "P47992")
        self.assertEqual(chunks[0].chunk_start, 41)
        self.assertEqual(chunks[0].chunk_end, 114)
        self.assertEqual(chunks[0].signature_ids, ["xcl1_seed", "extant_2hdmA_2n54B"])
        self.assertAlmostEqual(chunks[0].best_identity, 1.0)

    def test_parse_pdb_chain_ranges_handles_multiple_chains(self) -> None:
        xrefs = parse_pdb_chain_ranges(
            "P47992",
            "2HDM",
            "A/B=22-114, C=30-90",
            "NMR",
            "-",
        )
        self.assertEqual([(xref.chain_id, xref.uniprot_start, xref.uniprot_end) for xref in xrefs], [
            ("A", 22, 114),
            ("B", 22, 114),
            ("C", 30, 90),
        ])

    def test_parse_uniprot_pdb_xrefs(self) -> None:
        payload = {
            "uniProtKBCrossReferences": [
                {
                    "database": "PDB",
                    "id": "2HDM",
                    "properties": [
                        {"key": "Method", "value": "NMR"},
                        {"key": "Resolution", "value": "-"},
                        {"key": "Chains", "value": "A=22-114"},
                    ],
                },
                {"database": "AlphaFoldDB", "id": "P47992"},
            ]
        }
        xrefs = parse_uniprot_pdb_xrefs("P47992", payload)
        self.assertEqual(len(xrefs), 1)
        self.assertEqual(xrefs[0].pdb_id, "2HDM")
        self.assertEqual(xrefs[0].chain_id, "A")


if __name__ == "__main__":
    unittest.main()
