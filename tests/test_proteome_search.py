from __future__ import annotations

import unittest

from protein_ensemble.proteome.search import (
    best_ungapped_window,
    parse_uniprot_header,
    signature_anchors,
)


class ProteomeSearchTests(unittest.TestCase):
    def test_parse_uniprot_header(self) -> None:
        header = (
            ">sp|P47992|XCL1_HUMAN Lymphotactin OS=Homo sapiens "
            "OX=9606 GN=XCL1 PE=1 SV=1"
        )
        accession, entry_name, gene_name, protein_name, organism = parse_uniprot_header(header)
        self.assertEqual(accession, "P47992")
        self.assertEqual(entry_name, "XCL1_HUMAN")
        self.assertEqual(gene_name, "XCL1")
        self.assertEqual(protein_name, "Lymphotactin")
        self.assertEqual(organism, "Homo sapiens")

    def test_best_ungapped_window_finds_mutated_xcl1_fragment(self) -> None:
        query = "DPQATWVRDCVRSMDRKSNTRN"
        target = "MRLLILALLGICSLTAYIVEGVGSEVSDKRTCVSLTTQRLPVSRIKTYTITEGSLRAVIFITKRGLKVCADPQATWVRDVVRSMDRKSNTRNNMIQ"
        match = best_ungapped_window(query, target)
        self.assertIsNotNone(match)
        self.assertGreaterEqual(match.identity, 0.95)
        self.assertEqual(match.mismatches, 1)

    def test_signature_anchors(self) -> None:
        self.assertEqual(signature_anchors("ABCDEFGHIKLMNO", k=7), ["ABCDEFG", "HIKLMNO"])


if __name__ == "__main__":
    unittest.main()

