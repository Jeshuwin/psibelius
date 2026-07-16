from __future__ import annotations

import unittest

from protein_ensemble.benchmarks.fold_switchers import (
    find_subsequence_with_wildcards,
    longest_common_substring,
    parse_pdb_chain_token,
)


class FoldSwitcherUtilityTests(unittest.TestCase):
    def test_parse_pdb_chain_token(self) -> None:
        self.assertEqual(parse_pdb_chain_token("1ceeB"), ("1CEEB", "1CEE", "B"))
        self.assertEqual(parse_pdb_chain_token("6c6s_D"), ("6C6SD", "6C6S", "D"))
        self.assertEqual(parse_pdb_chain_token("7AF2AAA"), ("7AF2AAA", "7AF2", "AAA"))

    def test_find_subsequence_with_wildcards(self) -> None:
        self.assertEqual(find_subsequence_with_wildcards("ABCDE", "BCX"), (1, 4))
        self.assertIsNone(find_subsequence_with_wildcards("ABCDE", "BXDZ"))

    def test_longest_common_substring(self) -> None:
        result = longest_common_substring(
            [
                "PGDKVIITEGAFEGFQAIFTEPDGEARSMLLLNLINKEIKHSVKNTEFRKL",
                "KVIITEGAFEGFQAIFTEPDGEARSMLLLNLINKEIKHSVKN",
            ],
            min_length=20,
        )
        self.assertIsNotNone(result)
        sequence, positions = result or ("", [])
        self.assertEqual(sequence, "KVIITEGAFEGFQAIFTEPDGEARSMLLLNLINKEIKHSVKN")
        self.assertEqual(positions, [(3, 45), (0, 42)])


if __name__ == "__main__":
    unittest.main()
