from __future__ import annotations

import unittest

from protein_ensemble.corpus.shard_grammar import (
    EMBEDDING_DIM,
    canonical_token_row,
    deterministic_embedding,
    expert_for_flags,
    token_id_for,
)


class ShardGrammarTests(unittest.TestCase):
    def test_token_id_is_signature_stable(self) -> None:
        row = {
            "generator_family": "family_a",
            "generator_subfamily": "sub_a",
            "secondary_structure_signature": "alpha_right:4",
            "torsion_signature": "phi_neg_mid;psi_neg_mid",
            "contact_signature": "seq_edges:6",
            "context_signature": "context_unspecified",
            "basin_id": "basin_a",
        }
        self.assertEqual(token_id_for(row), token_id_for(dict(row)))
        changed = dict(row)
        changed["contact_signature"] = "seq_edges:2"
        self.assertNotEqual(token_id_for(row), token_id_for(changed))

    def test_canonical_token_uses_taxonomy_for_raw_generator(self) -> None:
        token = canonical_token_row(
            row={
                "shard_id": "shard_1",
                "generator_id": "generator_1",
                "secondary_structure_signature": "alpha_right:4",
                "torsion_signature": "phi_neg_mid",
                "contact_signature": "seq_edges:6",
            },
            taxonomy_by_generator={
                "generator_1": {
                    "family_id": "family_1",
                    "subfamily_id": "subfamily_1",
                }
            },
            source="unit",
            token_kind="unit_shard",
        )
        self.assertEqual(token["generator_family"], "family_1")
        self.assertEqual(token["generator_subfamily"], "subfamily_1")
        self.assertTrue(str(token["token_id"]).startswith("shardtok_"))

    def test_embedding_and_expert_routing(self) -> None:
        row = {
            "generator_family": "family_a",
            "generator_subfamily": "sub_a",
            "secondary_structure_signature": "alpha_right:4",
            "torsion_signature": "phi_neg_mid",
            "contact_signature": "seq_edges:6",
            "context_signature": "metal_or_ion_nearby",
            "basin_id": "",
        }
        token_id = token_id_for(row)
        embedding = deterministic_embedding(token_id, row)
        self.assertEqual(embedding.shape, (EMBEDDING_DIM,))
        self.assertEqual(expert_for_flags("metal_flag;precursor_flag"), "fold_switch_precursor_expert")
        self.assertEqual(expert_for_flags("metal_flag;interface_flag"), "metal_geometry_expert")
        self.assertEqual(expert_for_flags("interface_flag"), "interface_geometry_expert")
        self.assertEqual(expert_for_flags("ligand_flag"), "ligand_geometry_expert")
        self.assertEqual(expert_for_flags("geometry_only"), "baseline_geometry_expert")


if __name__ == "__main__":
    unittest.main()
