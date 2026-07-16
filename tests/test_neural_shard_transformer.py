from __future__ import annotations

import unittest

from protein_ensemble.corpus.neural_shard_transformer import (
    CONTEXT_KEYS,
    build_collate_fn,
    build_model_class,
    build_vocabs,
    encode_context_flags,
    encode_examples,
    require_torch,
)


class NeuralShardTransformerTests(unittest.TestCase):
    def test_encode_examples_preserves_geometry_targets(self) -> None:
        token_rows = [
            {
                "token_id": "shardtok_a",
                "generator_family": "family_a",
                "generator_subfamily": "sub_a",
            },
            {
                "token_id": "shardtok_b",
                "generator_family": "family_b",
                "generator_subfamily": "sub_b",
            },
        ]
        examples = [
            {
                "example_id": "example_1",
                "example_type": "fold_switch_transition_path",
                "token_sequence": "shardtok_a shardtok_b",
                "family_sequence": "family_a family_b",
                "target_next_token": "shardtok_b",
                "masked_index": "0",
                "masked_token": "shardtok_a",
                "context_flags": "metal_flag;precursor_flag",
                "precursor_label": "True",
                "transition_prone_label": "True",
            }
        ]
        vocabs, attrs = build_vocabs(token_rows, examples)
        rows = encode_examples(examples, vocabs, attrs)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["target_next_id"], vocabs["token_to_id"]["shardtok_b"])
        self.assertEqual(rows[0]["masked_token_id"], vocabs["token_to_id"]["shardtok_a"])
        self.assertEqual(rows[0]["target_family_id"], vocabs["family_to_id"]["family_a"])
        self.assertTrue(rows[0]["precursor_label"])

    def test_context_vector_and_tiny_model_forward(self) -> None:
        torch, nn, _ = require_torch()
        token_rows = [
            {
                "token_id": "shardtok_a",
                "generator_family": "family_a",
                "generator_subfamily": "sub_a",
            },
            {
                "token_id": "shardtok_b",
                "generator_family": "family_b",
                "generator_subfamily": "sub_b",
            },
        ]
        examples = [
            {
                "example_id": "example_2",
                "example_type": "local_shard_window",
                "token_sequence": "shardtok_a shardtok_b",
                "family_sequence": "family_a family_b",
                "target_next_token": "shardtok_b",
                "masked_index": "1",
                "masked_token": "shardtok_b",
                "context_flags": "ligand_flag",
            }
        ]
        vocabs, attrs = build_vocabs(token_rows, examples)
        rows = encode_examples(examples, vocabs, attrs)
        self.assertEqual(len(encode_context_flags("ligand_flag")), len(CONTEXT_KEYS))
        collate = build_collate_fn(
            torch,
            max_len=4,
            pad_id=vocabs["token_to_id"]["[PAD]"],
            mask_id=vocabs["token_to_id"]["[MASK]"],
            unk_family_id=vocabs["family_to_id"]["[UNK]"],
            unk_subfamily_id=vocabs["subfamily_to_id"]["[UNK]"],
        )
        batch = collate(rows)
        model_class = build_model_class(torch, nn)
        model = model_class(
            vocab_size=len(vocabs["token_to_id"]),
            family_size=len(vocabs["family_to_id"]),
            subfamily_size=len(vocabs["subfamily_to_id"]),
            d_model=16,
            n_heads=4,
            n_layers=1,
            max_len=4,
            dropout=0.0,
        )
        outputs = model(
            batch["masked_ids"],
            batch["masked_family_ids"],
            batch["masked_subfamily_ids"],
            batch["context_vectors"],
        )
        self.assertEqual(outputs["token_logits"].shape[-1], len(vocabs["token_to_id"]))
        self.assertEqual(outputs["family_logits"].shape[-1], len(vocabs["family_to_id"]))


if __name__ == "__main__":
    unittest.main()
