from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from protein_ensemble.corpus.data_expansion import read_csv, write_csv
from protein_ensemble.corpus.same_sequence_context import (
    build_same_sequence_context_explorer,
    context_delta,
    parse_segment,
    sequence_identity,
)


def write_toy_inputs(root: Path) -> dict[str, Path]:
    family_examples = root / "family_examples.csv"
    fusion = root / "fusion.csv"
    compressed = root / "compressed.csv"
    taxonomy = root / "taxonomy.csv"
    shards = root / "shards.csv"
    sequence = "ACDEFGHIKLMNPQRSTVWY"
    family_rows = []
    for group_key, context, ligand, interface, state_pair in (
        ("PTEST_1_20|1AAA_A->1AAA_A|default", "default", 0.0, 0.0, "toy_experimental_pdb_1AAA_A->toy_experimental_pdb_1AAA_A"),
        ("PTEST_1_20|1AAA_A->1AAA_B|ligand", "ligand", 1.0, 1.0, "toy_experimental_pdb_1AAA_A->toy_experimental_pdb_1AAA_B"),
    ):
        for basin, target in {"A": 0.7, "B": 0.2, "C": 0.1}.items():
            family_rows.append(
                {
                    "group_key": group_key,
                    "protein": "TOY",
                    "chunk_id": "PTEST_1_20",
                    "state_pair": state_pair,
                    "context_preset": context,
                    "basin_id": basin,
                    "sequence": sequence,
                    "target_occupancy": target,
                    "ligand_count_scaled": ligand,
                    "interface_context_flag": interface,
                    "interface_support": interface,
                    "pH_scaled": 0.5,
                    "source_ligand_types": "ATP" if ligand else "",
                }
            )
    write_csv(family_examples, family_rows)
    fusion_rows = [
        {
            "group_key": "PTEST_1_20|1AAA_A->1AAA_A|default",
            "protein": "TOY",
            "chunk_id": "PTEST_1_20",
            "context_id": "default",
            "context_category": "general",
            "target_top_basin": "A",
            "predicted_top_basin": "A",
            "top_basin_hit": True,
            "final_A": 0.7,
            "final_B": 0.2,
            "final_C": 0.1,
            "final_D": 0.0,
            "final_E": 0.0,
            "raw_A": 0.7,
            "raw_B": 0.2,
            "raw_C": 0.1,
            "raw_D": 0.0,
            "raw_E": 0.0,
            "family_prior_A": 0.7,
            "family_prior_B": 0.2,
            "family_prior_C": 0.1,
            "family_prior_D": 0.0,
            "family_prior_E": 0.0,
        },
        {
            "group_key": "PTEST_1_20|1AAA_A->1AAA_B|ligand",
            "protein": "TOY",
            "chunk_id": "PTEST_1_20",
            "context_id": "ligand",
            "context_category": "apo_holo_or_ligand",
            "target_top_basin": "B",
            "predicted_top_basin": "B",
            "top_basin_hit": True,
            "final_A": 0.25,
            "final_B": 0.6,
            "final_C": 0.1,
            "final_D": 0.05,
            "final_E": 0.0,
            "raw_A": 0.3,
            "raw_B": 0.55,
            "raw_C": 0.1,
            "raw_D": 0.05,
            "raw_E": 0.0,
            "family_prior_A": 0.2,
            "family_prior_B": 0.65,
            "family_prior_C": 0.1,
            "family_prior_D": 0.05,
            "family_prior_E": 0.0,
        },
    ]
    write_csv(fusion, fusion_rows)
    write_csv(
        compressed,
        [
            {
                "group_key": "PTEST_1_20|1AAA_A->1AAA_A|default",
                "active_family": "family_helix",
                "active_family_name": "backbone_hbond_generator:helix:context_unspecified",
                "active_subfamily": "sub_helix",
                "active_context_feature": "baseline_geometry_support",
                "active_representative_shard": "shard_helix",
            },
            {
                "group_key": "PTEST_1_20|1AAA_A->1AAA_B|ligand",
                "active_family": "family_ligand",
                "active_family_name": "ligand_facing_generator:secondary_pending:ligand_supported",
                "active_subfamily": "sub_ligand",
                "active_context_feature": "ligand_support",
                "active_representative_shard": "shard_ligand",
            },
        ],
    )
    write_csv(
        taxonomy,
        [
            {"family_id": "family_helix", "family_name": "backbone_hbond_generator:helix:context_unspecified", "secondary_class": "helix", "contact_class": "hydrogen_bonded", "torsion_class": "alpha_right_core"},
            {"family_id": "family_ligand", "family_name": "ligand_facing_generator:secondary_pending:ligand_supported", "secondary_class": "secondary_pending", "contact_class": "ligand_contact", "torsion_class": "ramapath_pending"},
        ],
    )
    write_csv(
        shards,
        [
            {"shard_id": "shard_helix", "torsion_signature": "alpha_right", "secondary_structure_signature": "helix", "contact_signature": "hbond", "source_status": "coordinate_torsion_shard"},
            {"shard_id": "shard_ligand", "torsion_signature": "ramapath_pending", "secondary_structure_signature": "secondary_pending", "contact_signature": "ligand", "source_status": "metadata_context_shard"},
        ],
    )
    return {
        "family_examples": family_examples,
        "fusion": fusion,
        "compressed": compressed,
        "taxonomy": taxonomy,
        "shards": shards,
    }


class SameSequenceContextTests(unittest.TestCase):
    def test_parse_segment_and_sequence_identity(self) -> None:
        self.assertEqual(parse_segment("P47992_41_114"), ("P47992", "41", "114"))
        self.assertAlmostEqual(sequence_identity("ACDE", "ACDF"), 0.75)

    def test_context_delta_detects_ligand_and_interface_shift(self) -> None:
        delta = context_delta(
            {"ligand_count_scaled": 0.0, "interface_context_flag": 0.0, "source_ligand_types": ""},
            {"ligand_count_scaled": 1.0, "interface_context_flag": 1.0, "source_ligand_types": "ATP"},
        )
        self.assertGreater(delta["ligand_difference"], 0.5)
        self.assertGreater(delta["interface_difference"], 0.5)
        self.assertGreater(delta["context_delta_score"], 0.1)

    def test_end_to_end_same_sequence_context_explorer(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = write_toy_inputs(root)
            metadata = build_same_sequence_context_explorer(
                out_dir=root / "out",
                family_examples_path=paths["family_examples"],
                fusion_benchmark_path=paths["fusion"],
                compressed_benchmark_path=paths["compressed"],
                taxonomy_path=paths["taxonomy"],
                shard_path=paths["shards"],
            )
            self.assertEqual(metadata["node_count"], 2)
            self.assertEqual(metadata["pair_count"], 1)
            self.assertTrue((root / "out" / "same_sequence_shard_manifest.csv").exists())
            self.assertTrue((root / "out" / "same_sequence_shard_graph_edges.csv").exists())
            pairs = read_csv(root / "out" / "same_sequence_shard_pairs.csv")
            self.assertEqual(pairs[0]["generator_family_shift"], "True")
            self.assertEqual(pairs[0]["basin_shift"], "True")
            self.assertTrue((root / "out" / "reports").exists())


if __name__ == "__main__":
    unittest.main()
