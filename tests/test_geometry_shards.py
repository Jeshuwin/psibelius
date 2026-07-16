from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from protein_ensemble.corpus.data_expansion import read_csv, write_csv
from protein_ensemble.corpus.geometry_shards import (
    build_generator_clusters,
    build_geometry_shard_atlas,
    build_shard_transition_atlas,
    extract_metadata_shards,
    generator_type_for_shard,
    transition_generators,
)


def basin_rows() -> list[dict[str, object]]:
    return [
        {
            "pdb_id": "1AAA",
            "chain_id": "A",
            "basin_id": "basin_a",
            "cluster_size": 3,
            "ramapath_signature": "alpha_right:6;phi_neg_mid;psi_neg_mid",
            "secondary_structure_signature": "helix_fragment",
            "contact_signature": "monomeric_or_single_chain;ligand_bound",
            "context_signature": "ligand_bound;ligands_1;metals_0;hydrated",
        },
        {
            "pdb_id": "1AAB",
            "chain_id": "A",
            "basin_id": "basin_b",
            "cluster_size": 2,
            "ramapath_signature": "beta_extended:5;phi_neg_mid;psi_pos_far",
            "secondary_structure_signature": "beta_fragment",
            "contact_signature": "dimeric_or_two_chain;metal_bound",
            "context_signature": "metal_bound;ligands_0;metals_1;hydrated",
        },
    ]


def context_rows() -> list[dict[str, object]]:
    return [
        {
            "context_id": "context_a",
            "pdb_id": "1AAA",
            "context_fingerprint": "ligands=ATP;metals=none;waters=hydrated",
            "ligands": "ATP",
            "metals": "",
            "waters": "200",
            "interface_support": 0,
            "ligand_support": 0.2,
            "metal_support": 0,
        },
        {
            "context_id": "context_b",
            "pdb_id": "1AAB",
            "context_fingerprint": "ligands=none;metals=ZN;waters=hydrated",
            "ligands": "",
            "metals": "ZN",
            "waters": "100",
            "interface_support": 0.2,
            "ligand_support": 0,
            "metal_support": 0.33,
        },
    ]


class GeometryShardTests(unittest.TestCase):
    def test_generator_mapping_prioritizes_context(self) -> None:
        self.assertEqual(generator_type_for_shard("anything", "zinc_facing"), "zinc_coordination_generator")
        self.assertEqual(generator_type_for_shard("alpha_helix_torsion_run", ""), "helix_propagation_generator")
        self.assertEqual(
            generator_type_for_shard("basin_context_shard", "ligand_bound;ligands_3;metals_0;hydrated"),
            "ligand_facing_generator",
        )
        self.assertEqual(
            generator_type_for_shard(
                "basin_context_shard",
                "unliganded_or_no_hetero;ligands_0;metals_0;dry;monomeric_or_single_chain",
            ),
            "generic_local_geometry_generator",
        )
        self.assertEqual(
            generator_type_for_shard("basin_context_shard", "ligands=ATP;metals=none;waters=hydrated"),
            "ligand_facing_generator",
        )
        self.assertEqual(transition_generators("apo_holo", "ATP")[1], "ligand_facing_generator")
        self.assertEqual(transition_generators("metal", "ZN")[1], "metal_coordination_generator")

    def test_metadata_shards_and_clusters(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            basin = root / "basin.csv"
            context = root / "context.csv"
            write_csv(basin, basin_rows())
            write_csv(context, context_rows())

            shards = extract_metadata_shards(basin_space_path=basin, context_atlas_path=context, metadata_limit=0)
            clusters, membership = build_generator_clusters(shards)

            self.assertEqual(len(shards), 2)
            self.assertTrue(all(row["shard_id"] in membership for row in shards))
            self.assertGreaterEqual(len(clusters), 1)

    def test_shard_transition_atlas_uses_occupancy_deltas(self) -> None:
        transitions = [
            {"transition_id": "t1", "transition_type": "apo_holo", "context_driver": "ATP"},
            {"transition_id": "t2", "transition_type": "metal", "context_driver": "ZN"},
        ]
        shifts = [
            {"transition_id": "t1", "delta_occupancy": "0.2"},
            {"transition_id": "t1", "delta_occupancy": "-0.1"},
            {"transition_id": "t2", "delta_occupancy": "0.3"},
        ]

        rows = build_shard_transition_atlas(transitions, shifts)
        by_target = {row["target_shard"]: row for row in rows}

        self.assertAlmostEqual(by_target["ligand_facing_generator"]["mean_occupancy_change"], 0.2)
        self.assertAlmostEqual(by_target["metal_coordination_generator"]["mean_occupancy_change"], 0.3)

    def test_end_to_end_metadata_only_build(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            basin = root / "basin.csv"
            context = root / "context.csv"
            switching = root / "switching.csv"
            transitions = root / "transitions.csv"
            shifts = root / "shifts.csv"
            cf = root / "counterfactual.csv"
            benchmark = root / "benchmark.csv"
            manifest = root / "missing.jsonl"
            write_csv(basin, basin_rows())
            write_csv(context, context_rows())
            write_csv(switching, [{"atlas_id": "toy"}])
            write_csv(transitions, [{"transition_id": "t1", "transition_type": "apo_holo", "context_driver": "ATP"}])
            write_csv(shifts, [{"transition_id": "t1", "context_driver": "ATP", "delta_occupancy": "0.2"}])
            write_csv(cf, [{"feature_removed": "remove_ligands", "delta_occupancy": "-0.2"}])
            write_csv(benchmark, [{"benchmark_id": "b1"}])
            manifest.write_text("", encoding="utf-8")

            metadata = build_geometry_shard_atlas(
                out_dir=root / "out",
                pisces_manifest=manifest,
                basin_space_path=basin,
                context_atlas_path=context,
                switching_atlas_path=switching,
                context_transition_path=transitions,
                basin_shift_path=shifts,
                counterfactual_shift_path=cf,
                benchmark_path=benchmark,
                geometry_limit=0,
                metadata_limit=0,
            )

            self.assertEqual(metadata["metadata_shard_count"], 2)
            self.assertTrue((root / "out" / "geometry_generator_clusters.csv").exists())
            self.assertGreaterEqual(len(read_csv(root / "out" / "context_generator_shift_table.csv")), 1)


if __name__ == "__main__":
    unittest.main()
