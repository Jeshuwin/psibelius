from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from protein_ensemble.corpus.data_expansion import read_csv, write_csv
from protein_ensemble.corpus.generator_compression import (
    build_generator_compression,
    coarse_contact,
    coarse_context,
    coarse_torsion,
)


def toy_shards() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for index in range(3):
        rows.append(
            {
                "shard_id": f"ligand_{index}",
                "source_structure": f"1AA{index}",
                "generator_id": "generator_ligand",
                "generator_type": "ligand_facing_generator",
                "torsion_signature": "alpha_right:6;phi_neg_mid;psi_neg_mid;omega_trans_6",
                "secondary_structure_signature": "helix_fragment",
                "contact_signature": "ligand_bound",
                "context_signature": "ligand_bound;ligands_1;metals_0;hydrated",
                "residue_start": 1,
                "residue_end": 6,
                "basin_id": "basin_a",
                "source_status": "metadata_context_shard",
            }
        )
    for index in range(2):
        rows.append(
            {
                "shard_id": f"metal_{index}",
                "source_structure": f"2BB{index}",
                "generator_id": "generator_metal",
                "generator_type": "metal_coordination_generator",
                "torsion_signature": "beta_extended:5;phi_neg_mid;psi_pos_mid;omega_trans_5",
                "secondary_structure_signature": "beta_fragment",
                "contact_signature": "metal_bound",
                "context_signature": "metal_bound;ligands_0;metals_1;hydrated",
                "residue_start": 4,
                "residue_end": 9,
                "basin_id": "basin_b",
                "source_status": "metadata_context_shard",
            }
        )
    rows.append(
        {
            "shard_id": "generic_0",
            "source_structure": "3CCC",
            "generator_id": "generator_generic",
            "generator_type": "generic_local_geometry_generator",
            "torsion_signature": "ramapath_pending_torsion_record",
            "secondary_structure_signature": "ss_pending_geometry_polymer_count_1",
            "contact_signature": "monomeric_or_single_chain",
            "context_signature": "unliganded_or_no_hetero;ligands_0;metals_0;dry",
            "residue_start": "",
            "residue_end": "",
            "basin_id": "basin_c",
            "source_status": "metadata_context_shard",
        }
    )
    return rows


def toy_clusters() -> list[dict[str, object]]:
    return [
        {
            "generator_id": "generator_ligand",
            "generator_type": "ligand_facing_generator",
            "member_count": 3,
            "representative_shard": "ligand_0",
            "representative_structure": "1AA0",
        },
        {
            "generator_id": "generator_metal",
            "generator_type": "metal_coordination_generator",
            "member_count": 2,
            "representative_shard": "metal_0",
            "representative_structure": "2BB0",
        },
        {
            "generator_id": "generator_generic",
            "generator_type": "generic_local_geometry_generator",
            "member_count": 1,
            "representative_shard": "generic_0",
            "representative_structure": "3CCC",
        },
    ]


class GeneratorCompressionTests(unittest.TestCase):
    def test_coarse_classifiers_do_not_treat_zero_metals_as_metal_support(self) -> None:
        self.assertEqual(coarse_context("ligand_bound;ligands_3;metals_0;hydrated"), "ligand_supported")
        self.assertEqual(coarse_context("unliganded_or_no_hetero;ligands_0;metals_0;dry"), "unliganded_or_dry")
        self.assertEqual(coarse_contact("monomeric_or_single_chain;unliganded_or_no_hetero"), "local_or_monomeric")
        self.assertEqual(coarse_torsion("alpha_right:6;phi_neg_mid;psi_neg_mid;omega_trans_6"), "alpha_right_core")

    def test_end_to_end_generator_compression(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shard_dir = root / "shards"
            shard_dir.mkdir()
            out_dir = root / "out"
            write_csv(shard_dir / "geometry_shards.csv", toy_shards())
            write_csv(shard_dir / "geometry_generator_clusters.csv", toy_clusters())
            write_csv(
                shard_dir / "shard_transition_atlas.csv",
                [
                    {
                        "source_shard": "unliganded_context_generator",
                        "target_shard": "ligand_facing_generator",
                        "context": "ligand_support",
                        "frequency": 2,
                        "mean_occupancy_change": 0.1,
                        "example_transitions": "toy",
                    }
                ],
            )
            shifts = root / "shifts.csv"
            counterfactual = root / "counterfactual.csv"
            write_csv(shifts, [{"transition_id": "toy", "delta_occupancy": "0.1"}])
            write_csv(counterfactual, [{"feature_removed": "remove_ligands", "delta_occupancy": "-0.2"}])

            metadata = build_generator_compression(
                shard_dir=shard_dir,
                out_dir=out_dir,
                basin_shift_path=shifts,
                counterfactual_shift_path=counterfactual,
            )

            self.assertEqual(metadata["raw_generator_count"], 3)
            self.assertLessEqual(metadata["family_count"], 3)
            coverage = read_csv(out_dir / "generator_coverage_curves.csv")
            self.assertEqual(coverage[0]["top_n_generators"], "10")
            self.assertAlmostEqual(float(coverage[0]["shard_coverage_fraction"]), 1.0)
            taxonomy = read_csv(out_dir / "generator_taxonomy.csv")
            self.assertEqual(len(taxonomy), 3)
            self.assertTrue((out_dir / "generator_compression_report.md").exists())
            context_shift = read_csv(out_dir / "context_generator_shift_table.csv")
            ligand_row = next(row for row in context_shift if row["context_feature"] == "ligand_support")
            self.assertGreater(float(ligand_row["effect_size"]), 0.0)
            transitions = read_csv(out_dir / "generator_transition_atlas.csv")
            self.assertEqual(transitions[0]["context_trigger"], "ligand_support")


if __name__ == "__main__":
    unittest.main()
