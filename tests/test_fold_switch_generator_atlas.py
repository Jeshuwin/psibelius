from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from protein_ensemble.corpus.data_expansion import read_csv, write_csv
from protein_ensemble.corpus.fold_switch_generator_atlas import build_fold_switch_generator_atlas, parse_range


class FoldSwitchGeneratorAtlasTests(unittest.TestCase):
    def test_parse_range_orders_bounds(self) -> None:
        self.assertEqual(parse_range("24-12"), (12, 24))
        self.assertEqual(parse_range("bad"), (0, 0))

    def test_end_to_end_fold_switch_generator_atlas(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            metrics = root / "pairs.csv"
            ranges = root / "ranges.txt"
            shards = root / "geometry_shards.csv"
            taxonomy = root / "generator_taxonomy.csv"
            prototypes = root / "generator_prototypes.csv"
            basins = root / "basin_space_manifest.csv"
            torsions = root / "torsions"
            torsions.mkdir()
            context = root / "residue_context_features.csv"
            recovery = root / "transition_recovery_candidates.csv"
            write_csv(
                metrics,
                [
                    {
                        "Fold1": "1aaa_A",
                        "Fold2": "2bbb_B",
                        "wTM-score": 0.81,
                        "wRMSD": 3.2,
                        "fsTM-score": 0.31,
                        "fsRMSD": 10.4,
                        "SeqID": 100.0,
                    }
                ],
            )
            ranges.write_text("# pdb1,pdb2,pred1,pred2\n1aaa_A,2bbb_B,1-20,1-20,5-18,6-19\n", encoding="utf-8")
            write_csv(
                shards,
                [
                    {
                        "shard_id": "shard_helix",
                        "pdb_id": "1AAA",
                        "chain_id": "A",
                        "residue_start": 1,
                        "residue_end": 24,
                        "generator_id": "gen_helix",
                        "generator_type": "backbone_hbond_generator",
                        "torsion_signature": "alpha:20",
                        "secondary_structure_signature": "helix_like_window",
                        "context_signature": "context_unspecified",
                        "basin_id": "basin_a",
                    },
                    {
                        "shard_id": "shard_sheet",
                        "pdb_id": "2BBB",
                        "chain_id": "B",
                        "residue_start": 1,
                        "residue_end": 24,
                        "generator_id": "gen_sheet",
                        "generator_type": "beta_sheet_pairing_generator",
                        "torsion_signature": "beta:20",
                        "secondary_structure_signature": "sheet_pair_window",
                        "context_signature": "context_unspecified",
                        "basin_id": "basin_b",
                    },
                ],
            )
            write_csv(
                taxonomy,
                [
                    {
                        "family_id": "family_helix",
                        "family_name": "backbone_hbond_generator:helix:context_unspecified",
                        "subfamily_id": "sub_helix",
                        "subfamily_name": "alpha_right_core:hydrogen_bonded",
                        "generator_id": "gen_helix",
                        "generator_type": "backbone_hbond_generator",
                        "member_count": 20,
                        "secondary_class": "helix",
                        "context_class": "context_unspecified",
                        "representative_shard": "shard_helix",
                    },
                    {
                        "family_id": "family_sheet",
                        "family_name": "beta_sheet_pairing_generator:sheet_pair:context_unspecified",
                        "subfamily_id": "sub_sheet",
                        "subfamily_name": "beta_extended_core:sheet_pairing",
                        "generator_id": "gen_sheet",
                        "generator_type": "beta_sheet_pairing_generator",
                        "member_count": 10,
                        "secondary_class": "sheet_pair",
                        "context_class": "context_unspecified",
                        "representative_shard": "shard_sheet",
                    },
                ],
            )
            write_csv(
                prototypes,
                [
                    {"family_id": "family_helix", "prototype_generator": "gen_helix", "prototype_shard": "shard_helix", "context_feature": "baseline_geometry_support"},
                    {"family_id": "family_sheet", "prototype_generator": "gen_sheet", "prototype_shard": "shard_sheet", "context_feature": "baseline_geometry_support"},
                ],
            )
            write_csv(
                basins,
                [
                    {"pdb_id": "1AAA", "chain_id": "A", "basin_id": "basin_a", "basin_key": "helix_basin"},
                    {"pdb_id": "2BBB", "chain_id": "B", "basin_id": "basin_b", "basin_key": "sheet_basin"},
                ],
            )
            write_csv(context, [])
            write_csv(
                recovery,
                [
                    {
                        "source_family": "family_helix",
                        "target_family": "family_sheet",
                        "recovery_score": 0.9,
                    }
                ],
            )
            out_dir = root / "out"
            metadata = build_fold_switch_generator_atlas(
                out_dir=out_dir,
                pair_metrics_path=metrics,
                range_file_path=ranges,
                geometry_shards_path=shards,
                generator_taxonomy_path=taxonomy,
                generator_prototypes_path=prototypes,
                basin_space_path=basins,
                torsion_dir=torsions,
                context_features_path=context,
                transition_recovery_candidates_path=recovery,
            )
            self.assertEqual(metadata["pair_count"], 1)
            self.assertEqual(metadata["transition_count"], 1)
            self.assertTrue((out_dir / "fold_switch_pair_manifest.csv").exists())
            self.assertTrue((out_dir / "fold_switch_shard_manifest.csv").exists())
            self.assertTrue((out_dir / "fold_switch_generator_manifest.csv").exists())
            self.assertTrue((out_dir / "fold_switch_generator_transitions.csv").exists())
            self.assertTrue((out_dir / "generator_switch_frequency.csv").exists())
            self.assertTrue((out_dir / "generator_switch_network.csv").exists())
            self.assertTrue((out_dir / "generator_transition_recovery_benchmark.csv").exists())
            self.assertTrue((out_dir / "generator_to_basin_shift.csv").exists())
            self.assertTrue((out_dir / "context_generator_transition.csv").exists())
            self.assertTrue((out_dir / "fold_switch_grammar.csv").exists())
            self.assertTrue((out_dir / "fold_switch_grammar_report.md").exists())
            transitions = read_csv(out_dir / "fold_switch_generator_transitions.csv")
            self.assertEqual(transitions[0]["source_generator"], "family_helix")
            self.assertEqual(transitions[0]["target_generator"], "family_sheet")
            benchmark = read_csv(out_dir / "generator_transition_recovery_summary.csv")
            self.assertIn("generator_level_transition_recovery", {row["model"] for row in benchmark})


if __name__ == "__main__":
    unittest.main()
