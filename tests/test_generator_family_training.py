from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from protein_ensemble.corpus.data_expansion import read_csv, write_csv
from protein_ensemble.ensemble.basin_occupancy import save_model, train_occupancy_model
from protein_ensemble.ensemble.generator_family_training import (
    build_family_training_examples,
    choose_family,
    load_compression_resources,
    run_generator_family_training,
)


def compression_tables(root: Path) -> Path:
    comp = root / "compression"
    comp.mkdir()
    write_csv(
        comp / "generator_family_statistics.csv",
        [
            {
                "family_id": "family_helix",
                "family_name": "backbone_hbond_generator:helix:context_unspecified",
                "generator_type": "backbone_hbond_generator",
                "secondary_class": "helix",
                "context_class": "context_unspecified",
                "generator_count": 2,
                "subfamily_count": 1,
                "shard_count": 50,
                "shard_coverage_fraction": 0.5,
                "context_feature": "baseline_geometry_support",
                "context_to_basin_effect": 0.0,
            },
            {
                "family_id": "family_ligand",
                "family_name": "ligand_facing_generator:secondary_pending:ligand_supported",
                "generator_type": "ligand_facing_generator",
                "secondary_class": "secondary_pending",
                "context_class": "ligand_supported",
                "generator_count": 1,
                "subfamily_count": 1,
                "shard_count": 30,
                "shard_coverage_fraction": 0.3,
                "context_feature": "ligand_support",
                "context_to_basin_effect": 0.2,
            },
            {
                "family_id": "family_sheet",
                "family_name": "beta_sheet_pairing_generator:sheet_pair:context_unspecified",
                "generator_type": "beta_sheet_pairing_generator",
                "secondary_class": "sheet_pair",
                "context_class": "context_unspecified",
                "generator_count": 1,
                "subfamily_count": 1,
                "shard_count": 20,
                "shard_coverage_fraction": 0.2,
                "context_feature": "baseline_geometry_support",
                "context_to_basin_effect": 0.0,
            },
        ],
    )
    write_csv(
        comp / "generator_taxonomy.csv",
        [
            {
                "family_id": "family_helix",
                "family_name": "backbone_hbond_generator:helix:context_unspecified",
                "subfamily_id": "sub_helix",
                "subfamily_name": "alpha_right_core:hydrogen_bonded",
                "generator_id": "gen_helix",
                "generator_type": "backbone_hbond_generator",
                "member_count": 50,
                "torsion_class": "alpha_right_core",
                "secondary_class": "helix",
                "contact_class": "hydrogen_bonded",
                "context_class": "context_unspecified",
                "representative_shard": "shard_helix",
                "representative_structure": "1AAA",
                "source_mix": "coordinate_torsion_shard:50",
            },
            {
                "family_id": "family_ligand",
                "family_name": "ligand_facing_generator:secondary_pending:ligand_supported",
                "subfamily_id": "sub_ligand",
                "subfamily_name": "ramapath_pending:ligand_contact",
                "generator_id": "gen_ligand",
                "generator_type": "ligand_facing_generator",
                "member_count": 30,
                "torsion_class": "ramapath_pending",
                "secondary_class": "secondary_pending",
                "contact_class": "ligand_contact",
                "context_class": "ligand_supported",
                "representative_shard": "shard_ligand",
                "representative_structure": "2BBB",
                "source_mix": "metadata_context_shard:30",
            },
            {
                "family_id": "family_sheet",
                "family_name": "beta_sheet_pairing_generator:sheet_pair:context_unspecified",
                "subfamily_id": "sub_sheet",
                "subfamily_name": "beta_extended_core:sheet_pairing",
                "generator_id": "gen_sheet",
                "generator_type": "beta_sheet_pairing_generator",
                "member_count": 20,
                "torsion_class": "beta_extended_core",
                "secondary_class": "sheet_pair",
                "contact_class": "sheet_pairing",
                "context_class": "context_unspecified",
                "representative_shard": "shard_sheet",
                "representative_structure": "3CCC",
                "source_mix": "coordinate_torsion_shard:20",
            },
        ],
    )
    write_csv(
        comp / "generator_prototypes.csv",
        [
            {"family_id": "family_helix", "subfamily_id": "sub_helix", "prototype_generator": "gen_helix", "prototype_shard": "shard_helix"},
            {"family_id": "family_ligand", "subfamily_id": "sub_ligand", "prototype_generator": "gen_ligand", "prototype_shard": "shard_ligand"},
            {"family_id": "family_sheet", "subfamily_id": "sub_sheet", "prototype_generator": "gen_sheet", "prototype_shard": "shard_sheet"},
        ],
    )
    write_csv(comp / "context_generator_shift_table.csv", [{"context_feature": "ligand_support", "effect_size": 0.2}])
    write_csv(
        comp / "generator_transition_atlas.csv",
        [
            {
                "source_generator": "unliganded_context_generator",
                "target_generator": "ligand_facing_generator",
                "source_family": "external_1",
                "target_family": "family_ligand",
                "context_trigger": "ligand_support",
                "frequency": 2,
                "occupancy_shift_magnitude": 0.1,
                "example_transitions": "toy",
            }
        ],
    )
    return comp


def basin_rows(group: str, *, heldout: bool = False, ligand: float = 0.0) -> list[dict[str, object]]:
    targets = {"A": 0.55, "B": 0.25, "C": 0.1, "D": 0.06, "E": 0.04}
    rows = []
    for basin, target in targets.items():
        rows.append(
            {
                "protein": "toy_protein",
                "chunk_id": group,
                "state_pair": "toy_state",
                "context_preset": "ligand_bound" if ligand else "default_cellular",
                "basin_id": basin,
                "basin_role": "dominant_or_start_state" if basin == "A" else "alternate",
                "sequence": "ACDEFGHIKLMNPQRSTVWY",
                "group_key": group,
                "target_occupancy": target,
                "target_score": target,
                "ligand_count_scaled": ligand,
                "ligand_support": ligand,
                "fold_id": 0 if heldout else 1,
                "heldout_benchmark_flag": heldout,
                "occupancy_estimate": target,
            }
        )
    return rows


class GeneratorFamilyTrainingTests(unittest.TestCase):
    def test_choose_family_prefers_ligand_context_when_ligand_signal_is_present(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            comp = compression_tables(Path(tmp))
            resources = load_compression_resources(comp)
            family = choose_family({"basin_id": "A", "ligand_count_scaled": 1.0}, resources)
            self.assertEqual(family["family_id"], "family_ligand")

    def test_end_to_end_family_training_writes_requested_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            comp = compression_tables(root)
            train = root / "train.csv"
            heldout = root / "heldout.csv"
            train_rows = basin_rows("train_group", ligand=0.0)
            heldout_rows = basin_rows("heldout_group", heldout=True, ligand=1.0)
            write_csv(train, train_rows)
            write_csv(heldout, heldout_rows)
            raw_model_path = root / "raw_model.json"
            raw_model = train_occupancy_model(train_rows + heldout_rows, holdout_fold=-1)
            save_model(raw_model, raw_model_path)

            examples, _, family_ids, subfamily_ids, _ = build_family_training_examples(
                training_examples_path=train,
                heldout_benchmark_path=heldout,
                compression_dir=comp,
            )
            self.assertIn("family_ligand", family_ids)
            self.assertIn("sub_ligand", subfamily_ids)
            self.assertEqual(len(examples), 10)

            metadata = run_generator_family_training(
                out_dir=root / "out",
                compression_dir=comp,
                training_examples_path=train,
                heldout_benchmark_path=heldout,
                raw_occupancy_model_path=raw_model_path,
            )

            self.assertEqual(metadata["family_count"], 3)
            self.assertTrue((root / "out" / "generator_family_training_examples.csv").exists())
            self.assertTrue((root / "out" / "generator_family_occupancy_model.json").exists())
            self.assertTrue((root / "out" / "generator_family_transition_atlas.csv").exists())
            self.assertTrue((root / "out" / "family_level_occupancy_report.md").exists())
            self.assertGreaterEqual(len(read_csv(root / "out" / "raw_vs_compressed_hierarchy_comparison.csv")), 1)


if __name__ == "__main__":
    unittest.main()
