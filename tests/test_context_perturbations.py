from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from protein_ensemble.proteome.context_perturbations import (
    build_auto_zinc_scenarios,
    build_scenarios_from_csv,
    group_rows_by_context,
    scenario_id_for,
)


class ContextPerturbationTests(unittest.TestCase):
    def test_auto_zinc_scenarios_select_metal_coordination_residues(self) -> None:
        rows = [
            {
                "context_id": "ctx1",
                "chunk_id": "chunk",
                "accession": "P1",
                "gene_name": "GENE",
                "source": "alphafold",
                "structure_id": "AF-P1-F1",
                "uniprot_position": "10",
                "aa": "A",
                "zinc_context_flag": "False",
                "protein_packing_density_8A": "2",
            },
            {
                "context_id": "ctx1",
                "chunk_id": "chunk",
                "accession": "P1",
                "gene_name": "GENE",
                "source": "alphafold",
                "structure_id": "AF-P1-F1",
                "uniprot_position": "11",
                "aa": "C",
                "zinc_context_flag": "False",
                "protein_packing_density_8A": "5",
            },
        ]
        scenarios = build_auto_zinc_scenarios(rows, max_scenarios=10)
        self.assertEqual(len(scenarios), 1)
        self.assertEqual(scenarios[0].uniprot_position, 11)
        self.assertEqual(scenarios[0].element, "ZN")

    def test_build_scenarios_from_csv(self) -> None:
        rows = [
            {
                "context_id": "ctx1",
                "chunk_id": "chunk",
                "accession": "P1",
                "gene_name": "GENE",
                "source": "experimental_pdb",
                "structure_id": "1ABC",
                "uniprot_position": "42",
                "aa": "H",
            }
        ]
        rows_by_context = group_rows_by_context(rows)
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "scenarios.csv"
            path.write_text(
                "scenario_id,context_id,uniprot_position,element,residue_name,charge,placement_distance\n"
                "my_zinc,ctx1,42,zn,zn,2,2.1\n",
                encoding="utf-8",
            )
            scenarios = build_scenarios_from_csv(path, rows_by_context)

        self.assertEqual(len(scenarios), 1)
        self.assertEqual(scenarios[0].scenario_id, "my_zinc")
        self.assertEqual(scenarios[0].element, "ZN")
        self.assertEqual(scenarios[0].residue_name, "ZN")
        self.assertEqual(scenarios[0].placement_distance, 2.1)

    def test_scenario_id_for_is_stable(self) -> None:
        self.assertEqual(
            scenario_id_for("ctx A", 42, "ZN"),
            "whatif_ctx_A_ZN_42",
        )


if __name__ == "__main__":
    unittest.main()
