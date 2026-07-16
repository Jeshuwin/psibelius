from __future__ import annotations

import unittest
from pathlib import Path

from protein_ensemble.chunking.coupling import (
    build_coupling_graph,
    build_record_couplings,
    make_nodes,
    parse_offsets,
)
from protein_ensemble.chunking.registry import write_csv


class ChunkCouplingTests(unittest.TestCase):
    def test_parse_offsets_compact_ranges(self) -> None:
        self.assertEqual(parse_offsets("1-3;5;8-9"), frozenset({1, 2, 3, 5, 8, 9}))

    def test_build_record_couplings_adds_context_and_physical_relations(self) -> None:
        rows = [
            {
                "chunk_uid": "record:sequence_window:0",
                "source_dataset": "test",
                "source_record_id": "record",
                "chunk_type": "sequence_window",
                "ramapath_modes": "ganesha",
                "start_offset": "0",
                "end_offset": "5",
                "residue_offsets": "0-5",
                "residue_count": "6",
            },
            {
                "chunk_uid": "record:interface:1",
                "source_dataset": "test",
                "source_record_id": "record",
                "chunk_type": "interface_context_segment",
                "ramapath_modes": "ganesha;murugan_candidate",
                "start_offset": "2",
                "end_offset": "4",
                "residue_offsets": "2-4",
                "residue_count": "3",
            },
            {
                "chunk_uid": "record:turn:2",
                "source_dataset": "test",
                "source_record_id": "record",
                "chunk_type": "beta_turn_geometry",
                "ramapath_modes": "ganesha",
                "start_offset": "3",
                "end_offset": "6",
                "residue_offsets": "3-6",
                "residue_count": "4",
            },
        ]
        edge_rows = [
            {
                "chunk_uid": "record:turn:2",
                "source_dataset": "test",
                "source_record_id": "record",
                "edge_type": "turn_i_i3_ca_proxy",
                "residue_offset_i": "3",
                "residue_offset_j": "6",
            }
        ]

        nodes = make_nodes(rows)
        edges = build_record_couplings(nodes, edge_rows, max_edges_per_chunk=8)
        relations = {edge["ramapath_relation"] for edge in edges}

        self.assertIn("context_imprint_bias_candidate", relations)
        self.assertIn("stabilizing_physical_constraint", relations)

    def test_build_coupling_graph_from_files(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            registry = root / "chunk_registry.csv"
            chunk_edges = root / "chunk_edges.csv"
            write_csv(
                registry,
                [
                    {
                        "chunk_uid": "r:a",
                        "source_dataset": "test",
                        "source_record_id": "r",
                        "chunk_type": "alpha_helix_torsion_run",
                        "ramapath_modes": "ganesha",
                        "start_offset": "0",
                        "end_offset": "4",
                        "residue_offsets": "0-4",
                        "residue_count": "5",
                    },
                    {
                        "chunk_uid": "r:b",
                        "source_dataset": "test",
                        "source_record_id": "r",
                        "chunk_type": "sequence_window",
                        "ramapath_modes": "ganesha",
                        "start_offset": "2",
                        "end_offset": "8",
                        "residue_offsets": "2-8",
                        "residue_count": "7",
                    },
                ],
            )
            write_csv(chunk_edges, [])

            nodes, edges = build_coupling_graph(registry, chunk_edges)

            self.assertEqual(len(nodes), 2)
            self.assertEqual(len(edges), 1)
            self.assertEqual(edges[0]["evidence_types"], "overlap")


if __name__ == "__main__":
    unittest.main()
