from __future__ import annotations

import unittest

from protein_ensemble.chunking.propagation import (
    PairKey,
    build_chunk_states,
    directed_edges_for_pair,
    simulate_propagation,
)


class ChunkPropagationTests(unittest.TestCase):
    def test_build_states_scores_nucleation_from_transition_and_degree(self) -> None:
        pair = PairKey("toy", "P0", "GENE", "stateA", "stateB", "A", "B")
        transition_rows = [
            {
                "uniprot_position": "10",
                "torsion_displacement_deg": "120",
                "context_change_score": "4",
                "external_contact_delta": "2",
                "ligand_atom_delta_6A": "0",
                "ion_count_delta_6A": "0",
                "zinc_count_delta_6A": "0",
            },
            {
                "uniprot_position": "11",
                "torsion_displacement_deg": "80",
                "context_change_score": "2",
                "external_contact_delta": "1",
                "ligand_atom_delta_6A": "0",
                "ion_count_delta_6A": "0",
                "zinc_count_delta_6A": "0",
            },
        ]
        node_rows = {
            "chunkA": {
                "chunk_uid": "chunkA",
                "source_record_id": "stateA",
                "source_dataset": "test",
                "chunk_type": "alpha_helix_torsion_run",
                "node_class": "secondary_torsion",
                "start_offset": "0",
                "end_offset": "1",
                "residue_count": "2",
            },
            "chunkB": {
                "chunk_uid": "chunkB",
                "source_record_id": "stateA",
                "source_dataset": "test",
                "chunk_type": "interface_context_segment",
                "node_class": "context_imprint",
                "start_offset": "0",
                "end_offset": "1",
                "residue_count": "2",
            },
        }
        residue_rows = {
            "chunkA": [
                {"residue_offset": "0", "uniprot_position": "10", "ramachandran_basin": "alpha_right"},
                {"residue_offset": "1", "uniprot_position": "11", "ramachandran_basin": "alpha_right"},
            ],
            "chunkB": [
                {"residue_offset": "0", "uniprot_position": "10", "ramachandran_basin": "alpha_right"},
            ],
        }
        edges = [
            {
                "chunk_uid_a": "chunkA",
                "chunk_uid_b": "chunkB",
                "coupling_score": "5",
                "ramapath_relation": "context_imprint_bias_candidate",
            }
        ]

        states = build_chunk_states(pair, transition_rows, node_rows, residue_rows, edges)

        self.assertGreater(states["chunkA"].nucleation_score, 0)
        self.assertGreater(states["chunkB"].nucleation_score, 0)
        self.assertIn("mean_torsion", states["chunkA"].evidence)

    def test_context_edges_direct_from_context_to_structure(self) -> None:
        pair = PairKey("toy", "P0", "GENE", "stateA", "stateB", "A", "B")
        transition_rows = [{"uniprot_position": "10", "torsion_displacement_deg": "90", "context_change_score": "3"}]
        node_rows = {
            "struct": {
                "chunk_uid": "struct",
                "source_record_id": "stateA",
                "source_dataset": "test",
                "chunk_type": "alpha_helix_torsion_run",
                "node_class": "secondary_torsion",
                "start_offset": "0",
                "end_offset": "0",
                "residue_count": "1",
            },
            "context": {
                "chunk_uid": "context",
                "source_record_id": "stateA",
                "source_dataset": "test",
                "chunk_type": "interface_context_segment",
                "node_class": "context_imprint",
                "start_offset": "0",
                "end_offset": "0",
                "residue_count": "1",
            },
        }
        residues = {
            "struct": [{"residue_offset": "0", "uniprot_position": "10"}],
            "context": [{"residue_offset": "0", "uniprot_position": "10"}],
        }
        states = build_chunk_states(pair, transition_rows, node_rows, residues, [])
        edges = [
            {
                "chunk_uid_a": "struct",
                "chunk_uid_b": "context",
                "coupling_score": "10",
                "ramapath_relation": "context_imprint_bias_candidate",
                "context_chunk_types": "interface_context_segment",
            }
        ]

        directed = directed_edges_for_pair(states, edges)

        self.assertEqual(directed[0]["source_chunk"], "context")
        self.assertEqual(directed[0]["target_chunk"], "struct")

    def test_simulate_propagation_activates_neighbors(self) -> None:
        pair = PairKey("toy", "P0", "GENE", "stateA", "stateB", "A", "B")
        transition_rows = [{"uniprot_position": "10", "torsion_displacement_deg": "120", "context_change_score": "4"}]
        node_rows = {
            uid: {
                "chunk_uid": uid,
                "source_record_id": "stateA",
                "source_dataset": "test",
                "chunk_type": "sequence_window",
                "node_class": "sequence_window",
                "start_offset": str(index),
                "end_offset": str(index),
                "residue_count": "1",
            }
            for index, uid in enumerate(["a", "b"])
        }
        residues = {uid: [{"residue_offset": "0", "uniprot_position": "10"}] for uid in ["a", "b"]}
        states = build_chunk_states(pair, transition_rows, node_rows, residues, [])
        states["a"].nucleation_score = 1.0
        directed = [{"source_chunk": "a", "target_chunk": "b", "influence_weight": 1.0}]

        cascade = simulate_propagation(states, directed, "a", max_steps=3, activation_threshold=0.01)

        self.assertEqual([row["chunk_uid"] for row in cascade], ["a", "b"])


if __name__ == "__main__":
    unittest.main()
