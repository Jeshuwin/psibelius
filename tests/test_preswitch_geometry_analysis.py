from __future__ import annotations

import unittest

from protein_ensemble.corpus.preswitch_geometry_analysis import (
    GeometryDescriptor,
    classify_match,
    descriptor_distance,
)


def descriptor(
    shard_id: str,
    family: str,
    subfamily: str,
    torsion: str = "alpha_right:8;phi_neg_mid;psi_neg_mid",
    contact: str = "seq_edges:20;spatial_edges:40;long_range:8;ca8_contacts:5",
    secondary: str = "alpha_right:8",
    sequence: str = "AAAAAAAA",
) -> GeometryDescriptor:
    return GeometryDescriptor(
        shard_id=shard_id,
        pair_id="pair_1",
        side="A",
        pdb_chain="1ABCA",
        sequence=sequence,
        residue_window="1-8",
        generator_family=family,
        generator_subfamily=subfamily,
        secondary_class="helix",
        secondary_signature=secondary,
        torsion_signature=torsion,
        contact_signature=contact,
        sequence_length=len(sequence),
        generator_key=f"{family}:{subfamily}:{torsion}:{contact}:{secondary}",
    )


class PreSwitchGeometryAnalysisTests(unittest.TestCase):
    def test_subfamily_match_is_detected(self) -> None:
        left = descriptor("s1", "family_a", "sub_a")
        right = descriptor("s2", "family_a", "sub_a", torsion="alpha_right:7;turn_bridge:1;phi_neg_mid;psi_neg_mid")
        distance = descriptor_distance(left, right)
        self.assertEqual(classify_match(left, right, distance), "subfamily_match")
        self.assertEqual(distance["family_distance"], 0.0)

    def test_geometry_neighborhood_can_link_different_families(self) -> None:
        left = descriptor("s1", "family_a", "sub_a")
        right = descriptor("s2", "family_b", "sub_b", sequence="AAAAAAAT")
        distance = descriptor_distance(left, right)
        self.assertLessEqual(distance["geometry_distance"], 0.42)
        self.assertEqual(classify_match(left, right, distance), "geometry_neighborhood_match")

    def test_distinct_mechanism_for_far_geometry(self) -> None:
        left = descriptor("s1", "family_a", "sub_a")
        right = descriptor(
            "s2",
            "family_b",
            "sub_b",
            torsion="beta_extended:8;phi_neg_far;psi_pos_mid",
            contact="seq_edges:2;spatial_edges:4;long_range:0;ca8_contacts:0",
            secondary="beta_extended:8",
            sequence="VVVVVVVV",
        )
        distance = descriptor_distance(left, right)
        self.assertGreater(distance["geometry_distance"], 0.42)
        self.assertEqual(classify_match(left, right, distance), "distinct_mechanism_class")


if __name__ == "__main__":
    unittest.main()
