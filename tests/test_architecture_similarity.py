from __future__ import annotations

import numpy as np

from protein_ensemble.benchmarks.architecture_similarity import (
    SseSegment,
    kabsch_distances,
    needleman_wunsch,
    sse_order_similarity,
    sse_type_order_similarity,
    _lcs_similarity,
    _local_ca_scale,
)


def test_global_alignment_preserves_matched_indices() -> None:
    columns = needleman_wunsch("ACDE", "ADE")
    pairs = [(column.reference_index, column.mobile_index) for column in columns if column.reference_index is not None and column.mobile_index is not None]
    assert pairs == [(0, 0), (2, 1), (3, 2)]


def test_sse_order_similarity_rewards_same_order_with_length_tolerance() -> None:
    reference = [SseSegment("H", 0, 9), SseSegment("E", 15, 20)]
    similar = [SseSegment("H", 0, 7), SseSegment("E", 12, 18)]
    reversed_order = [SseSegment("E", 0, 5), SseSegment("H", 10, 19)]
    assert sse_order_similarity(reference, similar) > 0.75
    assert sse_order_similarity(reference, reversed_order) < sse_order_similarity(reference, similar)
    assert sse_type_order_similarity(reference, similar) == 1.0


def test_kabsch_distances_remove_a_rigid_rotation() -> None:
    reference = np.asarray([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 2.0, 0.0]])
    mobile = reference @ np.asarray([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]) + 7.0
    distances, rmsd, tm_like = kabsch_distances(reference, mobile)
    assert np.allclose(distances, 0.0, atol=1e-7)
    assert rmsd < 1e-7
    assert tm_like > 0.999999


def test_shard_run_lcs_penalizes_changed_local_geometry_grammar() -> None:
    assert _lcs_similarity(["alpha_right", "turn_bridge", "beta_extended"], ["alpha_right", "turn_bridge", "beta_extended"]) == 1.0
    assert _lcs_similarity(["alpha_right", "turn_bridge", "beta_extended"], ["alpha_right", "loop_or_boundary", "beta_extended"]) < 1.0


def test_local_ca_scale_is_translation_invariant() -> None:
    ca = np.asarray([[0.0, 0.0, 0.0], [3.8, 0.0, 0.0], [7.6, 0.0, 0.0]])
    assert np.isclose(_local_ca_scale(ca, 1), _local_ca_scale(ca + 100.0, 1))
