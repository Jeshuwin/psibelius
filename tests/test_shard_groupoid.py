from protein_ensemble.benchmarks.shard_groupoid import (
    arrows_from_rows,
    composable_paths,
    groupoid_evidence_summary,
    reverse_pairs,
)


def row(edge_id: str, source: str, target: str, source_context: str, target_context: str) -> dict[str, str]:
    return {
        "edge_id": edge_id,
        "protein": "P1",
        "source_state_node": source,
        "target_state_node": target,
        "context_a": source_context,
        "context_b": target_context,
    }


def test_exact_context_reversal_is_counted_once() -> None:
    rows = [row("forward", "A", "B", "apo", "holo"), row("reverse", "B", "A", "holo", "apo")]
    assert len(reverse_pairs(arrows_from_rows(rows))) == 1
    assert groupoid_evidence_summary(rows)["reverse_arrow_fraction"] == 1.0


def test_context_mismatch_is_not_a_physical_reverse() -> None:
    rows = [row("forward", "A", "B", "apo", "holo"), row("wrong", "B", "A", "apo", "holo")]
    assert reverse_pairs(arrows_from_rows(rows)) == []


def test_composition_requires_an_exact_intermediate_object() -> None:
    rows = [
        row("one", "A", "B", "apo", "holo"),
        row("two", "B", "C", "holo", "bound"),
        row("not-composable", "B", "D", "apo", "bound"),
    ]
    paths = composable_paths(arrows_from_rows(rows))
    assert [(first.edge_id, second.edge_id) for first, second in paths] == [("one", "two")]
