"""Empirical checks for a reversible shard-state transition groupoid.

The free path groupoid of any directed graph can be constructed by definition.
That construction alone is not evidence that the biology is group-like.  This
module therefore only counts *observed* reverse transitions and composable
state paths.  It keeps the formal construction and the empirical evidence
separate.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True, order=True)
class StateArrow:
    """An observed transition between context-labelled canonical state nodes."""

    protein: str
    source_state: str
    target_state: str
    source_context: str
    target_context: str
    edge_id: str

    @property
    def source_object(self) -> tuple[str, str, str]:
        return (self.protein, self.source_state, self.source_context)

    @property
    def target_object(self) -> tuple[str, str, str]:
        return (self.protein, self.target_state, self.target_context)

    @property
    def reverse_key(self) -> tuple[str, str, str, str, str]:
        return (
            self.protein,
            self.target_state,
            self.source_state,
            self.target_context,
            self.source_context,
        )


def arrows_from_rows(rows: Iterable[dict[str, str]]) -> list[StateArrow]:
    """Extract only rows with complete state and context identity."""

    arrows: list[StateArrow] = []
    for row in rows:
        required = ("protein", "source_state_node", "target_state_node", "context_a", "context_b")
        if not all(row.get(name) for name in required):
            continue
        arrows.append(
            StateArrow(
                protein=row["protein"],
                source_state=row["source_state_node"],
                target_state=row["target_state_node"],
                source_context=row["context_a"],
                target_context=row["context_b"],
                edge_id=row.get("edge_id", ""),
            )
        )
    return arrows


def reverse_pairs(arrows: Iterable[StateArrow]) -> list[tuple[StateArrow, StateArrow]]:
    """Return unique measured A->B, B->A pairs with contexts reversed too."""

    # Candidate-generation rows can repeat the same semantic state arrow.  A
    # groupoid audit is about the arrow, not its duplicate provenance rows.
    distinct = {
        (arrow.protein, arrow.source_state, arrow.target_state, arrow.source_context, arrow.target_context): arrow
        for arrow in arrows
    }
    arrow_list = list(distinct.values())
    by_key: dict[tuple[str, str, str, str, str], list[StateArrow]] = defaultdict(list)
    for arrow in arrow_list:
        by_key[(
            arrow.protein,
            arrow.source_state,
            arrow.target_state,
            arrow.source_context,
            arrow.target_context,
        )].append(arrow)

    pairs: list[tuple[StateArrow, StateArrow]] = []
    seen: set[tuple[str, str]] = set()
    for arrow in arrow_list:
        for reverse in by_key.get(arrow.reverse_key, []):
            pair_id = tuple(sorted((arrow.edge_id, reverse.edge_id)))
            if pair_id not in seen:
                seen.add(pair_id)
                pairs.append((arrow, reverse))
    return pairs


def composable_paths(arrows: Iterable[StateArrow], max_paths: int = 10_000) -> list[tuple[StateArrow, StateArrow]]:
    """Find a bounded sample of exact length-two observed paths.

    The full Cartesian product can be huge in a candidate-rich atlas, so the
    all-path count is calculated separately without materialising it.
    """

    by_source: dict[tuple[str, str, str], list[StateArrow]] = defaultdict(list)
    distinct = {
        (arrow.protein, arrow.source_state, arrow.target_state, arrow.source_context, arrow.target_context): arrow
        for arrow in arrows
    }
    arrow_list = list(distinct.values())
    for arrow in arrow_list:
        by_source[arrow.source_object].append(arrow)
    paths: list[tuple[StateArrow, StateArrow]] = []
    for first in arrow_list:
        for second in by_source.get(first.target_object, []):
            paths.append((first, second))
            if len(paths) >= max_paths:
                return paths
    return paths


def composable_path_count(arrows: Iterable[StateArrow]) -> int:
    """Count all exact length-two paths without allocating every pair."""

    distinct = {
        (arrow.protein, arrow.source_state, arrow.target_state, arrow.source_context, arrow.target_context): arrow
        for arrow in arrows
    }
    by_source: dict[tuple[str, str, str], int] = defaultdict(int)
    for arrow in distinct.values():
        by_source[arrow.source_object] += 1
    return sum(by_source[arrow.target_object] for arrow in distinct.values())


def groupoid_evidence_summary(rows: Iterable[dict[str, str]]) -> dict[str, int | float]:
    """Summarise empirical, not merely formal, reversible-path evidence."""

    arrows = arrows_from_rows(rows)
    pairs = reverse_pairs(arrows)
    path_count = composable_path_count(arrows)
    objects = {arrow.source_object for arrow in arrows} | {arrow.target_object for arrow in arrows}
    return {
        "observed_arrows": len(arrows),
        "canonical_objects": len(objects),
        "observed_reverse_pairs": len(pairs),
        "reverse_arrow_fraction": (2 * len(pairs) / len(arrows)) if arrows else 0.0,
        "observed_length_two_paths": path_count,
    }
