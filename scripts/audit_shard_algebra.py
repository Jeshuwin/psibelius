"""Audit whether the current PEG shard grammar supports group-like axioms."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def strongly_connected_components(nodes: set[str], edges: set[tuple[str, str]]) -> list[set[str]]:
    forward: dict[str, set[str]] = defaultdict(set)
    reverse: dict[str, set[str]] = defaultdict(set)
    for left, right in edges:
        forward[left].add(right)
        reverse[right].add(left)
    visited: set[str] = set()
    order: list[str] = []

    def visit(node: str) -> None:
        visited.add(node)
        for target in forward[node]:
            if target not in visited:
                visit(target)
        order.append(node)

    for node in nodes:
        if node not in visited:
            visit(node)
    components: list[set[str]] = []
    visited.clear()

    def collect(node: str, component: set[str]) -> None:
        visited.add(node)
        component.add(node)
        for source in reverse[node]:
            if source not in visited:
                collect(source, component)

    for node in reversed(order):
        if node not in visited:
            component: set[str] = set()
            collect(node, component)
            components.append(component)
    return components


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rules", type=Path, default=Path("data/peg_protein_language_atlas/shard_grammar_rules.csv"))
    parser.add_argument("--out-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rules = read_csv(args.rules)
    edges = {
        (row["source_token"], row["target_token"])
        for row in rules
        if row.get("source_token") and row.get("target_token")
    }
    nodes = {node for edge in edges for node in edge}
    nonself_edges = {edge for edge in edges if edge[0] != edge[1]}
    reciprocal_edges = {edge for edge in nonself_edges if (edge[1], edge[0]) in edges}
    components = strongly_connected_components(nodes, edges)
    largest_component = max((len(component) for component in components), default=0)
    rows = [
        {
            "axiom_or_property": "finite_carrier_set",
            "status": "supported",
            "value": len(nodes),
            "interpretation": "The observed grammar has a finite token carrier set.",
        },
        {
            "axiom_or_property": "binary_composition_law",
            "status": "not_defined",
            "value": "",
            "interpretation": "Rules describe directed transitions, not a total map S x S -> S.",
        },
        {
            "axiom_or_property": "closure_under_composition",
            "status": "not_testable",
            "value": "",
            "interpretation": "Closure cannot be tested until a biologically meaningful composition is defined.",
        },
        {
            "axiom_or_property": "associativity",
            "status": "not_testable",
            "value": "",
            "interpretation": "Associativity requires a defined composition for every compatible triple.",
        },
        {
            "axiom_or_property": "identity_element",
            "status": "not_represented",
            "value": "",
            "interpretation": "No neutral attachment or null transformation is encoded as an identity operation.",
        },
        {
            "axiom_or_property": "inverse_transition_relation",
            "status": "measured_not_group_inverse",
            "value": len(reciprocal_edges) / max(1, len(nonself_edges)),
            "interpretation": "Fraction of non-self transition edges with an observed reverse edge; reverse relation is not an algebraic inverse.",
        },
        {
            "axiom_or_property": "strongly_connected_components",
            "status": "measured",
            "value": len(components),
            "interpretation": f"Largest component contains {largest_component} of {len(nodes)} tokens.",
        },
        {
            "axiom_or_property": "current_classification",
            "status": "directed_labeled_transition_system",
            "value": len(edges),
            "interpretation": "The data presently support a finite labeled transition graph, not an algebraic group.",
        },
    ]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with (args.out_dir / "shard_algebra_audit.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report = [
        "# Shard Algebra Audit",
        "",
        "## Verdict",
        "",
        "The current shard grammar is not established as a group. It is a finite directed labeled transition system. A shard family is currently an equivalence class, not an algebraic group.",
        "",
        "## What would be required",
        "",
        "1. Define a biologically meaningful composition of compatible shard operations.",
        "2. Test closure of every compatible composition in the declared carrier set.",
        "3. Test associativity, either exactly on discrete canonical objects or up to a declared geometric equivalence.",
        "4. Represent and test an identity operation.",
        "5. Test inverse operations. Reversible context transitions may instead form a groupoid on a restricted state subset.",
        "",
        "## Current Measurements",
        "",
    ]
    for row in rows:
        report.append(f"- `{row['axiom_or_property']}`: `{row['status']}` ({row['value']}) - {row['interpretation']}")
    (args.out_dir / "shard_algebra_audit_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"Wrote shard algebra audit to {args.out_dir}")


if __name__ == "__main__":
    main()
