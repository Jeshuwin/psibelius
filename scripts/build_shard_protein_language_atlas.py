from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict, deque
from itertools import combinations, product
from pathlib import Path


DEFAULT_STATE_ATLAS_DIR = Path("data/peg_multi_resolution_state_atlas")
DEFAULT_GENERATOR_COMPRESSION_DIR = Path("data/psibelius_generator_compression")
DEFAULT_SHARD_GRAMMAR_DIR = Path("data/psibelius_shard_grammar")
DEFAULT_OUT_DIR = Path("data/peg_protein_language_atlas")

TARGET_PROTEINS = ("XCL1", "XRCC1", "SNCA", "BAX", "SNAP25")
ROLE_PRIORITY = {
    "branch-state shard": 5,
    "bridge shard": 4,
    "transient shard": 3,
    "ambiguous shard": 2,
    "basin shard": 1,
    "": 0,
}


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def iter_csv(path: Path):
    if not path.exists():
        return
    with path.open(newline="", encoding="utf-8") as handle:
        yield from csv.DictReader(handle)


def write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        keys: list[str] = []
        for row in rows:
            for key in row:
                if key not in keys:
                    keys.append(key)
        fieldnames = keys
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fieldnames})


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def row_float(row: dict[str, object], key: str, default: float = 0.0) -> float:
    value = row.get(key, "")
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return default
    if math.isnan(parsed) or math.isinf(parsed):
        return default
    return parsed


def split_words(value: object) -> list[str]:
    return [part.strip() for part in str(value or "").replace(";", " ").split() if part.strip()]


def split_semicolon(value: object) -> list[str]:
    return [part.strip() for part in str(value or "").split(";") if part.strip()]


def unique_join(values: object, limit: int = 30) -> str:
    seen: list[str] = []
    for value in values:
        text = str(value or "").strip()
        if not text or text in seen:
            continue
        seen.append(text)
    if len(seen) > limit:
        return ";".join(seen[:limit]) + f";...(+{len(seen) - limit})"
    return ";".join(seen)


def entropy(counter: Counter) -> float:
    total = sum(counter.values())
    if total <= 0:
        return 0.0
    return -sum((count / total) * math.log2(count / total) for count in counter.values() if count > 0)


def normalize_counter(counter: Counter, key: object) -> float:
    total = sum(counter.values())
    if total <= 0:
        return 0.0
    return counter[key] / total


def load_taxonomy(compression_dir: Path) -> tuple[dict[str, dict[str, str]], dict[str, str], dict[str, str]]:
    taxonomy_path = compression_dir / "generator_taxonomy.csv"
    stats_path = compression_dir / "generator_family_statistics.csv"
    family_weight: dict[str, float] = {}
    for row in read_csv(stats_path):
        family = row.get("family_id", "")
        if family:
            family_weight[family] = row_float(row, "shard_count", row_float(row, "shard_coverage_fraction"))

    by_pair: dict[str, dict[str, str]] = {}
    subfamily_weight: Counter = Counter()
    for row in read_csv(taxonomy_path):
        family = row.get("family_id", "")
        subfamily = row.get("subfamily_id", "")
        if not family or not subfamily:
            continue
        key = pair_key(family, subfamily)
        if key not in by_pair:
            by_pair[key] = row
        subfamily_weight[subfamily] += int(row_float(row, "member_count", 1.0))
        family_weight.setdefault(family, 0.0)
        family_weight[family] += row_float(row, "member_count", 1.0) * 0.001

    families = sorted(family_weight, key=lambda item: (-family_weight[item], item))
    subfamilies = sorted(subfamily_weight, key=lambda item: (-subfamily_weight[item], item))
    family_code = {family: f"F{index:02d}" for index, family in enumerate(families, start=1)}
    subfamily_code = {subfamily: f"S{index:02d}" for index, subfamily in enumerate(subfamilies, start=1)}
    return by_pair, family_code, subfamily_code


def pair_key(family: str, subfamily: str) -> str:
    return f"{family}|{subfamily}"


def compact_token(family: str, subfamily: str, family_code: dict[str, str], subfamily_code: dict[str, str]) -> str:
    fam = family_code.get(family, "F00")
    sub = subfamily_code.get(subfamily, "S00")
    return f"{fam}-{sub}"


def load_token_lookup(grammar_dir: Path, family_code: dict[str, str], subfamily_code: dict[str, str]) -> dict[str, dict[str, str]]:
    lookup: dict[str, dict[str, str]] = {}
    path = grammar_dir / "shard_tokenization_manifest.csv"
    for row in iter_csv(path):
        token_id = row.get("token_id", "")
        family = row.get("generator_family", "")
        subfamily = row.get("generator_subfamily", "")
        if not token_id or not family or not subfamily:
            continue
        lookup[token_id] = {
            "generator_family": family,
            "generator_subfamily": subfamily,
            "compact_token": compact_token(family, subfamily, family_code, subfamily_code),
        }
    return lookup


def build_state_tokens(
    state_nodes: list[dict[str, str]],
    classifications: list[dict[str, str]],
    family_code: dict[str, str],
    subfamily_code: dict[str, str],
) -> tuple[list[dict[str, object]], list[dict[str, object]], dict[str, str], dict[str, Counter]]:
    role_by_family: dict[str, str] = {}
    role_by_protein_family: dict[tuple[str, str], str] = {}
    role_counts_by_family: dict[str, Counter] = defaultdict(Counter)
    for row in classifications:
        protein = row.get("protein", "")
        family = row.get("generator_family", "")
        role = row.get("classification", "")
        if not family:
            continue
        role_counts_by_family[family][role] += 1
        if ROLE_PRIORITY.get(role, 0) > ROLE_PRIORITY.get(role_by_family.get(family, ""), 0):
            role_by_family[family] = role
        key = (protein, family)
        if ROLE_PRIORITY.get(role, 0) > ROLE_PRIORITY.get(role_by_protein_family.get(key, ""), 0):
            role_by_protein_family[key] = role

    token_rows: list[dict[str, object]] = []
    grouped: dict[tuple[str, str], list[dict[str, object]]] = defaultdict(list)
    protein_grouped: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in state_nodes:
        protein = row.get("protein", "")
        family = row.get("generator_family", "")
        subfamily = row.get("generator_subfamily", "")
        if protein not in TARGET_PROTEINS or not family or not subfamily:
            continue
        token = compact_token(family, subfamily, family_code, subfamily_code)
        role = role_by_protein_family.get((protein, family), role_by_family.get(family, "unclassified"))
        out = {
            "protein": protein,
            "uniprot_id": row.get("uniprot_id", ""),
            "state_node_id": row.get("state_node_id", ""),
            "state_pair": row.get("state_pair", ""),
            "context_id": row.get("context_id", ""),
            "context_category": row.get("context_category", ""),
            "compact_token": token,
            "generator_family": family,
            "generator_subfamily": subfamily,
            "shard_id": row.get("shard_id", ""),
            "basin_label": row.get("basin_label", ""),
            "dominant_basin": row.get("dominant_basin", ""),
            "state_role": role,
            "dominant_occupancy": row.get("dominant_occupancy", ""),
            "token_order": 0,
        }
        grouped[(protein, row.get("context_id", ""))].append(out)
        protein_grouped[protein].append(out)

    sentence_rows: list[dict[str, object]] = []
    for key, values in sorted(grouped.items()):
        values = sorted(
            values,
            key=lambda item: (
                str(item["basin_label"]),
                str(item["generator_family"]),
                str(item["generator_subfamily"]),
                str(item["shard_id"]),
            ),
        )
        for index, item in enumerate(values, start=1):
            item["token_order"] = index
            token_rows.append(item)
        token_sequence = [str(item["compact_token"]) for item in values]
        families = [str(item["generator_family"]) for item in values]
        roles = [str(item["state_role"]) for item in values]
        basins = [str(item["basin_label"]) for item in values]
        protein, context_id = key
        state_pairs = unique_join(item.get("state_pair", "") for item in values)
        sentence_rows.append(
            {
                "sentence_id": f"{protein}:{context_id}:{abs(hash((protein, context_id))) % 10**10:010d}",
                "protein": protein,
                "uniprot_id": values[0].get("uniprot_id", ""),
                "state_pair": state_pairs,
                "context_id": context_id,
                "context_category": values[0].get("context_category", ""),
                "token_count": len(token_sequence),
                "shard_sentence": " ".join(token_sequence),
                "family_sentence": " ".join(families),
                "role_sentence": ";".join(roles),
                "basin_sentence": " ".join(basins),
                "unique_token_count": len(set(token_sequence)),
                "unique_family_count": len(set(families)),
                "bridge_token_count": sum(1 for role in roles if "bridge" in role or "branch" in role),
                "branch_token_count": sum(1 for role in roles if "branch" in role),
                "source": "multi_resolution_state_atlas",
            }
        )
    return token_rows, sentence_rows, role_by_family, role_counts_by_family


def add_edge(
    edge_stats: dict[tuple[str, str], dict[str, object]],
    source: str,
    target: str,
    edge_type: str,
    weight: float = 1.0,
    evidence: str = "",
) -> None:
    if not source or not target:
        return
    key = tuple(sorted((source, target)))
    stats = edge_stats.setdefault(
        key,
        {
            "source_token": key[0],
            "target_token": key[1],
            "total_weight": 0.0,
            "cooccurrence_weight": 0.0,
            "transition_weight": 0.0,
            "adjacency_weight": 0.0,
            "edge_types": Counter(),
            "evidence": [],
        },
    )
    stats["total_weight"] = float(stats["total_weight"]) + weight
    stats[f"{edge_type}_weight"] = float(stats.get(f"{edge_type}_weight", 0.0)) + weight
    stats["edge_types"][edge_type] += 1
    if evidence and len(stats["evidence"]) < 10:
        stats["evidence"].append(evidence)


def add_directed(
    directed: dict[tuple[str, str], Counter],
    source: str,
    target: str,
    edge_type: str,
    weight: float = 1.0,
) -> None:
    if not source or not target:
        return
    directed[(source, target)][edge_type] += weight


def build_graph(
    sentence_rows: list[dict[str, object]],
    state_edges: list[dict[str, str]],
    token_lookup: dict[str, dict[str, str]],
    family_code: dict[str, str],
    subfamily_code: dict[str, str],
    grammar_dir: Path,
) -> tuple[list[dict[str, object]], dict[tuple[str, str], Counter], Counter, dict[str, Counter]]:
    edge_stats: dict[tuple[str, str], dict[str, object]] = {}
    directed: dict[tuple[str, str], Counter] = defaultdict(Counter)
    recurrence: Counter = Counter()
    token_contexts: dict[str, Counter] = defaultdict(Counter)

    for row in sentence_rows:
        tokens = split_words(row.get("shard_sentence"))
        for token in tokens:
            recurrence[token] += 1
            token_contexts[token][row.get("context_id", "")] += 1
        for left, right in zip(tokens, tokens[1:]):
            add_edge(edge_stats, left, right, "adjacency", 1.0, str(row.get("sentence_id", "")))
            add_directed(directed, left, right, "state_sentence_adjacency", 1.0)
        for left, right in combinations(sorted(set(tokens)), 2):
            add_edge(edge_stats, left, right, "cooccurrence", 1.0, str(row.get("sentence_id", "")))

    for row in state_edges:
        source = compact_token(row.get("source_family", ""), row.get("source_subfamily", ""), family_code, subfamily_code)
        target = compact_token(row.get("target_family", ""), row.get("target_subfamily", ""), family_code, subfamily_code)
        weight = max(1e-6, row_float(row, "edge_score", 1.0))
        add_edge(edge_stats, source, target, "transition", weight, row.get("edge_id", ""))
        add_directed(directed, source, target, "state_transition", weight)
        recurrence[source] += 0.05
        recurrence[target] += 0.05

    for row in iter_csv(grammar_dir / "shard_sequence_training_examples.csv"):
        tokens = []
        for token_id in split_words(row.get("token_sequence")):
            attr = token_lookup.get(token_id)
            if attr:
                tokens.append(attr["compact_token"])
        if len(tokens) < 2:
            continue
        weight = row_float(row, "example_weight", 1.0)
        for token in tokens:
            recurrence[token] += 0.01 * weight
        for left, right in zip(tokens, tokens[1:]):
            add_edge(edge_stats, left, right, "adjacency", weight, row.get("example_id", ""))
            add_directed(directed, left, right, "global_shard_adjacency", weight)

    edge_rows: list[dict[str, object]] = []
    for (source, target), stats in sorted(edge_stats.items()):
        edge_rows.append(
            {
                "source_token": source,
                "target_token": target,
                "edge_type": ";".join(sorted(stats["edge_types"])),
                "total_weight": f"{float(stats['total_weight']):.6f}",
                "cooccurrence_weight": f"{float(stats.get('cooccurrence_weight', 0.0)):.6f}",
                "transition_weight": f"{float(stats.get('transition_weight', 0.0)):.6f}",
                "adjacency_weight": f"{float(stats.get('adjacency_weight', 0.0)):.6f}",
                "source_evidence": unique_join(stats["evidence"]),
            }
        )
    return edge_rows, directed, recurrence, token_contexts


def graph_metrics(
    edge_rows: list[dict[str, object]],
    recurrence: Counter,
    token_contexts: dict[str, Counter],
) -> tuple[list[dict[str, object]], dict[str, dict[str, float | str]]]:
    adjacency: dict[str, Counter] = defaultdict(Counter)
    nodes = set(recurrence)
    for row in edge_rows:
        source = str(row["source_token"])
        target = str(row["target_token"])
        weight = row_float(row, "total_weight")
        nodes.add(source)
        nodes.add(target)
        if source == target:
            adjacency[source][target] += weight
        else:
            adjacency[source][target] += weight
            adjacency[target][source] += weight

    betweenness = brandes_betweenness(nodes, adjacency)
    closeness = closeness_centrality(nodes, adjacency)
    max_recur = max(recurrence.values(), default=1.0)
    metrics: list[dict[str, object]] = []
    metric_by_token: dict[str, dict[str, float | str]] = {}
    for node in sorted(nodes):
        degree = len([target for target in adjacency[node] if target != node])
        weighted_degree = sum(adjacency[node].values())
        values = {
            "token": node,
            "degree": degree,
            "weighted_degree": weighted_degree,
            "betweenness_centrality": betweenness.get(node, 0.0),
            "closeness_centrality": closeness.get(node, 0.0),
            "neighborhood_entropy": entropy(adjacency[node]),
            "recurrence_frequency": recurrence[node],
            "normalized_recurrence": recurrence[node] / max_recur if max_recur else 0.0,
            "context_entropy": entropy(token_contexts[node]),
            "context_count": len([key for key in token_contexts[node] if key]),
        }
        metric_by_token[node] = values
        metrics.append(
            {
                "token": node,
                "degree": degree,
                "weighted_degree": f"{weighted_degree:.6f}",
                "betweenness_centrality": f"{values['betweenness_centrality']:.6f}",
                "closeness_centrality": f"{values['closeness_centrality']:.6f}",
                "neighborhood_entropy": f"{values['neighborhood_entropy']:.6f}",
                "recurrence_frequency": f"{values['recurrence_frequency']:.6f}",
                "normalized_recurrence": f"{values['normalized_recurrence']:.6f}",
                "context_entropy": f"{values['context_entropy']:.6f}",
                "context_count": values["context_count"],
            }
        )
    return metrics, metric_by_token


def brandes_betweenness(nodes: set[str], adjacency: dict[str, Counter]) -> dict[str, float]:
    betweenness = {node: 0.0 for node in nodes}
    for source in nodes:
        stack: list[str] = []
        predecessors: dict[str, list[str]] = {node: [] for node in nodes}
        sigma = dict.fromkeys(nodes, 0.0)
        distance = dict.fromkeys(nodes, -1)
        sigma[source] = 1.0
        distance[source] = 0
        queue: deque[str] = deque([source])
        while queue:
            vertex = queue.popleft()
            stack.append(vertex)
            for neighbor in adjacency.get(vertex, {}):
                if distance[neighbor] < 0:
                    queue.append(neighbor)
                    distance[neighbor] = distance[vertex] + 1
                if distance[neighbor] == distance[vertex] + 1:
                    sigma[neighbor] += sigma[vertex]
                    predecessors[neighbor].append(vertex)
        delta = dict.fromkeys(nodes, 0.0)
        while stack:
            node = stack.pop()
            for pred in predecessors[node]:
                if sigma[node]:
                    delta[pred] += (sigma[pred] / sigma[node]) * (1.0 + delta[node])
            if node != source:
                betweenness[node] += delta[node]
    n = len(nodes)
    if n > 2:
        scale = 1.0 / ((n - 1) * (n - 2))
        for node in betweenness:
            betweenness[node] *= scale
    return betweenness


def closeness_centrality(nodes: set[str], adjacency: dict[str, Counter]) -> dict[str, float]:
    output: dict[str, float] = {}
    for source in nodes:
        distance = {source: 0}
        queue: deque[str] = deque([source])
        while queue:
            node = queue.popleft()
            for neighbor in adjacency.get(node, {}):
                if neighbor not in distance:
                    distance[neighbor] = distance[node] + 1
                    queue.append(neighbor)
        if len(distance) <= 1:
            output[source] = 0.0
        else:
            output[source] = (len(distance) - 1) / max(1, sum(distance.values()))
    return output


def build_grammar_rules(
    directed: dict[tuple[str, str], Counter],
    metrics: dict[str, dict[str, float | str]],
    token_roles: dict[str, str],
) -> list[dict[str, object]]:
    outgoing: Counter = Counter()
    for (source, _target), counts in directed.items():
        outgoing[source] += sum(counts.values())

    rows: list[dict[str, object]] = []
    for (source, target), counts in sorted(directed.items()):
        total = sum(counts.values())
        probability = total / max(1e-9, outgoing[source])
        source_role = token_roles.get(source, "")
        target_role = token_roles.get(target, "")
        rule_class = classify_rule(source, target, source_role, target_role, total, metrics)
        rows.append(
            {
                "source_token": source,
                "target_token": target,
                "rule_class": rule_class,
                "source_role": source_role,
                "target_role": target_role,
                "observed_count": f"{total:.6f}",
                "transition_probability": f"{probability:.8f}",
                "state_transition_weight": f"{counts.get('state_transition', 0.0):.6f}",
                "state_sentence_adjacency_weight": f"{counts.get('state_sentence_adjacency', 0.0):.6f}",
                "global_shard_adjacency_weight": f"{counts.get('global_shard_adjacency', 0.0):.6f}",
                "source_degree": metrics.get(source, {}).get("degree", 0),
                "target_degree": metrics.get(target, {}).get("degree", 0),
                "source_betweenness": f"{float(metrics.get(source, {}).get('betweenness_centrality', 0.0)):.6f}",
                "target_betweenness": f"{float(metrics.get(target, {}).get('betweenness_centrality', 0.0)):.6f}",
            }
        )
    return sorted(rows, key=lambda row: float(row["observed_count"]), reverse=True)


def classify_rule(
    source: str,
    target: str,
    source_role: str,
    target_role: str,
    count: float,
    metrics: dict[str, dict[str, float | str]],
) -> str:
    if source == target:
        return "retained shard"
    role_text = f"{source_role} {target_role}"
    if "branch-state" in role_text:
        return "branch-state shard transition"
    if "bridge" in role_text:
        return "bridge shard transition"
    if count <= 2 and (
        float(metrics.get(source, {}).get("normalized_recurrence", 0.0)) < 0.05
        or float(metrics.get(target, {}).get("normalized_recurrence", 0.0)) < 0.05
    ):
        return "rare transition shard"
    if "basin" in role_text:
        return "basin-compatible transition"
    return "state-specific shard transition"


def token_role_lookup(classifications: list[dict[str, str]], family_code: dict[str, str], subfamily_code: dict[str, str]) -> dict[str, str]:
    family_role: dict[str, str] = {}
    for row in classifications:
        family = row.get("generator_family", "")
        role = row.get("classification", "")
        if ROLE_PRIORITY.get(role, 0) > ROLE_PRIORITY.get(family_role.get(family, ""), 0):
            family_role[family] = role
    roles: dict[str, str] = {}
    for family, fcode in family_code.items():
        for subfamily, scode in subfamily_code.items():
            roles[f"{fcode}-{scode}"] = family_role.get(family, "")
    return roles


def protein_family_role_lookup(classifications: list[dict[str, str]]) -> dict[tuple[str, str], str]:
    roles: dict[tuple[str, str], str] = {}
    for row in classifications:
        key = (row.get("protein", ""), row.get("generator_family", ""))
        role = row.get("classification", "")
        if ROLE_PRIORITY.get(role, 0) > ROLE_PRIORITY.get(roles.get(key, ""), 0):
            roles[key] = role
    return roles


def score_sentences(
    sentences: list[dict[str, object]],
    rules: list[dict[str, object]],
    token_roles: dict[str, str],
) -> list[dict[str, object]]:
    probability = {(row["source_token"], row["target_token"]): row_float(row, "transition_probability") for row in rules}
    rows: list[dict[str, object]] = []
    for sentence in sentences:
        tokens = split_words(sentence.get("shard_sentence"))
        roles = split_semicolon(sentence.get("role_sentence"))
        if len(roles) != len(tokens):
            roles = [token_roles.get(token, "") for token in tokens]
        basins = split_words(sentence.get("basin_sentence"))
        probs = [probability.get((left, right), 0.0) for left, right in zip(tokens, tokens[1:])]
        transition_plausibility = sum(probs) / max(1, len(probs)) if probs else 1.0
        unique_basins = {basin for basin in basins if basin}
        basin_consistency = 1.0 if not unique_basins else 1.0 / len(unique_basins)
        bridge_usage = sum(1 for role in roles if "bridge" in role or "branch" in role) / max(1, len(roles))
        branch_usage = sum(1 for role in roles if "branch" in role) / max(1, len(roles))
        uniqueness = len(set(tokens)) / max(1, len(tokens))
        grammar_coherence = 0.45 * transition_plausibility + 0.25 * basin_consistency + 0.15 * (1.0 - branch_usage)
        grammar_coherence += 0.15 * min(1.0, uniqueness + 0.25 * bridge_usage)
        rows.append(
            {
                "sentence_id": sentence.get("sentence_id", ""),
                "protein": sentence.get("protein", ""),
                "context_id": sentence.get("context_id", ""),
                "state_pair": sentence.get("state_pair", ""),
                "shard_sentence": sentence.get("shard_sentence", ""),
                "token_count": sentence.get("token_count", ""),
                "grammar_coherence": f"{grammar_coherence:.6f}",
                "transition_plausibility": f"{transition_plausibility:.6f}",
                "basin_consistency": f"{basin_consistency:.6f}",
                "bridge_usage": f"{bridge_usage:.6f}",
                "branch_usage": f"{branch_usage:.6f}",
                "unique_token_fraction": f"{uniqueness:.6f}",
                "sentence_class": classify_sentence(bridge_usage, branch_usage, basin_consistency, transition_plausibility),
            }
        )
    return rows


def classify_sentence(bridge_usage: float, branch_usage: float, basin_consistency: float, plausibility: float) -> str:
    if branch_usage >= 0.25:
        return "branch-state sentence"
    if bridge_usage >= 0.35:
        return "bridge-heavy sentence"
    if basin_consistency >= 0.9 and plausibility >= 0.4:
        return "basin-coherent sentence"
    if plausibility < 0.1:
        return "rare-or-weak grammar sentence"
    return "mixed-state sentence"


def state_sentence_differences(
    edges: list[dict[str, str]],
    family_code: dict[str, str],
    subfamily_code: dict[str, str],
    protein_family_roles: dict[tuple[str, str], str],
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for row in edges:
        source = compact_token(row.get("source_family", ""), row.get("source_subfamily", ""), family_code, subfamily_code)
        target = compact_token(row.get("target_family", ""), row.get("target_subfamily", ""), family_code, subfamily_code)
        protein = row.get("protein", "")
        source_role = protein_family_roles.get((protein, row.get("source_family", "")), "")
        target_role = protein_family_roles.get((protein, row.get("target_family", "")), "")
        retained = source == target
        bridge = any("bridge" in role or "branch" in role for role in (source_role, target_role))
        branch = any("branch" in role for role in (source_role, target_role))
        rows.append(
            {
                "edge_id": row.get("edge_id", ""),
                "protein": protein,
                "uniprot_id": row.get("uniprot_id", ""),
                "source_state_node": row.get("source_state_node", ""),
                "target_state_node": row.get("target_state_node", ""),
                "context_a": row.get("context_a", ""),
                "context_b": row.get("context_b", ""),
                "source_token": source,
                "target_token": target,
                "retained_tokens": source if retained else "",
                "lost_tokens": "" if retained else source,
                "gained_tokens": "" if retained else target,
                "bridge_tokens": unique_join(
                    [
                        token
                        for token, role in ((source, source_role), (target, target_role))
                        if "bridge" in role or "branch" in role
                    ]
                ),
                "branch_tokens": unique_join(
                    [token for token, role in ((source, source_role), (target, target_role)) if "branch" in role]
                ),
                "family_shift": row.get("family_shift", ""),
                "basin_shift": row.get("basin_shift", ""),
                "occupancy_shift": row.get("occupancy_shift", ""),
                "ramapath_delta": row.get("ramapath_delta", ""),
                "context_delta_score": row.get("context_delta_score", ""),
                "transition_interpretation": row.get("transition_interpretation", ""),
                "state_sentence_delta_class": classify_sentence_delta(retained, bridge, branch, row),
            }
        )
    return rows


def classify_sentence_delta(retained: bool, bridge: bool, branch: bool, row: dict[str, str]) -> str:
    if retained and not bridge:
        return "fixed grammar segment"
    if branch:
        return "branch-opening grammar move"
    if bridge:
        return "bridge-mediated grammar move"
    if str(row.get("basin_shift", "")).lower() == "true":
        return "basin-changing grammar move"
    return "state-specific grammar move"


def topology_classification(
    metrics: list[dict[str, object]],
    token_roles: dict[str, str],
) -> list[dict[str, object]]:
    degrees = [row_float(row, "degree") for row in metrics]
    weighted = [row_float(row, "weighted_degree") for row in metrics]
    betweenness = [row_float(row, "betweenness_centrality") for row in metrics]
    degree_q75 = percentile(degrees, 0.75)
    weight_q75 = percentile(weighted, 0.75)
    between_q75 = percentile(betweenness, 0.75)
    rows: list[dict[str, object]] = []
    for row in metrics:
        token = str(row["token"])
        degree = row_float(row, "degree")
        wdegree = row_float(row, "weighted_degree")
        between = row_float(row, "betweenness_centrality")
        role = token_roles.get(token, "")
        topo = "path-like"
        if degree >= degree_q75 and wdegree >= weight_q75:
            topo = "hub-like"
        if between >= between_q75 and ("bridge" in role or "branch" in role):
            topo = "bridge-heavy"
        if "branch" in role:
            topo = "branched"
        if degree <= 1 and row_float(row, "normalized_recurrence") < 0.05:
            topo = "transient-heavy"
        rows.append(
            {
                **row,
                "state_role": role,
                "topology_class": topo,
                "classification_reason": topology_reason(topo),
            }
        )
    return rows


def percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(round(q * (len(ordered) - 1)))))
    return ordered[index]


def topology_reason(label: str) -> str:
    reasons = {
        "hub-like": "high degree and weighted degree in the shard-family graph",
        "bridge-heavy": "high centrality with bridge or branch role evidence",
        "branched": "state atlas classified this family as branch-state",
        "transient-heavy": "low recurrence and low connectivity",
        "path-like": "moderate connectivity without strong hub or branch evidence",
    }
    return reasons.get(label, "")


def build_language_atlas(
    sentences: list[dict[str, object]],
    scores: list[dict[str, object]],
    token_roles: dict[str, str],
    topology: list[dict[str, object]],
) -> list[dict[str, object]]:
    score_by_id = {row["sentence_id"]: row for row in scores}
    topo_by_token = {row["token"]: row for row in topology}
    rows: list[dict[str, object]] = []
    for sentence in sentences:
        tokens = split_words(sentence.get("shard_sentence"))
        roles = split_semicolon(sentence.get("role_sentence"))
        if len(roles) != len(tokens):
            roles = [token_roles.get(token, "") for token in tokens]
        topologies = [str(topo_by_token.get(token, {}).get("topology_class", "")) for token in tokens]
        score = score_by_id.get(sentence["sentence_id"], {})
        state_class = score.get("sentence_class", "")
        rows.append(
            {
                "sentence_id": sentence.get("sentence_id", ""),
                "protein": sentence.get("protein", ""),
                "uniprot_id": sentence.get("uniprot_id", ""),
                "state_pair": sentence.get("state_pair", ""),
                "context_id": sentence.get("context_id", ""),
                "context_category": sentence.get("context_category", ""),
                "shard_token_order": sentence.get("shard_sentence", ""),
                "family_sentence": sentence.get("family_sentence", ""),
                "role_sentence": sentence.get("role_sentence", ""),
                "topology_sentence": " ".join(topologies),
                "grammar_score": score.get("grammar_coherence", ""),
                "state_class": state_class,
                "transition_class": transition_class_from_roles(roles),
                "hub_markers": unique_join([token for token, topo in zip(tokens, topologies) if topo == "hub-like"]),
                "bridge_markers": unique_join([token for token, role in zip(tokens, roles) if "bridge" in role or "branch" in role]),
                "branch_markers": unique_join([token for token, role in zip(tokens, roles) if "branch" in role]),
            }
        )
    return rows


def transition_class_from_roles(roles: list[str]) -> str:
    if any("branch" in role for role in roles):
        return "branch-capable"
    if any("bridge" in role for role in roles):
        return "bridge-mediated"
    if roles and all("basin" in role for role in roles):
        return "basin-retained"
    return "mixed-or-unclassified"


def grammar_space_2156(
    taxonomy_by_pair: dict[str, dict[str, str]],
    family_code: dict[str, str],
    subfamily_code: dict[str, str],
    metrics: dict[str, dict[str, float | str]],
    topology: list[dict[str, object]],
    token_roles: dict[str, str],
) -> list[dict[str, object]]:
    topology_by_token = {str(row["token"]): row for row in topology}
    rows: list[dict[str, object]] = []
    for family, subfamily in product(sorted(family_code), sorted(subfamily_code)):
        token = compact_token(family, subfamily, family_code, subfamily_code)
        tax = taxonomy_by_pair.get(pair_key(family, subfamily), {})
        metric = metrics.get(token, {})
        topo = topology_by_token.get(token, {})
        observed_taxonomy = bool(tax)
        observed_graph = token in metrics
        interpretation = interpret_grammar_space_token(token, observed_taxonomy, observed_graph, token_roles.get(token, ""), topo)
        rows.append(
            {
                "compact_token": token,
                "family_id": family,
                "family_code": family_code[family],
                "family_name": tax.get("family_name", ""),
                "subfamily_id": subfamily,
                "subfamily_code": subfamily_code[subfamily],
                "subfamily_name": tax.get("subfamily_name", ""),
                "observed_taxonomy_pair": str(observed_taxonomy),
                "observed_graph_node": str(observed_graph),
                "state_role": token_roles.get(token, ""),
                "topology_class": topo.get("topology_class", "unobserved"),
                "degree": metric.get("degree", 0),
                "weighted_degree": f"{float(metric.get('weighted_degree', 0.0)):.6f}" if metric else "0.000000",
                "betweenness_centrality": f"{float(metric.get('betweenness_centrality', 0.0)):.6f}" if metric else "0.000000",
                "recurrence_frequency": f"{float(metric.get('recurrence_frequency', 0.0)):.6f}" if metric else "0.000000",
                "grammar_space_interpretation": interpretation,
            }
        )
    return rows


def interpret_grammar_space_token(
    token: str,
    observed_taxonomy: bool,
    observed_graph: bool,
    role: str,
    topo: dict[str, object],
) -> str:
    topology = str(topo.get("topology_class", ""))
    if "branch" in role or topology == "branched":
        return "state-branch family"
    if topology in {"hub-like", "bridge-heavy"}:
        return "high-connectivity hub"
    if "bridge" in role:
        return "grammar anchor"
    if observed_graph and not observed_taxonomy:
        return "cross-family hypothetical state"
    if observed_taxonomy and not observed_graph:
        return "rare or not used in current state atlas"
    if observed_taxonomy:
        return "observed grammar state"
    return "unobserved 2156-space combination"


def write_reports(
    out_dir: Path,
    edge_rows: list[dict[str, object]],
    metrics: list[dict[str, object]],
    grammar_rules: list[dict[str, object]],
    sentence_scores: list[dict[str, object]],
    sentence_diffs: list[dict[str, object]],
    topology: list[dict[str, object]],
    grammar_space: list[dict[str, object]],
) -> None:
    valid_paths = estimate_valid_sentences(grammar_rules)
    top_hubs = sorted(metrics, key=lambda row: row_float(row, "weighted_degree"), reverse=True)[:8]
    report = [
        "# Shard grammar report",
        "",
        "## Scope",
        "",
        f"- Graph edges: {len(edge_rows)}",
        f"- Grammar rules: {len(grammar_rules)}",
        f"- State shard sentences: {len(sentence_scores)}",
        f"- Estimated valid token paths length 2/3/4/5: {valid_paths}",
        "",
        "## Top graph hubs",
        "",
    ]
    for row in top_hubs:
        report.append(
            f"- {row['token']}: weighted degree {row['weighted_degree']}, "
            f"betweenness {row['betweenness_centrality']}, recurrence {row['recurrence_frequency']}"
        )
    report.extend(["", "## Rule classes", ""])
    for label, count in Counter(str(row["rule_class"]) for row in grammar_rules).most_common():
        report.append(f"- {label}: {count}")
    write_text(out_dir / "shard_grammar_report.md", "\n".join(report) + "\n")

    diff_report = ["# State sentence transition report", "", "## Delta classes", ""]
    for label, count in Counter(str(row["state_sentence_delta_class"]) for row in sentence_diffs).most_common():
        diff_report.append(f"- {label}: {count}")
    diff_report.extend(["", "## Protein-level changes", ""])
    for protein in TARGET_PROTEINS:
        rows = [row for row in sentence_diffs if row.get("protein") == protein]
        classes = Counter(str(row["state_sentence_delta_class"]) for row in rows)
        diff_report.append(f"- {protein}: {', '.join(f'{k}={v}' for k, v in classes.most_common()) or 'none'}")
    write_text(out_dir / "state_sentence_transition_report.md", "\n".join(diff_report) + "\n")

    space_report = ["# Grammar space 2156 report", ""]
    observed_tax = sum(1 for row in grammar_space if row["observed_taxonomy_pair"] == "True")
    observed_graph = sum(1 for row in grammar_space if row["observed_graph_node"] == "True")
    space_report.extend(
        [
            "## Compressed alphabet",
            "",
            "- Families: 22",
            "- Subfamilies: 98",
            f"- Cartesian family/subfamily states: {22 * 98}",
            f"- Observed taxonomy pairs: {observed_tax}",
            f"- Observed graph nodes: {observed_graph}",
            "",
            "## Interpretations",
            "",
        ]
    )
    for label, count in Counter(str(row["grammar_space_interpretation"]) for row in grammar_space).most_common():
        space_report.append(f"- {label}: {count}")
    space_report.extend(
        [
            "",
            "## Reading",
            "",
            "The 2156-space is intentionally larger than the currently observed taxonomy pairs. "
            "This gives PEG a compact alphabet for observed shard states while keeping room for "
            "hypothetical family/subfamily recombinations that may appear in future context transitions.",
        ]
    )
    write_text(out_dir / "grammar_space_2156_report.md", "\n".join(space_report) + "\n")


def estimate_valid_sentences(grammar_rules: list[dict[str, object]], max_len: int = 5) -> str:
    adjacency: dict[str, set[str]] = defaultdict(set)
    for row in grammar_rules:
        if row_float(row, "observed_count") > 0:
            adjacency[str(row["source_token"])].add(str(row["target_token"]))
    current = {node: 1 for node in adjacency}
    counts = {1: len(current)}
    for length in range(2, max_len + 1):
        nxt: Counter = Counter()
        for node, count in current.items():
            for target in adjacency.get(node, ()):
                nxt[target] += count
        counts[length] = sum(nxt.values())
        current = dict(nxt)
    return ";".join(f"L{length}={count}" for length, count in counts.items())


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a PEG protein language atlas over shard-family tokens.")
    parser.add_argument("--state-atlas-dir", type=Path, default=DEFAULT_STATE_ATLAS_DIR)
    parser.add_argument("--generator-compression-dir", type=Path, default=DEFAULT_GENERATOR_COMPRESSION_DIR)
    parser.add_argument("--shard-grammar-dir", type=Path, default=DEFAULT_SHARD_GRAMMAR_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    taxonomy_by_pair, family_code, subfamily_code = load_taxonomy(args.generator_compression_dir)
    token_lookup = load_token_lookup(args.shard_grammar_dir, family_code, subfamily_code)

    state_nodes = read_csv(args.state_atlas_dir / "state_transition_graph.csv")
    state_edges = read_csv(args.state_atlas_dir / "state_transition_edges.csv")
    classifications = read_csv(args.state_atlas_dir / "shard_state_classification.csv")

    protein_tokens, state_sentences, role_by_family, _role_counts = build_state_tokens(
        state_nodes, classifications, family_code, subfamily_code
    )
    graph_edges, directed, recurrence, token_contexts = build_graph(
        state_sentences, state_edges, token_lookup, family_code, subfamily_code, args.shard_grammar_dir
    )
    metric_rows, metric_by_token = graph_metrics(graph_edges, recurrence, token_contexts)
    token_roles = token_role_lookup(classifications, family_code, subfamily_code)
    protein_family_roles = protein_family_role_lookup(classifications)
    grammar_rules = build_grammar_rules(directed, metric_by_token, token_roles)
    sentence_scores = score_sentences(state_sentences, grammar_rules, token_roles)
    sentence_diffs = state_sentence_differences(state_edges, family_code, subfamily_code, protein_family_roles)
    topology = topology_classification(metric_rows, token_roles)
    language_atlas = build_language_atlas(state_sentences, sentence_scores, token_roles, topology)
    grammar_space = grammar_space_2156(taxonomy_by_pair, family_code, subfamily_code, metric_by_token, topology, token_roles)

    write_csv(out_dir / "shard_family_graph.csv", graph_edges, SHARD_GRAPH_FIELDS)
    write_csv(out_dir / "shard_family_graph_metrics.csv", metric_rows, SHARD_GRAPH_METRIC_FIELDS)
    write_csv(out_dir / "protein_shard_tokens.csv", protein_tokens, PROTEIN_TOKEN_FIELDS)
    write_csv(out_dir / "state_shard_sentences.csv", state_sentences, STATE_SENTENCE_FIELDS)
    write_csv(out_dir / "shard_grammar_rules.csv", grammar_rules, GRAMMAR_RULE_FIELDS)
    write_csv(out_dir / "shard_sentence_scores.csv", sentence_scores, SENTENCE_SCORE_FIELDS)
    write_csv(out_dir / "state_sentence_differences.csv", sentence_diffs, SENTENCE_DIFF_FIELDS)
    write_csv(out_dir / "shard_topology_classification.csv", topology, TOPOLOGY_FIELDS)
    write_csv(out_dir / "peg_protein_language_atlas.csv", language_atlas, LANGUAGE_ATLAS_FIELDS)
    write_csv(out_dir / "grammar_space_2156_analysis.csv", grammar_space, GRAMMAR_SPACE_FIELDS)
    write_reports(out_dir, graph_edges, metric_rows, grammar_rules, sentence_scores, sentence_diffs, topology, grammar_space)

    metadata = {
        "mission": "shard_grammar_and_protein_language_atlas",
        "families": len(family_code),
        "subfamilies": len(subfamily_code),
        "grammar_space": len(family_code) * len(subfamily_code),
        "protein_shard_tokens": len(protein_tokens),
        "state_shard_sentences": len(state_sentences),
        "graph_edges": len(graph_edges),
        "graph_metric_nodes": len(metric_rows),
        "grammar_rules": len(grammar_rules),
        "sentence_scores": len(sentence_scores),
        "state_sentence_differences": len(sentence_diffs),
        "grammar_space_rows": len(grammar_space),
        "front_door_changed": False,
    }
    write_text(out_dir / "run_metadata.json", json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata, indent=2))


SHARD_GRAPH_FIELDS = [
    "source_token",
    "target_token",
    "edge_type",
    "total_weight",
    "cooccurrence_weight",
    "transition_weight",
    "adjacency_weight",
    "source_evidence",
]

SHARD_GRAPH_METRIC_FIELDS = [
    "token",
    "degree",
    "weighted_degree",
    "betweenness_centrality",
    "closeness_centrality",
    "neighborhood_entropy",
    "recurrence_frequency",
    "normalized_recurrence",
    "context_entropy",
    "context_count",
]

PROTEIN_TOKEN_FIELDS = [
    "protein",
    "uniprot_id",
    "state_node_id",
    "state_pair",
    "context_id",
    "context_category",
    "compact_token",
    "generator_family",
    "generator_subfamily",
    "shard_id",
    "basin_label",
    "dominant_basin",
    "state_role",
    "dominant_occupancy",
    "token_order",
]

STATE_SENTENCE_FIELDS = [
    "sentence_id",
    "protein",
    "uniprot_id",
    "state_pair",
    "context_id",
    "context_category",
    "token_count",
    "shard_sentence",
    "family_sentence",
    "role_sentence",
    "basin_sentence",
    "unique_token_count",
    "unique_family_count",
    "bridge_token_count",
    "branch_token_count",
    "source",
]

GRAMMAR_RULE_FIELDS = [
    "source_token",
    "target_token",
    "rule_class",
    "source_role",
    "target_role",
    "observed_count",
    "transition_probability",
    "state_transition_weight",
    "state_sentence_adjacency_weight",
    "global_shard_adjacency_weight",
    "source_degree",
    "target_degree",
    "source_betweenness",
    "target_betweenness",
]

SENTENCE_SCORE_FIELDS = [
    "sentence_id",
    "protein",
    "context_id",
    "state_pair",
    "shard_sentence",
    "token_count",
    "grammar_coherence",
    "transition_plausibility",
    "basin_consistency",
    "bridge_usage",
    "branch_usage",
    "unique_token_fraction",
    "sentence_class",
]

SENTENCE_DIFF_FIELDS = [
    "edge_id",
    "protein",
    "uniprot_id",
    "source_state_node",
    "target_state_node",
    "context_a",
    "context_b",
    "source_token",
    "target_token",
    "retained_tokens",
    "lost_tokens",
    "gained_tokens",
    "bridge_tokens",
    "branch_tokens",
    "family_shift",
    "basin_shift",
    "occupancy_shift",
    "ramapath_delta",
    "context_delta_score",
    "transition_interpretation",
    "state_sentence_delta_class",
]

TOPOLOGY_FIELDS = SHARD_GRAPH_METRIC_FIELDS + [
    "state_role",
    "topology_class",
    "classification_reason",
]

LANGUAGE_ATLAS_FIELDS = [
    "sentence_id",
    "protein",
    "uniprot_id",
    "state_pair",
    "context_id",
    "context_category",
    "shard_token_order",
    "family_sentence",
    "role_sentence",
    "topology_sentence",
    "grammar_score",
    "state_class",
    "transition_class",
    "hub_markers",
    "bridge_markers",
    "branch_markers",
]

GRAMMAR_SPACE_FIELDS = [
    "compact_token",
    "family_id",
    "family_code",
    "family_name",
    "subfamily_id",
    "subfamily_code",
    "subfamily_name",
    "observed_taxonomy_pair",
    "observed_graph_node",
    "state_role",
    "topology_class",
    "degree",
    "weighted_degree",
    "betweenness_centrality",
    "recurrence_frequency",
    "grammar_space_interpretation",
]


if __name__ == "__main__":
    main()
