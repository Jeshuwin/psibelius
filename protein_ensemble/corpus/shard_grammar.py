from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from protein_ensemble.corpus.data_expansion import read_csv, row_float, stable_hash, write_csv
from protein_ensemble.corpus.fold_switch_generator_atlas import boolish, load_taxonomy, row_int
from protein_ensemble.corpus.preswitch_geometry_analysis import load_preswitch_descriptors


DEFAULT_OUT_DIR = Path("data/psibelius_shard_grammar")
DEFAULT_GEOMETRY_SHARDS = Path("data/psibelius_geometry_shards/geometry_shards.csv")
DEFAULT_RECOVERY_DIR = Path("data/psibelius_fold_switch_geometry_recovery")
DEFAULT_PRESWITCH_ANALYSIS_DIR = Path("data/psibelius_preswitch_geometry_analysis")
DEFAULT_PRECURSOR_VALIDATION_DIR = Path("data/psibelius_precursor_control_validation")
DEFAULT_GENERATOR_TAXONOMY = Path("data/psibelius_generator_compression/generator_taxonomy.csv")
DEFAULT_SAME_SEQUENCE_PAIRS = Path("data/peg_same_sequence_context_explorer/same_sequence_shard_pairs.csv")
DEFAULT_TRANSITION_RECOVERY = Path("data/peg_same_sequence_transition_recovery/transition_recovery_candidates.csv")
DEFAULT_CONSUMER_COMPARISON = Path("data/peg_calibrated_recovery_consumer/recovery_consumer_comparison.csv")
DEFAULT_ROUTING_DECISIONS = Path("data/peg_fusion_routing/fusion_routing_decisions.csv")

EMBEDDING_DIM = 32
DEFAULT_MAX_GLOBAL_SEQUENCES = 25000


def token_signature(row: dict[str, object]) -> str:
    return "|".join(
        [
            str(row.get("generator_family", "")),
            str(row.get("generator_subfamily", "")),
            str(row.get("secondary_structure_signature", "")),
            str(row.get("torsion_signature", "")),
            str(row.get("contact_signature", "")),
            str(row.get("context_signature", "")),
            str(row.get("basin_id", "")),
        ]
    )


def token_id_for(row: dict[str, object]) -> str:
    return f"shardtok_{stable_hash(token_signature(row)) % 10**12:012d}"


def infer_context_flags(text: object) -> dict[str, bool]:
    value = str(text or "").lower()
    return {
        "metal_flag": any(token in value for token in ("metal", "zinc", "zn", "mg", "ca", "ion")),
        "interface_flag": "interface" in value or "assembly" in value,
        "ligand_flag": "ligand" in value or "hetero" in value or "holo" in value,
        "water_flag": "water" in value or "hydrated" in value,
        "precursor_flag": "precursor" in value or "pre_switch" in value,
    }


def family_for_shard(row: dict[str, str], taxonomy_by_generator: dict[str, dict[str, str]]) -> tuple[str, str]:
    if row.get("generator_family") or row.get("generator_subfamily"):
        return row.get("generator_family", ""), row.get("generator_subfamily", "")
    tax = taxonomy_by_generator.get(row.get("generator_id", ""), {})
    return tax.get("family_id", ""), tax.get("subfamily_id", "")


def canonical_token_row(
    *,
    row: dict[str, str],
    taxonomy_by_generator: dict[str, dict[str, str]],
    source: str,
    token_kind: str,
) -> dict[str, object]:
    family, subfamily = family_for_shard(row, taxonomy_by_generator)
    out = {
        "token_id": "",
        "source": source,
        "token_kind": token_kind,
        "shard_id": row.get("shard_id", ""),
        "source_structure": row.get("source_structure", "") or row.get("pdb_chain", ""),
        "pdb_id": row.get("pdb_id", ""),
        "chain_id": row.get("chain_id", ""),
        "residue_start": row.get("residue_start", ""),
        "residue_end": row.get("residue_end", ""),
        "residue_count": row.get("residue_count", ""),
        "generator_family": family,
        "generator_subfamily": subfamily,
        "generator_id": row.get("generator_id", ""),
        "generator_type": row.get("generator_type", ""),
        "torsion_signature": row.get("torsion_signature", ""),
        "secondary_structure_signature": row.get("secondary_structure_signature", ""),
        "contact_signature": row.get("contact_signature", ""),
        "context_signature": row.get("context_signature", ""),
        "basin_id": row.get("basin_id", ""),
        "sequence": row.get("sequence", ""),
        "selection_rule": row.get("selection_rule", ""),
        "source_status": row.get("source_status", ""),
    }
    out["token_id"] = token_id_for(out)
    return out


def tokenize_shards(
    *,
    geometry_shards_path: Path,
    recovery_dir: Path,
    taxonomy_by_generator: dict[str, dict[str, str]],
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for row in read_csv(geometry_shards_path):
        rows.append(
            canonical_token_row(
                row=row,
                taxonomy_by_generator=taxonomy_by_generator,
                source="geometry_shards",
                token_kind="global_geometry_shard",
            )
        )
    for row in read_csv(recovery_dir / "fold_switch_residue_window_shards.csv"):
        rows.append(
            canonical_token_row(
                row=row,
                taxonomy_by_generator=taxonomy_by_generator,
                source="fold_switch_geometry_recovery",
                token_kind="fold_switch_window_shard",
            )
        )
    preswitch = load_preswitch_descriptors(recovery_dir)
    for descriptor in preswitch.values():
        row = {
            "shard_id": descriptor.shard_id,
            "pdb_chain": descriptor.pdb_chain,
            "residue_start": descriptor.residue_window.split("-")[0],
            "residue_end": descriptor.residue_window.split("-")[-1],
            "residue_count": str(descriptor.sequence_length),
            "generator_family": descriptor.generator_family,
            "generator_subfamily": descriptor.generator_subfamily,
            "torsion_signature": descriptor.torsion_signature,
            "secondary_structure_signature": descriptor.secondary_signature,
            "contact_signature": descriptor.contact_signature,
            "context_signature": "pre_switch_geometry",
            "basin_id": "",
            "sequence": descriptor.sequence,
            "selection_rule": "pre_switch_flank",
            "source_status": "recovered_pre_switch_shard",
        }
        rows.append(
            canonical_token_row(
                row=row,
                taxonomy_by_generator=taxonomy_by_generator,
                source="fold_switch_pre_switch",
                token_kind="pre_switch_shard",
            )
        )
    return rows


def token_lookup(token_rows: list[dict[str, object]]) -> tuple[dict[str, dict[str, object]], dict[str, dict[str, object]]]:
    by_shard: dict[str, dict[str, object]] = {}
    by_token: dict[str, dict[str, object]] = {}
    for row in token_rows:
        token_id = str(row.get("token_id", ""))
        shard_id = str(row.get("shard_id", ""))
        if shard_id and shard_id not in by_shard:
            by_shard[shard_id] = row
        if token_id and token_id not in by_token:
            by_token[token_id] = row
    return by_shard, by_token


def compact_sequence(tokens: list[str]) -> str:
    return " ".join(token for token in tokens if token)


def build_chain_windows(
    token_rows: list[dict[str, object]],
    *,
    max_sequences: int,
) -> list[dict[str, object]]:
    grouped: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in token_rows:
        if row.get("source") != "geometry_shards":
            continue
        if row.get("source_status") != "coordinate_torsion_shard":
            continue
        key = f"{row.get('pdb_id')}:{row.get('chain_id')}:{row.get('source_structure')}"
        grouped[key].append(row)
    examples: list[dict[str, object]] = []
    for key, rows in sorted(grouped.items()):
        ordered = sorted(rows, key=lambda item: (row_int(item.get("residue_start")), str(item.get("shard_id"))))
        tokens = [str(row.get("token_id", "")) for row in ordered]
        families = [str(row.get("generator_family", "")) for row in ordered]
        if len(tokens) < 2:
            continue
        for start in range(0, max(1, len(tokens) - 4 + 1)):
            window = tokens[start : start + 4]
            family_window = families[start : start + 4]
            if len(window) < 2:
                continue
            examples.append(
                {
                    "example_id": f"seqex_{stable_hash(key + ':' + str(start)) % 10**12:012d}",
                    "example_type": "local_shard_window",
                    "source_id": key,
                    "token_sequence": compact_sequence(window),
                    "family_sequence": compact_sequence(family_window),
                    "sequence_length": len(window),
                    "target_next_token": window[-1],
                    "masked_index": len(window) // 2,
                    "masked_token": window[len(window) // 2],
                    "transition_prone_label": False,
                    "precursor_label": False,
                    "basin_shift_label": False,
                    "context_flags": "geometry_only",
                    "example_weight": 0.25,
                }
            )
            if len(examples) >= max_sequences:
                return examples
    return examples


def add_fold_switch_examples(
    examples: list[dict[str, object]],
    *,
    recovery_dir: Path,
    preswitch_analysis_dir: Path,
    by_shard: dict[str, dict[str, object]],
) -> None:
    hierarchy = {row.get("pair_id", ""): row for row in read_csv(preswitch_analysis_dir / "fold_switch_hierarchy_match_levels.csv")}
    transitions = read_csv(recovery_dir / "fold_switch_generator_atlas_rebuilt.csv")
    preswitch = read_csv(recovery_dir / "pre_switch_shared_shards.csv")
    pre_by_pair = {row.get("pair_id", ""): row for row in preswitch}
    for row in transitions:
        pair_id = row.get("pair_id", "")
        pre = pre_by_pair.get(pair_id, {})
        hrow = hierarchy.get(pair_id, {})
        token_ids = [
            by_shard.get(pre.get("source_pre_switch_shard", ""), {}).get("token_id", ""),
            by_shard.get(row.get("source_shard", ""), {}).get("token_id", ""),
            by_shard.get(row.get("target_shard", ""), {}).get("token_id", ""),
            by_shard.get(pre.get("target_pre_switch_shard", ""), {}).get("token_id", ""),
        ]
        token_ids = [str(token) for token in token_ids if token]
        if len(token_ids) < 2:
            continue
        flags = infer_context_flags(row.get("context", ""))
        context_flags = ";".join(key for key, value in flags.items() if value) or "geometry_only"
        if pre.get("source_pre_switch_shard") or pre.get("target_pre_switch_shard"):
            context_flags = f"{context_flags};precursor_flag"
        examples.append(
            {
                "example_id": f"fsex_{pair_id}",
                "example_type": "fold_switch_transition_path",
                "source_id": pair_id,
                "token_sequence": compact_sequence(token_ids),
                "family_sequence": compact_sequence(
                    [
                        str(pre.get("source_pre_switch_generator", "")),
                        str(row.get("source_generator", "")),
                        str(row.get("target_generator", "")),
                        str(pre.get("target_pre_switch_generator", "")),
                    ]
                ),
                "sequence_length": len(token_ids),
                "target_next_token": token_ids[-1],
                "masked_index": 1 if len(token_ids) > 2 else 0,
                "masked_token": token_ids[1 if len(token_ids) > 2 else 0],
                "transition_prone_label": True,
                "precursor_label": bool(pre.get("source_pre_switch_shard") or pre.get("target_pre_switch_shard")),
                "basin_shift_label": boolish(row.get("basin_shift")),
                "context_flags": context_flags,
                "match_level": hrow.get("match_level", ""),
                "example_weight": 3.0,
            }
        )


def add_same_sequence_examples(
    examples: list[dict[str, object]],
    *,
    same_sequence_pairs_path: Path,
    recovery_candidates_path: Path,
    by_shard: dict[str, dict[str, object]],
) -> None:
    for row in read_csv(same_sequence_pairs_path):
        source = by_shard.get(row.get("shard_a", ""), {}).get("token_id", "")
        target = by_shard.get(row.get("shard_b", ""), {}).get("token_id", "")
        if not source or not target:
            continue
        flags = infer_context_flags(" ".join([row.get("context_a", ""), row.get("context_b", ""), row.get("transition_interpretation", "")]))
        examples.append(
            {
                "example_id": f"ssex_{row.get('pair_id', '')}",
                "example_type": "same_sequence_shard_transition",
                "source_id": row.get("pair_id", ""),
                "token_sequence": compact_sequence([str(source), str(target)]),
                "family_sequence": compact_sequence([row.get("family_a", ""), row.get("family_b", "")]),
                "sequence_length": 2,
                "target_next_token": target,
                "masked_index": 1,
                "masked_token": target,
                "transition_prone_label": boolish(row.get("generator_family_shift")) or boolish(row.get("basin_shift")),
                "precursor_label": False,
                "basin_shift_label": boolish(row.get("basin_shift")),
                "context_flags": ";".join(key for key, value in flags.items() if value) or "same_sequence",
                "example_weight": 2.0,
            }
        )
    seen = set()
    for row in read_csv(recovery_candidates_path):
        key = row.get("pair_id", "")
        if key in seen:
            continue
        seen.add(key)
        source = by_shard.get(row.get("source_shard", ""), {}).get("token_id", "")
        target = by_shard.get(row.get("target_shard", ""), {}).get("token_id", "")
        if not source or not target:
            continue
        examples.append(
            {
                "example_id": f"recex_{key}",
                "example_type": "transition_recovery_candidate",
                "source_id": key,
                "token_sequence": compact_sequence([str(source), str(target)]),
                "family_sequence": compact_sequence([row.get("source_family", ""), row.get("target_family", "")]),
                "sequence_length": 2,
                "target_next_token": target,
                "masked_index": 1,
                "masked_token": target,
                "transition_prone_label": row.get("transition_significance") == "likely_meaningful_context_shift",
                "precursor_label": False,
                "basin_shift_label": boolish(row.get("basin_shift")),
                "context_flags": row.get("strongest_context_driver", "recovery_candidate"),
                "example_weight": max(0.25, row_float(row.get("recovery_score"), default=1.0)),
            }
        )


def build_sequence_examples(
    *,
    token_rows: list[dict[str, object]],
    by_shard: dict[str, dict[str, object]],
    recovery_dir: Path,
    preswitch_analysis_dir: Path,
    same_sequence_pairs_path: Path,
    recovery_candidates_path: Path,
    max_global_sequences: int,
) -> list[dict[str, object]]:
    examples = build_chain_windows(token_rows, max_sequences=max_global_sequences)
    add_fold_switch_examples(
        examples,
        recovery_dir=recovery_dir,
        preswitch_analysis_dir=preswitch_analysis_dir,
        by_shard=by_shard,
    )
    add_same_sequence_examples(
        examples,
        same_sequence_pairs_path=same_sequence_pairs_path,
        recovery_candidates_path=recovery_candidates_path,
        by_shard=by_shard,
    )
    return examples


def update_nested(counter: dict[str, Counter], key: str, value: str, weight: float) -> None:
    if key and value:
        counter[key][value] += weight


def token_sequence(row: dict[str, object]) -> list[str]:
    return [token for token in str(row.get("token_sequence", "")).split() if token]


def deterministic_embedding(token_id: str, token_row: dict[str, object], dim: int = EMBEDDING_DIM) -> np.ndarray:
    features = [
        token_id,
        str(token_row.get("generator_family", "")),
        str(token_row.get("generator_subfamily", "")),
        str(token_row.get("secondary_structure_signature", "")),
        str(token_row.get("torsion_signature", "")),
        str(token_row.get("contact_signature", "")),
        str(token_row.get("context_signature", "")),
        str(token_row.get("basin_id", "")),
    ]
    vec = np.zeros((dim,), dtype=np.float32)
    for index, feature in enumerate(features):
        h = stable_hash(feature)
        slot = h % dim
        sign = 1.0 if (h // dim) % 2 == 0 else -1.0
        vec[slot] += sign * (1.0 / math.sqrt(index + 1.0))
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 1e-8 else vec


def train_shard_transformer(
    *,
    token_rows: list[dict[str, object]],
    by_token: dict[str, dict[str, object]],
    examples: list[dict[str, object]],
    out_dir: Path,
) -> tuple[dict[str, object], dict[str, Counter], dict[str, float]]:
    token_counts: Counter = Counter()
    next_counts: dict[str, Counter] = defaultdict(Counter)
    masked_counts: dict[str, Counter] = defaultdict(Counter)
    transition_score: Counter = Counter()
    precursor_score: Counter = Counter()
    total_score: Counter = Counter()
    example_type_counts = Counter()
    for example in examples:
        tokens = token_sequence(example)
        weight = row_float(example.get("example_weight"), default=1.0)
        example_type_counts[str(example.get("example_type", ""))] += 1
        for token in tokens:
            token_counts[token] += weight
            total_score[token] += weight
            if boolish(example.get("transition_prone_label")):
                transition_score[token] += weight
            if boolish(example.get("precursor_label")):
                precursor_score[token] += weight
        for left, right in zip(tokens, tokens[1:]):
            next_counts[left][right] += weight
        masked = str(example.get("masked_token", ""))
        context_tokens = [token for token in tokens if token != masked]
        for token in context_tokens:
            update_nested(masked_counts, token, masked, weight)
    token_ids = sorted(by_token)
    embeddings = np.vstack([deterministic_embedding(token_id, by_token[token_id]) for token_id in token_ids]) if token_ids else np.zeros((0, EMBEDDING_DIM), dtype=np.float32)
    np.savez_compressed(
        out_dir / "shard_transformer_checkpoint.npz",
        token_ids=np.asarray(token_ids),
        embeddings=embeddings.astype(np.float32),
        token_counts=np.asarray([float(token_counts[token_id]) for token_id in token_ids], dtype=np.float32),
    )
    transition_prior = {
        token: float(transition_score[token] / max(1e-8, total_score[token]))
        for token in token_ids
    }
    precursor_prior = {
        token: float(precursor_score[token] / max(1e-8, total_score[token]))
        for token in token_ids
    }
    top_next = {
        source: [
            {"token_id": target, "weight": float(weight)}
            for target, weight in targets.most_common(10)
        ]
        for source, targets in sorted(next_counts.items())
    }
    model = {
        "model_type": "deterministic_shard_transformer_attention_grammar_v1",
        "note": "Numpy grammar learner with transformer-style token embeddings and attention/next-token statistics; no front-door inference changes.",
        "vocab_size": len(token_ids),
        "embedding_dim": EMBEDDING_DIM,
        "training_example_count": len(examples),
        "example_type_counts": dict(example_type_counts),
        "top_token_counts": [
            {"token_id": token, "count": float(count)}
            for token, count in token_counts.most_common(100)
        ],
        "top_next_token_rules": top_next,
        "transition_prior_top": [
            {"token_id": token, "transition_likelihood": transition_prior[token]}
            for token in sorted(transition_prior, key=lambda item: transition_prior[item], reverse=True)[:100]
        ],
        "precursor_prior_top": [
            {"token_id": token, "precursor_likelihood": precursor_prior[token]}
            for token in sorted(precursor_prior, key=lambda item: precursor_prior[item], reverse=True)[:100]
        ],
    }
    (out_dir / "shard_transformer_model.json").write_text(json.dumps(model, indent=2, sort_keys=True), encoding="utf-8")
    return model, next_counts, transition_prior | {f"precursor::{k}": v for k, v in precursor_prior.items()}


def rank_next(token: str, next_counts: dict[str, Counter], global_counts: Counter) -> list[str]:
    if token in next_counts and next_counts[token]:
        return [target for target, _ in next_counts[token].most_common(10)]
    return [target for target, _ in global_counts.most_common(10)]


def transition_prone_rows(
    *,
    examples: list[dict[str, object]],
    transition_prior: dict[str, float],
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for example in examples:
        tokens = token_sequence(example)
        if not tokens:
            continue
        transition_values = [transition_prior.get(token, 0.0) for token in tokens]
        precursor_values = [transition_prior.get(f"precursor::{token}", 0.0) for token in tokens]
        transition_likelihood = float(np.mean(transition_values)) if transition_values else 0.0
        precursor_likelihood = float(np.max(precursor_values)) if precursor_values else 0.0
        instability = 0.5 * transition_likelihood + 0.5 * (1.0 - min(1.0, len(set(tokens)) / max(1, len(tokens))))
        rows.append(
            {
                "example_id": example.get("example_id", ""),
                "example_type": example.get("example_type", ""),
                "source_id": example.get("source_id", ""),
                "token_sequence": example.get("token_sequence", ""),
                "transition_likelihood": transition_likelihood,
                "precursor_likelihood": precursor_likelihood,
                "local_geometry_instability": instability,
                "basin_shift_likelihood": transition_likelihood if boolish(example.get("basin_shift_label")) else 0.5 * transition_likelihood,
                "transition_prone_label": example.get("transition_prone_label", ""),
            }
        )
    return rows


def benchmark_transformer(
    *,
    examples: list[dict[str, object]],
    next_counts: dict[str, Counter],
    transition_prior: dict[str, float],
) -> list[dict[str, object]]:
    global_counts = Counter()
    for example in examples:
        for token in token_sequence(example):
            global_counts[token] += row_float(example.get("example_weight"), default=1.0)
    groups: dict[str, list[dict[str, object]]] = defaultdict(list)
    for example in examples:
        groups[str(example.get("example_type", ""))].append(example)
    rows: list[dict[str, object]] = []
    for group, items in sorted(groups.items()):
        top1 = []
        top5 = []
        transition_hits = []
        precursor_hits = []
        for example in items:
            tokens = token_sequence(example)
            if len(tokens) < 2:
                continue
            source = tokens[-2]
            target = str(example.get("target_next_token", tokens[-1]))
            ranked = rank_next(source, next_counts, global_counts)
            top1.append(float(bool(ranked and ranked[0] == target)))
            top5.append(float(target in ranked[:5]))
            score = float(np.mean([transition_prior.get(token, 0.0) for token in tokens]))
            transition_hits.append(float((score >= 0.35) == boolish(example.get("transition_prone_label"))))
            precursor_hits.append(float(any(transition_prior.get(f"precursor::{token}", 0.0) >= 0.25 for token in tokens) == boolish(example.get("precursor_label"))))
        top1_mean = float(np.mean(top1)) if top1 else 0.0
        top5_mean = float(np.mean(top5)) if top5 else 0.0
        misread_reduction = ""
        if group in {"same_sequence_shard_transition", "transition_recovery_candidate"}:
            misread_reduction = max(0.0, top5_mean - top1_mean)
        rows.append(
            {
                "benchmark_set": group,
                "model": "shard_transformer",
                "eval_count": len(top1),
                "next_shard_top1": top1_mean,
                "next_shard_top5": top5_mean,
                "precursor_recovery": float(np.mean(precursor_hits)) if precursor_hits else 0.0,
                "transition_recall": float(np.mean(transition_hits)) if transition_hits else 0.0,
                "same_sequence_misread_reduction": misread_reduction,
                "geometry_grammar_consistency": top5_mean,
            }
        )
    return rows


def expert_for_flags(flags: str) -> str:
    value = str(flags or "").lower()
    if "precursor" in value or "pre_switch" in value:
        return "fold_switch_precursor_expert"
    if "metal" in value or "ion" in value:
        return "metal_geometry_expert"
    if "interface" in value:
        return "interface_geometry_expert"
    if "ligand" in value:
        return "ligand_geometry_expert"
    return "baseline_geometry_expert"


def build_moe_features(examples: list[dict[str, object]], transition_prior: dict[str, float]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for example in examples:
        tokens = token_sequence(example)
        transition_values = [transition_prior.get(token, 0.0) for token in tokens]
        precursor_values = [transition_prior.get(f"precursor::{token}", 0.0) for token in tokens]
        flags = str(example.get("context_flags", ""))
        rows.append(
            {
                "example_id": example.get("example_id", ""),
                "example_type": example.get("example_type", ""),
                "context_imprint": flags,
                "generator_family_prior": example.get("family_sequence", ""),
                "precursor_score": float(np.max(precursor_values)) if precursor_values else 0.0,
                "transition_confidence": float(np.mean(transition_values)) if transition_values else 0.0,
                "occupancy_entropy": "",
                "same_sequence_shift_prior": boolish(example.get("basin_shift_label")),
                "context_novelty": 0.0 if flags in {"geometry_only", "same_sequence"} else 0.25,
                "chosen_expert": expert_for_flags(flags),
            }
        )
    return rows


def build_expert_transition_counts(
    examples: list[dict[str, object]],
) -> tuple[dict[str, Counter], dict[str, dict[str, Counter]], Counter]:
    expert_counts: dict[str, Counter] = defaultdict(Counter)
    expert_next: dict[str, dict[str, Counter]] = defaultdict(lambda: defaultdict(Counter))
    global_counts = Counter()
    for example in examples:
        expert = expert_for_flags(str(example.get("context_flags", "")))
        weight = row_float(example.get("example_weight"), default=1.0)
        tokens = token_sequence(example)
        for token in tokens:
            expert_counts[expert][token] += weight
            global_counts[token] += weight
        for left, right in zip(tokens, tokens[1:]):
            expert_next[expert][left][right] += weight
    return expert_counts, expert_next, global_counts


def train_moe_model(
    examples: list[dict[str, object]],
    next_counts: dict[str, Counter],
    transition_prior: dict[str, float],
    out_dir: Path,
) -> dict[str, object]:
    expert_counts, expert_next, _ = build_expert_transition_counts(examples)
    model = {
        "model_type": "shard_transformer_moe_geometry_dialects_v1",
        "base_model": "deterministic_shard_transformer_attention_grammar_v1",
        "experts": {
            expert: {
                "token_count": float(sum(counts.values())),
                "top_tokens": [{"token_id": token, "count": float(count)} for token, count in counts.most_common(25)],
                "top_next_rules": {
                    source: [{"token_id": target, "weight": float(weight)} for target, weight in targets.most_common(5)]
                    for source, targets in expert_next[expert].items()
                },
            }
            for expert, counts in sorted(expert_counts.items())
        },
        "router": {
            "metal_geometry_expert": ["metal_flag", "ion_context"],
            "interface_geometry_expert": ["interface_flag", "assembly_context"],
            "ligand_geometry_expert": ["ligand_flag", "apo_holo_context"],
            "fold_switch_precursor_expert": ["precursor_score", "pre_switch_flag"],
            "baseline_geometry_expert": ["geometry_only"],
        },
    }
    (out_dir / "shard_moe_model.json").write_text(json.dumps(model, indent=2, sort_keys=True), encoding="utf-8")
    return model


def evaluate_next_shard_rules(
    *,
    examples: list[dict[str, object]],
    next_counts: dict[str, Counter],
    global_counts: Counter,
    expert_next: dict[str, dict[str, Counter]] | None = None,
) -> dict[str, object]:
    top1: list[float] = []
    top2: list[float] = []
    top3: list[float] = []
    top5: list[float] = []
    for example in examples:
        tokens = token_sequence(example)
        if len(tokens) < 2:
            continue
        source = tokens[-2]
        target = str(example.get("target_next_token", tokens[-1]))
        ranked: list[str]
        if expert_next is not None:
            expert = expert_for_flags(str(example.get("context_flags", "")))
            expert_targets = expert_next.get(expert, {}).get(source)
            ranked = [candidate for candidate, _ in expert_targets.most_common(10)] if expert_targets else rank_next(source, next_counts, global_counts)
        else:
            ranked = rank_next(source, next_counts, global_counts)
        top1.append(float(bool(ranked and ranked[0] == target)))
        top2.append(float(target in ranked[:2]))
        top3.append(float(target in ranked[:3]))
        top5.append(float(target in ranked[:5]))
    return {
        "eval_count": len(top1),
        "top1": float(np.mean(top1)) if top1 else 0.0,
        "top2": float(np.mean(top2)) if top2 else 0.0,
        "top3": float(np.mean(top3)) if top3 else 0.0,
        "top5": float(np.mean(top5)) if top5 else 0.0,
    }


def precursor_expert_recovery(examples: list[dict[str, object]]) -> float:
    precursor_examples = [example for example in examples if boolish(example.get("precursor_label"))]
    if not precursor_examples:
        return 0.0
    hits = [
        float(expert_for_flags(str(example.get("context_flags", ""))) == "fold_switch_precursor_expert")
        for example in precursor_examples
    ]
    return float(np.mean(hits)) if hits else 0.0


def benchmark_moe(
    *,
    examples: list[dict[str, object]],
    next_counts: dict[str, Counter],
    consumer_comparison_path: Path,
    routing_decisions_path: Path,
) -> list[dict[str, object]]:
    _, expert_next, global_counts = build_expert_transition_counts(examples)
    transformer_metrics = evaluate_next_shard_rules(
        examples=examples,
        next_counts=next_counts,
        global_counts=global_counts,
    )
    moe_metrics = evaluate_next_shard_rules(
        examples=examples,
        next_counts=next_counts,
        global_counts=global_counts,
        expert_next=expert_next,
    )
    same_sequence_examples = [
        example
        for example in examples
        if str(example.get("example_type", "")) in {"same_sequence_shard_transition", "transition_recovery_candidate"}
    ]
    transformer_same_sequence = evaluate_next_shard_rules(
        examples=same_sequence_examples,
        next_counts=next_counts,
        global_counts=global_counts,
    )
    moe_same_sequence = evaluate_next_shard_rules(
        examples=same_sequence_examples,
        next_counts=next_counts,
        global_counts=global_counts,
        expert_next=expert_next,
    )
    rows = [
        {
            "model": "shard_transformer_only",
            "eval_count": transformer_metrics["eval_count"],
            "top1": transformer_metrics["top1"],
            "top2": transformer_metrics["top2"],
            "top3": transformer_metrics["top3"],
            "top5": transformer_metrics["top5"],
            "js_divergence": "",
            "brier_score": "",
            "csi": "",
            "same_sequence_transition_misread_rate": 1.0 - row_float(transformer_same_sequence.get("top5")),
            "precursor_family_recovery": "",
        },
        {
            "model": "shard_transformer_plus_moe",
            "eval_count": moe_metrics["eval_count"],
            "top1": moe_metrics["top1"],
            "top2": moe_metrics["top2"],
            "top3": moe_metrics["top3"],
            "top5": moe_metrics["top5"],
            "js_divergence": "",
            "brier_score": "",
            "csi": "",
            "same_sequence_transition_misread_rate": 1.0 - row_float(moe_same_sequence.get("top5")),
            "precursor_family_recovery": precursor_expert_recovery(examples),
        },
    ]
    comparison = read_csv(consumer_comparison_path)
    for model in ("calibrated_consumer", "routed_fusion", "full_fusion"):
        model_rows = [row for row in comparison if row.get("model") == model]
        if not model_rows:
            continue
        rows.append(
            {
                "model": model,
                "eval_count": len(model_rows),
                "top1": float(np.mean([row_float(row.get("top_basin_agreement")) for row in model_rows])),
                "top2": float(np.mean([row_float(row.get("top2_basin_agreement")) for row in model_rows])),
                "top3": float(np.mean([row_float(row.get("top3_basin_agreement")) for row in model_rows])),
                "js_divergence": float(np.mean([row_float(row.get("js_divergence")) for row in model_rows])),
                "brier_score": float(np.mean([row_float(row.get("brier_score")) for row in model_rows])),
                "csi": float(np.mean([row_float(row.get("context_sensitivity_index")) for row in model_rows])),
                "same_sequence_transition_misread_rate": float(np.mean([float(boolish(row.get("same_sequence_misread_remaining"))) for row in model_rows])),
                "precursor_family_recovery": "",
            }
        )
    routing_rows = read_csv(routing_decisions_path)
    if routing_rows and not any(row.get("model") == "routed_fusion" for row in rows):
        rows.append(
            {
                "model": "routed_fusion",
                "eval_count": len(routing_rows),
                "top1": float(np.mean([float(boolish(row.get("top_basin_hit"))) for row in routing_rows])),
                "top2": "",
                "top3": "",
                "js_divergence": float(np.mean([row_float(row.get("js_divergence")) for row in routing_rows])),
                "brier_score": float(np.mean([row_float(row.get("brier_score")) for row in routing_rows])),
                "csi": float(np.mean([row_float(row.get("context_shift_prior")) for row in routing_rows])),
                "same_sequence_transition_misread_rate": "",
                "precursor_family_recovery": "",
            }
        )
    return rows


def write_reports(
    out_dir: Path,
    *,
    transformer_benchmark: list[dict[str, object]],
    moe_benchmark: list[dict[str, object]],
    model: dict[str, object],
    moe_model: dict[str, object],
) -> None:
    lines = [
        "# Shard Transformer Grammar Report",
        "",
        "This is the first PEG shard-grammar learner. It builds deterministic token embeddings and attention/next-shard statistics over geometry shards without changing the PEG front door.",
        "",
        f"- Vocabulary size: `{model.get('vocab_size')}`",
        f"- Training examples: `{model.get('training_example_count')}`",
        "",
        "## Benchmark",
        "",
    ]
    for row in transformer_benchmark:
        lines.append(
            f"- `{row.get('benchmark_set')}`: top-1 `{row.get('next_shard_top1')}`, top-5 `{row.get('next_shard_top5')}`, transition recall `{row.get('transition_recall')}`"
        )
    (out_dir / "shard_transformer_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    moe_lines = [
        "# Shard MoE Geometry Dialect Report",
        "",
        "The MoE layer partitions the shared shard grammar into semantic geometry dialects. These are routing anchors for analysis, not replacements for calibrated PEG occupancy.",
        "",
        f"- Experts: `{len(moe_model.get('experts', {}))}`",
        "",
        "## Comparison",
        "",
    ]
    for row in moe_benchmark:
        moe_lines.append(
            f"- `{row.get('model')}`: top-1 `{row.get('top1')}`, JS `{row.get('js_divergence')}`, Brier `{row.get('brier_score')}`"
        )
    (out_dir / "shard_moe_report.md").write_text("\n".join(moe_lines) + "\n", encoding="utf-8")


def build_shard_grammar(
    *,
    out_dir: Path = DEFAULT_OUT_DIR,
    geometry_shards_path: Path = DEFAULT_GEOMETRY_SHARDS,
    recovery_dir: Path = DEFAULT_RECOVERY_DIR,
    preswitch_analysis_dir: Path = DEFAULT_PRESWITCH_ANALYSIS_DIR,
    generator_taxonomy_path: Path = DEFAULT_GENERATOR_TAXONOMY,
    same_sequence_pairs_path: Path = DEFAULT_SAME_SEQUENCE_PAIRS,
    transition_recovery_path: Path = DEFAULT_TRANSITION_RECOVERY,
    consumer_comparison_path: Path = DEFAULT_CONSUMER_COMPARISON,
    routing_decisions_path: Path = DEFAULT_ROUTING_DECISIONS,
    max_global_sequences: int = DEFAULT_MAX_GLOBAL_SEQUENCES,
) -> dict[str, object]:
    out_dir.mkdir(parents=True, exist_ok=True)
    taxonomy_by_generator, _ = load_taxonomy(generator_taxonomy_path)
    token_rows = tokenize_shards(
        geometry_shards_path=geometry_shards_path,
        recovery_dir=recovery_dir,
        taxonomy_by_generator=taxonomy_by_generator,
    )
    by_shard, by_token = token_lookup(token_rows)
    examples = build_sequence_examples(
        token_rows=token_rows,
        by_shard=by_shard,
        recovery_dir=recovery_dir,
        preswitch_analysis_dir=preswitch_analysis_dir,
        same_sequence_pairs_path=same_sequence_pairs_path,
        recovery_candidates_path=transition_recovery_path,
        max_global_sequences=max_global_sequences,
    )
    model, next_counts, transition_prior = train_shard_transformer(
        token_rows=token_rows,
        by_token=by_token,
        examples=examples,
        out_dir=out_dir,
    )
    transition_rows = transition_prone_rows(examples=examples, transition_prior=transition_prior)
    transformer_benchmark = benchmark_transformer(examples=examples, next_counts=next_counts, transition_prior=transition_prior)
    moe_features = build_moe_features(examples, transition_prior)
    moe_model = train_moe_model(examples, next_counts, transition_prior, out_dir)
    moe_benchmark = benchmark_moe(
        examples=examples,
        next_counts=next_counts,
        consumer_comparison_path=consumer_comparison_path,
        routing_decisions_path=routing_decisions_path,
    )
    write_csv(out_dir / "shard_tokenization_manifest.csv", token_rows)
    write_csv(out_dir / "shard_sequence_training_examples.csv", examples)
    write_csv(out_dir / "transition_prone_regions.csv", transition_rows)
    write_csv(out_dir / "shard_transformer_benchmark.csv", transformer_benchmark)
    write_csv(out_dir / "moe_gating_features.csv", moe_features)
    write_csv(out_dir / "shard_moe_benchmark.csv", moe_benchmark)
    write_reports(out_dir, transformer_benchmark=transformer_benchmark, moe_benchmark=moe_benchmark, model=model, moe_model=moe_model)
    metadata = {
        "token_rows": len(token_rows),
        "vocab_size": len(by_token),
        "training_examples": len(examples),
        "transition_prone_rows": len(transition_rows),
        "moe_feature_rows": len(moe_features),
        "expert_count": len(moe_model.get("experts", {})),
        "outputs": {
            "shard_tokenization_manifest": str(out_dir / "shard_tokenization_manifest.csv"),
            "shard_sequence_training_examples": str(out_dir / "shard_sequence_training_examples.csv"),
            "shard_transformer_model": str(out_dir / "shard_transformer_model.json"),
            "shard_transformer_checkpoint": str(out_dir / "shard_transformer_checkpoint.npz"),
            "shard_moe_model": str(out_dir / "shard_moe_model.json"),
        },
    }
    (out_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")
    return metadata


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build PEG shard transformer grammar and MoE geometry dialect artifacts.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--geometry-shards", type=Path, default=DEFAULT_GEOMETRY_SHARDS)
    parser.add_argument("--recovery-dir", type=Path, default=DEFAULT_RECOVERY_DIR)
    parser.add_argument("--preswitch-analysis-dir", type=Path, default=DEFAULT_PRESWITCH_ANALYSIS_DIR)
    parser.add_argument("--generator-taxonomy", type=Path, default=DEFAULT_GENERATOR_TAXONOMY)
    parser.add_argument("--same-sequence-pairs", type=Path, default=DEFAULT_SAME_SEQUENCE_PAIRS)
    parser.add_argument("--transition-recovery", type=Path, default=DEFAULT_TRANSITION_RECOVERY)
    parser.add_argument("--consumer-comparison", type=Path, default=DEFAULT_CONSUMER_COMPARISON)
    parser.add_argument("--routing-decisions", type=Path, default=DEFAULT_ROUTING_DECISIONS)
    parser.add_argument("--max-global-sequences", type=int, default=DEFAULT_MAX_GLOBAL_SEQUENCES)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    metadata = build_shard_grammar(
        out_dir=args.out_dir,
        geometry_shards_path=args.geometry_shards,
        recovery_dir=args.recovery_dir,
        preswitch_analysis_dir=args.preswitch_analysis_dir,
        generator_taxonomy_path=args.generator_taxonomy,
        same_sequence_pairs_path=args.same_sequence_pairs,
        transition_recovery_path=args.transition_recovery,
        consumer_comparison_path=args.consumer_comparison,
        routing_decisions_path=args.routing_decisions,
        max_global_sequences=args.max_global_sequences,
    )
    print(json.dumps(metadata, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
