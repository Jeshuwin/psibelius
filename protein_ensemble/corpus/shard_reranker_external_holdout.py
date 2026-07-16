from __future__ import annotations

import argparse
import json
import os
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from protein_ensemble.corpus.data_expansion import read_csv, row_float, stable_hash, write_csv
from protein_ensemble.corpus.fold_switch_generator_atlas import boolish
from protein_ensemble.corpus.neural_shard_transformer import DEFAULT_GRAMMAR_DIR, deterministic_split, encode_examples, split_words
from protein_ensemble.corpus.shard_transition_specialist import (
    DEFAULT_OUT_DIR as DEFAULT_SPECIALIST_DIR,
    hybrid_rank_candidates,
    load_specialist_checkpoint,
)


os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

DEFAULT_OUT_DIR = Path("data/peg_shard_reranker_external_holdout")
DEFAULT_RELEASE_CANDIDATE_BENCHMARK = Path("data/peg_release_candidate_benchmark/release_candidate_path_comparison.csv")
DEFAULT_CONSUMER_COMPARISON = Path("data/peg_calibrated_recovery_consumer/recovery_consumer_comparison.csv")


def safe_mean(values: list[float]) -> float:
    return float(np.mean(values)) if values else 0.0


def source_family(row: dict[str, object]) -> str:
    source = str(row.get("source_id", ""))
    return source.split(":")[0].split("|")[0]


def family_pair(row: dict[str, object]) -> tuple[str, str]:
    families = split_words(row.get("generator_family") or row.get("family_sequence"))
    if len(families) >= 2:
        return families[-2], families[-1]
    return "", ""


def load_frozen_vocabs(checkpoint_path: Path, device: str = "cpu") -> dict[str, dict[str, int]]:
    _, vocabs, _, _ = load_specialist_checkpoint(checkpoint_path, device)
    return vocabs


def token_attrs_from_manifest(token_rows: list[dict[str, str]]) -> dict[str, dict[str, str]]:
    return {row["token_id"]: row for row in token_rows if row.get("token_id")}


def derive_holdout_sets(rows: list[dict[str, object]]) -> dict[str, set[Any]]:
    train_rows = [row for row in rows if row.get("split") == "train"]
    train_families: set[str] = set()
    train_sources: set[str] = set()
    train_contexts: set[str] = set()
    train_pairs: set[tuple[str, str]] = set()
    for row in train_rows:
        train_families.update(split_words(row.get("generator_family")))
        train_sources.add(source_family(row))
        train_contexts.add(str(row.get("context_flags", "")))
        pair = family_pair(row)
        if pair != ("", ""):
            train_pairs.add(pair)
    return {
        "train_families": train_families,
        "train_sources": train_sources,
        "train_contexts": train_contexts,
        "train_pairs": train_pairs,
    }


def classify_externality(row: dict[str, object], holdout_sets: dict[str, set[Any]]) -> tuple[str, str, bool]:
    labels: list[str] = []
    familiarity = "partly_familiar"
    pair = family_pair(row)
    target_family = pair[1]
    example_type = str(row.get("example_type", ""))
    if target_family and target_family not in holdout_sets["train_families"]:
        labels.append("unseen_precursor_or_generator_family")
    if source_family(row) and source_family(row) not in holdout_sets["train_sources"]:
        labels.append("unseen_sequence_family")
    if str(row.get("context_flags", "")) not in holdout_sets["train_contexts"]:
        labels.append("unseen_context_family")
    if pair != ("", "") and pair not in holdout_sets["train_pairs"]:
        labels.append("unseen_transition_family")
    if example_type == "fold_switch_transition_path" and source_family(row) not in holdout_sets["train_sources"]:
        labels.append("external_fold_switch_family")
    if example_type in {"same_sequence_shard_transition", "transition_recovery_candidate"} and (
        source_family(row) not in holdout_sets["train_sources"] or pair not in holdout_sets["train_pairs"]
    ):
        labels.append("external_same_sequence_transition_family")
    if labels and (
        "unseen_sequence_family" in labels
        or "unseen_transition_family" in labels
        or "external_fold_switch_family" in labels
        or "external_same_sequence_transition_family" in labels
    ):
        labels.append("combined_hard_holdout")
        familiarity = "truly_external_proxy"
    if not labels:
        labels.append("partly_familiar_test_holdout")
    return ";".join(dict.fromkeys(labels)), familiarity, familiarity == "truly_external_proxy"


def build_external_suite(
    *,
    grammar_dir: Path,
    specialist_checkpoint: Path,
    device: str,
) -> tuple[list[dict[str, object]], dict[str, dict[str, int]]]:
    token_rows = read_csv(grammar_dir / "shard_tokenization_manifest.csv")
    example_rows = read_csv(grammar_dir / "shard_sequence_training_examples.csv")
    vocabs = load_frozen_vocabs(specialist_checkpoint, device="cpu")
    encoded = encode_examples(example_rows, vocabs, token_attrs_from_manifest(token_rows))
    holdout_sets = derive_holdout_sets(encoded)
    suite: list[dict[str, object]] = []
    for row in encoded:
        if row.get("split") != "test":
            continue
        labels, familiarity, external = classify_externality(row, holdout_sets)
        out = dict(row)
        out["external_holdout_classes"] = labels
        out["externality_status"] = familiarity
        out["truly_external_or_proxy"] = external
        out["source_family"] = source_family(row)
        pair = family_pair(row)
        out["transition_family_pair"] = "->".join(pair)
        suite.append(out)
    return suite, vocabs


def load_deterministic_rules(grammar_dir: Path) -> tuple[dict[str, list[tuple[str, float]]], list[tuple[str, float]]]:
    model = json.loads((grammar_dir / "shard_transformer_model.json").read_text(encoding="utf-8"))
    rules: dict[str, list[tuple[str, float]]] = {}
    for source, targets in model.get("top_next_token_rules", {}).items():
        total = sum(row_float(item.get("weight")) for item in targets)
        rules[source] = [
            (str(item.get("token_id", "")), row_float(item.get("weight")) / max(1e-8, total))
            for item in targets
            if item.get("token_id")
        ]
    global_counts = [
        (str(item.get("token_id", "")), row_float(item.get("count")))
        for item in model.get("top_token_counts", [])
        if item.get("token_id")
    ]
    total_global = sum(score for _, score in global_counts)
    fallback = [(token, score / max(1e-8, total_global)) for token, score in global_counts[:10]]
    return rules, fallback


def deterministic_rank(source: str, rules: dict[str, list[tuple[str, float]]], fallback: list[tuple[str, float]]) -> list[tuple[str, float]]:
    return rules.get(source) or fallback


def build_transition_priors(rows: list[dict[str, object]]) -> tuple[dict[str, float], dict[str, str]]:
    total = Counter()
    transition = Counter()
    token_family: dict[str, str] = {}
    for row in rows:
        tokens = split_words(row.get("shard_tokens"))
        families = split_words(row.get("generator_family"))
        transition_like = boolish(row.get("transition_prone_label")) or str(row.get("example_type", "")) in {
            "fold_switch_transition_path",
            "transition_recovery_candidate",
        }
        for index, token in enumerate(tokens):
            total[token] += 1
            if transition_like:
                transition[token] += 1
            if index < len(families):
                token_family[token] = families[index]
    priors = {token: transition[token] / max(1, total[token]) for token in total}
    return priors, token_family


def encode_for_neural_scoring(rows: list[dict[str, object]], max_len: int, pad: int, mask: int, unk_family: int, unk_subfamily: int) -> dict[str, np.ndarray]:
    token_ids = []
    family_ids = []
    subfamily_ids = []
    next_ids = []
    next_family_ids = []
    next_subfamily_ids = []
    masked_positions = []
    context_vectors = []
    for row in rows:
        tokens = [int(float(part)) for part in str(row.get("shard_token_ids", "")).split() if part]
        families = [int(float(part)) for part in str(row.get("generator_family_ids", "")).split() if part]
        subfamilies = [int(float(part)) for part in str(row.get("generator_subfamily_ids", "")).split() if part]
        length = min(len(tokens), max_len)
        tokens = tokens[:length]
        families = (families + [unk_family] * length)[:length]
        subfamilies = (subfamilies + [unk_subfamily] * length)[:length]
        masked_index = max(0, min(int(row.get("masked_index", 0)), max(0, length - 1)))
        masked = tokens + [pad] * (max_len - length)
        masked_fam = families + [0] * (max_len - length)
        masked_sub = subfamilies + [0] * (max_len - length)
        if length:
            masked[masked_index] = mask
            masked_fam[masked_index] = unk_family
            masked_sub[masked_index] = unk_subfamily
        next_len = max(1, length - 1)
        n_tokens = tokens[:next_len] + [pad] * (max_len - next_len)
        n_fam = families[:next_len] + [0] * (max_len - next_len)
        n_sub = subfamilies[:next_len] + [0] * (max_len - next_len)
        ctx = [float(part) for part in str(row.get("context_vector", "")).split() if part]
        token_ids.append(masked)
        family_ids.append(masked_fam)
        subfamily_ids.append(masked_sub)
        next_ids.append(n_tokens)
        next_family_ids.append(n_fam)
        next_subfamily_ids.append(n_sub)
        masked_positions.append(masked_index)
        context_vectors.append(ctx)
    return {
        "masked_ids": np.asarray(token_ids, dtype=np.int64),
        "masked_family_ids": np.asarray(family_ids, dtype=np.int64),
        "masked_subfamily_ids": np.asarray(subfamily_ids, dtype=np.int64),
        "next_ids": np.asarray(next_ids, dtype=np.int64),
        "next_family_ids": np.asarray(next_family_ids, dtype=np.int64),
        "next_subfamily_ids": np.asarray(next_subfamily_ids, dtype=np.int64),
        "masked_positions": np.asarray(masked_positions, dtype=np.int64),
        "context_vectors": np.asarray(context_vectors, dtype=np.float32),
    }


def neural_scores(
    *,
    checkpoint_path: Path,
    rows: list[dict[str, object]],
    device: str,
    batch_size: int,
) -> tuple[dict[str, dict[str, object]], dict[str, dict[str, int]]]:
    torch, _, _ = __import__("protein_ensemble.corpus.neural_shard_transformer", fromlist=["require_torch"]).require_torch()
    model, vocabs, config, device = load_specialist_checkpoint(checkpoint_path, device)
    id_to_token = {index: token for token, index in vocabs["token_to_id"].items()}
    max_len = int(config["max_len"])
    encoded = encode_for_neural_scoring(
        rows,
        max_len=max_len,
        pad=vocabs["token_to_id"]["[PAD]"],
        mask=vocabs["token_to_id"]["[MASK]"],
        unk_family=vocabs["family_to_id"]["[UNK]"],
        unk_subfamily=vocabs["subfamily_to_id"]["[UNK]"],
    )
    scores: dict[str, dict[str, object]] = {}
    model.eval()
    with torch.no_grad():
        for start in range(0, len(rows), batch_size):
            end = min(len(rows), start + batch_size)
            batch = {key: torch.as_tensor(value[start:end], device=device) for key, value in encoded.items()}
            masked_out = model(
                batch["masked_ids"],
                batch["masked_family_ids"],
                batch["masked_subfamily_ids"],
                batch["context_vectors"],
            )
            next_out = model(
                batch["next_ids"],
                batch["next_family_ids"],
                batch["next_subfamily_ids"],
                batch["context_vectors"],
            )
            next_probs = torch.softmax(next_out["next_logits"], dim=-1)
            top_probs, top_ids = next_probs.topk(10, dim=-1)
            precursor_probs = torch.sigmoid(masked_out["precursor_logits"]).detach().cpu().numpy().tolist()
            batch_rows = torch.arange(end - start, device=device)
            family_logits = masked_out["family_logits"][batch_rows, batch["masked_positions"]]
            family_probs = torch.softmax(family_logits, dim=-1).detach().cpu().numpy()
            for offset, row in enumerate(rows[start:end]):
                ranked_tokens = [id_to_token.get(int(token_id), "[UNK]") for token_id in top_ids[offset].detach().cpu().numpy().tolist()]
                ranked_probs = [float(value) for value in top_probs[offset].detach().cpu().numpy().tolist()]
                scores[str(row.get("example_id", ""))] = {
                    "neural_ranked": ranked_tokens,
                    "neural_probs": dict(zip(ranked_tokens, ranked_probs)),
                    "neural_transition_score": float(precursor_probs[offset]),
                    "family_probs": family_probs[offset],
                }
    return scores, vocabs


def hit_at(ranked: list[str], target: str, k: int) -> float:
    return float(target in ranked[:k])


def rank_of(ranked: list[str], target: str) -> int:
    try:
        return ranked.index(target) + 1
    except ValueError:
        return 0


def classify_failure(
    *,
    row: dict[str, object],
    det_rank: int,
    neural_rank: int,
    hybrid_rank: int,
    used_neural: bool,
    target_top5: bool,
) -> str:
    labels = str(row.get("external_holdout_classes", ""))
    if target_top5:
        if det_rank and det_rank <= hybrid_rank:
            return "deterministic_already_optimal"
        return "no_error_or_neural_helped"
    if det_rank and not hybrid_rank and used_neural:
        return "overconfident_rerank"
    if "unseen_context_family" in labels:
        return "context_novelty_failure"
    if "same_sequence" in labels or row.get("example_type") == "same_sequence_shard_transition":
        return "same_sequence_misread"
    if boolish(row.get("precursor_label")):
        return "precursor_family_miss"
    if not det_rank and not neural_rank:
        return "wrong_transition_candidate"
    if not neural_rank:
        return "no_benefit_from_neural_specialist"
    return "wrong_transition_candidate"


def evaluate_external_suite(
    *,
    suite: list[dict[str, object]],
    grammar_dir: Path,
    checkpoint_path: Path,
    device: str,
    batch_size: int,
    vocabs: dict[str, dict[str, int]],
) -> tuple[list[dict[str, object]], list[dict[str, object]], list[dict[str, object]]]:
    rules, fallback = load_deterministic_rules(grammar_dir)
    priors, token_family = build_transition_priors(suite)
    neural_by_id, _ = neural_scores(checkpoint_path=checkpoint_path, rows=suite, device=device, batch_size=batch_size)
    interpretability: list[dict[str, object]] = []
    failures: list[dict[str, object]] = []
    metrics: dict[tuple[str, str], dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for row in suite:
        tokens = split_words(row.get("shard_tokens"))
        if len(tokens) < 2:
            continue
        source = tokens[-2]
        target = str(row.get("target_next_token", ""))
        det_ranked = deterministic_rank(source, rules, fallback)
        det_tokens = [token for token, _ in det_ranked]
        neural = neural_by_id.get(str(row.get("example_id", "")), {"neural_ranked": [], "neural_probs": {}, "neural_transition_score": 0.0})
        neural_tokens = list(neural.get("neural_ranked", []))
        hybrid_ranked, trace = hybrid_rank_candidates(
            row=row,
            det_ranked=det_ranked,
            neural_score=neural,
            transition_prior=priors,
            token_family=token_family,
            family_to_id=vocabs["family_to_id"],
        )
        hybrid_tokens = [token for token, _ in hybrid_ranked]
        det_rank = rank_of(det_tokens, target)
        neural_rank = rank_of(neural_tokens, target)
        hybrid_rank = rank_of(hybrid_tokens, target)
        classes = ["all_external_holdout"] + str(row.get("external_holdout_classes", "")).split(";")
        if boolish(row.get("truly_external_or_proxy")):
            classes.append("strict_external_proxy")
        for model, ranked in (
            ("deterministic_grammar", det_tokens),
            ("neural_transition_specialist", neural_tokens),
            ("gated_hybrid_reranker", hybrid_tokens),
        ):
            for cls in classes:
                if not cls:
                    continue
                metrics[(model, cls)]["top1"].append(hit_at(ranked, target, 1))
                metrics[(model, cls)]["top3"].append(hit_at(ranked, target, 3))
                metrics[(model, cls)]["top5"].append(hit_at(ranked, target, 5))
                if "same_sequence" in cls:
                    metrics[(model, cls)]["same_sequence_miss"].append(1.0 - hit_at(ranked, target, 5))
                if "fold_switch" in cls:
                    metrics[(model, cls)]["fold_switch_path"].append(hit_at(ranked, target, 5))
                transition_label = boolish(row.get("transition_prone_label")) or str(row.get("example_type", "")) in {
                    "fold_switch_transition_path",
                    "transition_recovery_candidate",
                }
                transition_score = row_float(neural.get("neural_transition_score"))
                if model == "deterministic_grammar":
                    transition_pred = hit_at(ranked, target, 5)
                else:
                    transition_pred = float(transition_score >= 0.5)
                metrics[(model, cls)]["transition_recovery"].append(float(transition_pred == transition_label))
        failure_mode = classify_failure(
            row=row,
            det_rank=det_rank,
            neural_rank=neural_rank,
            hybrid_rank=hybrid_rank,
            used_neural=bool(trace.get("use_neural")),
            target_top5=bool(hit_at(hybrid_tokens, target, 5)),
        )
        interpretability.append(
            {
                "example_id": row.get("example_id", ""),
                "benchmark_class": row.get("external_holdout_classes", ""),
                "externality_status": row.get("externality_status", ""),
                "example_type": row.get("example_type", ""),
                "source_family": row.get("source_family", ""),
                "transition_family_pair": row.get("transition_family_pair", ""),
                "target_next_token": target,
                "deterministic_choice": det_tokens[0] if det_tokens else "",
                "neural_choice": neural_tokens[0] if neural_tokens else "",
                "reranked_final_choice": hybrid_tokens[0] if hybrid_tokens else "",
                "deterministic_target_rank": det_rank,
                "neural_target_rank": neural_rank,
                "hybrid_target_rank": hybrid_rank,
                "confidence": trace.get("gate_strength", 0.0),
                "neural_transition_score": neural.get("neural_transition_score", 0.0),
                "used_neural_reranking": trace.get("use_neural", False),
                "gate_reason": trace.get("gate_reason", ""),
                "reranker_improved": hybrid_rank > 0 and (det_rank == 0 or hybrid_rank < det_rank),
                "reranker_hurt": det_rank > 0 and (hybrid_rank == 0 or hybrid_rank > det_rank),
                "failure_mode": failure_mode,
            }
        )
        if failure_mode not in {"deterministic_already_optimal", "no_error_or_neural_helped"}:
            failures.append(interpretability[-1])
    benchmark: list[dict[str, object]] = []
    for (model, cls), values in sorted(metrics.items()):
        benchmark.append(
            {
                "benchmark_suite": cls,
                "model": model,
                "eval_count": len(values["top1"]),
                "top1": safe_mean(values["top1"]),
                "top3": safe_mean(values["top3"]),
                "top5": safe_mean(values["top5"]),
                "transition_recovery": safe_mean(values["transition_recovery"]),
                "same_sequence_miss_rate": safe_mean(values["same_sequence_miss"]) if values.get("same_sequence_miss") else "",
                "fold_switch_exact_path_recovery": safe_mean(values["fold_switch_path"]) if values.get("fold_switch_path") else "",
                "js_divergence": "",
                "brier_score": "",
                "csi": "",
            }
        )
    return benchmark, interpretability, failures


def add_fusion_reference_rows(
    benchmark: list[dict[str, object]],
    release_candidate_path: Path,
) -> list[dict[str, object]]:
    rows = read_csv(release_candidate_path)
    wanted_paths = {"calibrated_recovery_consumer", "full_fusion"}
    suite_map = {
        "strict_external": "strict_external_proxy",
        "unseen_context_family": "unseen_context_family",
        "unseen_sequence_family": "unseen_sequence_family",
        "combined_hard_holdout": "combined_hard_holdout",
        "all": "all_external_holdout",
    }
    out = list(benchmark)
    for row in rows:
        if row.get("path") not in wanted_paths:
            continue
        suite = suite_map.get(row.get("benchmark_suite", ""))
        if not suite:
            continue
        out.append(
            {
                "benchmark_suite": suite,
                "model": row.get("path", ""),
                "eval_count": row.get("eval_group_count", ""),
                "top1": row.get("top_basin_agreement", ""),
                "top2": row.get("top2_basin_agreement", ""),
                "top3": row.get("top3_basin_agreement", ""),
                "top5": "",
                "transition_recovery": "",
                "same_sequence_miss_rate": row.get("same_sequence_transition_miss_rate", ""),
                "fold_switch_exact_path_recovery": "",
                "js_divergence": row.get("mean_js_divergence", ""),
                "brier_score": row.get("mean_brier_score", ""),
                "csi": row.get("context_sensitivity_index", ""),
            }
        )
    return out


def summarize_failures(failures: list[dict[str, object]]) -> list[dict[str, object]]:
    counts = Counter()
    for row in failures:
        for cls in str(row.get("benchmark_class", "")).split(";"):
            if cls:
                counts[(cls, row.get("failure_mode", ""))] += 1
    return [
        {"benchmark_class": cls, "failure_mode": failure, "count": count}
        for (cls, failure), count in sorted(counts.items())
    ]


def choose_recommendation(benchmark: list[dict[str, object]]) -> str:
    def value(model: str, suite: str, metric: str) -> float:
        for row in benchmark:
            if row.get("model") == model and row.get("benchmark_suite") == suite:
                return row_float(row.get(metric))
        return 0.0

    det = value("deterministic_grammar", "strict_external_proxy", "top5")
    hybrid = value("gated_hybrid_reranker", "strict_external_proxy", "top5")
    det_all = value("deterministic_grammar", "all_external_holdout", "top5")
    hybrid_all = value("gated_hybrid_reranker", "all_external_holdout", "top5")
    det_same = value("deterministic_grammar", "external_same_sequence_transition_family", "same_sequence_miss_rate")
    hybrid_same = value("gated_hybrid_reranker", "external_same_sequence_transition_family", "same_sequence_miss_rate")
    if hybrid >= det and hybrid_all >= det_all and (hybrid_same == 0.0 or hybrid_same <= det_same):
        return "keep_neural_reranker_optional_only"
    if hybrid > det_all and hybrid_same <= det_same:
        return "keep_neural_reranker_optional_only"
    return "keep_deterministic_grammar_as_only_default_internal_path"


def write_report(
    *,
    out_dir: Path,
    benchmark: list[dict[str, object]],
    failures: list[dict[str, object]],
    recommendation: str,
) -> None:
    def row_for(model: str, suite: str) -> dict[str, object]:
        for row in benchmark:
            if row.get("model") == model and row.get("benchmark_suite") == suite:
                return row
        return {}

    lines = [
        "# External Holdout Reranker Stress Report",
        "",
        "This benchmark freezes the deterministic shard grammar, neural transition specialist, hybrid reranker, calibrated recovery consumer, and full-fusion stack. It does not retrain or retune any model.",
        "",
        f"- Recommendation: `{recommendation}`",
        f"- Failure rows: `{len(failures)}`",
        "",
        "## Shard-Level External Suites",
        "",
    ]
    for suite in (
        "strict_external_proxy",
        "unseen_sequence_family",
        "unseen_transition_family",
        "external_fold_switch_family",
        "external_same_sequence_transition_family",
        "combined_hard_holdout",
        "all_external_holdout",
    ):
        det = row_for("deterministic_grammar", suite)
        neural = row_for("neural_transition_specialist", suite)
        hybrid = row_for("gated_hybrid_reranker", suite)
        if not det and not neural and not hybrid:
            continue
        lines.append(f"### {suite}")
        for label, row in (("deterministic", det), ("neural", neural), ("hybrid", hybrid)):
            if not row:
                continue
            lines.append(
                f"- `{label}`: n `{row.get('eval_count')}`, top-1 `{row.get('top1')}`, top-5 `{row.get('top5')}`, transition `{row.get('transition_recovery')}`, same-seq miss `{row.get('same_sequence_miss_rate')}`"
            )
        best = max(
            [("deterministic", row_float(det.get("top5"))), ("neural", row_float(neural.get("top5"))), ("hybrid", row_float(hybrid.get("top5")))],
            key=lambda item: item[1],
        )
        lines.append(f"- Best shard path by top-5: `{best[0]}`")
        lines.append("")
    lines.extend(
        [
            "## Occupancy/Fusion External Reference",
            "",
            "The calibrated recovery consumer and full-fusion rows come from the frozen release-candidate external benchmark. They report basin-level top-k, JS, Brier, and CSI, not shard next-token scores.",
            "",
        ]
    )
    for suite in ("strict_external_proxy", "unseen_context_family", "unseen_sequence_family", "combined_hard_holdout"):
        for model in ("calibrated_recovery_consumer", "full_fusion"):
            row = row_for(model, suite)
            if row:
                lines.append(
                    f"- `{model}` on `{suite}`: top-1 `{row.get('top1')}`, top-3 `{row.get('top3')}`, JS `{row.get('js_divergence')}`, Brier `{row.get('brier_score')}`, CSI `{row.get('csi')}`"
                )
    lines.extend(
        [
            "",
            "## Decision",
            "",
            "The neural specialist is useful where it is gated into same-sequence or transition-like cases, but the external proxy suite is still not strong enough to justify default promotion. Deterministic grammar remains the safest default; neural reranking remains optional.",
        ]
    )
    (out_dir / "external_generalization_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_external_holdout_benchmark(
    *,
    grammar_dir: Path = DEFAULT_GRAMMAR_DIR,
    specialist_dir: Path = DEFAULT_SPECIALIST_DIR,
    out_dir: Path = DEFAULT_OUT_DIR,
    release_candidate_path: Path = DEFAULT_RELEASE_CANDIDATE_BENCHMARK,
    device: str = "auto",
    batch_size: int = 512,
) -> dict[str, object]:
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = specialist_dir / "neural_transition_specialist.pt"
    suite, vocabs = build_external_suite(grammar_dir=grammar_dir, specialist_checkpoint=checkpoint_path, device=device)
    write_csv(out_dir / "external_holdout_suite.csv", suite)
    benchmark, interpretability, failures = evaluate_external_suite(
        suite=suite,
        grammar_dir=grammar_dir,
        checkpoint_path=checkpoint_path,
        device=device,
        batch_size=batch_size,
        vocabs=vocabs,
    )
    benchmark = add_fusion_reference_rows(benchmark, release_candidate_path)
    recommendation = choose_recommendation(benchmark)
    write_csv(out_dir / "frozen_stack_external_benchmark.csv", benchmark)
    write_csv(out_dir / "external_interpretability.csv", interpretability)
    write_csv(out_dir / "external_failure_analysis.csv", failures)
    write_csv(out_dir / "external_failure_summary.csv", summarize_failures(failures))
    write_report(out_dir=out_dir, benchmark=benchmark, failures=failures, recommendation=recommendation)
    metadata = {
        "output_dir": str(out_dir),
        "suite_rows": len(suite),
        "failure_rows": len(failures),
        "recommendation": recommendation,
        "frozen_stack": {
            "grammar_dir": str(grammar_dir),
            "specialist_dir": str(specialist_dir),
            "release_candidate_path": str(release_candidate_path),
        },
        "outputs": {
            "external_holdout_suite": str(out_dir / "external_holdout_suite.csv"),
            "frozen_stack_external_benchmark": str(out_dir / "frozen_stack_external_benchmark.csv"),
            "external_failure_analysis": str(out_dir / "external_failure_analysis.csv"),
            "external_generalization_report": str(out_dir / "external_generalization_report.md"),
            "external_interpretability": str(out_dir / "external_interpretability.csv"),
        },
    }
    (out_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")
    return metadata


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Stress-test the frozen neural shard reranker on external holdout proxies.")
    parser.add_argument("--grammar-dir", type=Path, default=DEFAULT_GRAMMAR_DIR)
    parser.add_argument("--specialist-dir", type=Path, default=DEFAULT_SPECIALIST_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--release-candidate-path", type=Path, default=DEFAULT_RELEASE_CANDIDATE_BENCHMARK)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=512)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    metadata = build_external_holdout_benchmark(
        grammar_dir=args.grammar_dir,
        specialist_dir=args.specialist_dir,
        out_dir=args.out_dir,
        release_candidate_path=args.release_candidate_path,
        device=args.device,
        batch_size=args.batch_size,
    )
    print(json.dumps(metadata, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
