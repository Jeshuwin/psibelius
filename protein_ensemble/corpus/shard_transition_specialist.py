from __future__ import annotations

import argparse
import json
import os
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from protein_ensemble.corpus.data_expansion import read_csv, row_float, stable_hash, write_csv
from protein_ensemble.corpus.fold_switch_generator_atlas import boolish, row_int
from protein_ensemble.corpus.neural_shard_transformer import (
    DEFAULT_GRAMMAR_DIR,
    CONTEXT_KEYS,
    build_collate_fn,
    build_vocabs,
    encode_examples,
    expand_rare_training_rows,
    export_embeddings,
    load_deterministic_baseline,
    move_batch,
    require_torch,
    split_words,
    train_model,
)
from protein_ensemble.corpus.shard_grammar import token_sequence


os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

DEFAULT_OUT_DIR = Path("data/peg_shard_transition_specialist")
DEFAULT_NEURAL_DIR = Path("data/peg_neural_shard_transformer")
SPECIALIST_CHECKPOINT = "neural_transition_specialist.pt"


def safe_mean(values: list[float]) -> float:
    return float(np.mean(values)) if values else 0.0


def hard_case_role(row: dict[str, object]) -> tuple[str, int]:
    example_type = str(row.get("example_type", ""))
    transition = boolish(row.get("transition_prone_label"))
    precursor = boolish(row.get("precursor_label"))
    basin_shift = boolish(row.get("basin_label"))
    if example_type == "fold_switch_transition_path":
        return "fold_switch_exact_path", 80
    if precursor:
        return "precursor_family_case", 40
    if example_type == "transition_recovery_candidate":
        return "transition_recovery_candidate", 10
    if example_type == "same_sequence_shard_transition":
        return "same_sequence_transition", 6 if basin_shift else 4
    if transition:
        return "transition_prone_region", 8
    return "stable_geometry_control", 1


def build_hard_case_curriculum(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    curriculum: list[dict[str, object]] = []
    for row in rows:
        role, weight = hard_case_role(row)
        tokens = split_words(row.get("shard_tokens"))
        unique_fraction = len(set(tokens)) / max(1, len(tokens))
        hard_score = min(1.0, 0.15 * weight + (1.0 - unique_fraction))
        out = dict(row)
        out["curriculum_role"] = role
        out["curriculum_weight"] = weight
        out["hard_case_score"] = hard_score
        curriculum.append(out)
    return curriculum


def expand_curriculum_rows(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    expanded: list[dict[str, object]] = []
    for row in rows:
        if row.get("split") != "train":
            expanded.append(row)
            continue
        repeat = max(1, min(80, row_int(row.get("curriculum_weight"), default=1)))
        expanded.extend([row] * repeat)
    return expanded


def build_transition_counts(rows: list[dict[str, object]]) -> tuple[dict[str, Counter], Counter, dict[str, float], dict[str, str]]:
    next_counts: dict[str, Counter] = defaultdict(Counter)
    global_counts = Counter()
    transition_score = Counter()
    token_total = Counter()
    token_family: dict[str, str] = {}
    for row in rows:
        tokens = split_words(row.get("shard_tokens"))
        families = split_words(row.get("generator_family"))
        transition = boolish(row.get("transition_prone_label")) or row.get("curriculum_role") in {
            "fold_switch_exact_path",
            "precursor_family_case",
            "transition_recovery_candidate",
        }
        for index, token in enumerate(tokens):
            global_counts[token] += 1
            token_total[token] += 1
            if transition:
                transition_score[token] += 1
            if index < len(families):
                token_family[token] = families[index]
        for left, right in zip(tokens, tokens[1:]):
            next_counts[left][right] += 1
    prior = {token: transition_score[token] / max(1, token_total[token]) for token in token_total}
    return next_counts, global_counts, prior, token_family


def ranked_from_counts(source: str, next_counts: dict[str, Counter], global_counts: Counter, top_k: int = 10) -> list[tuple[str, float]]:
    if next_counts.get(source):
        total = sum(next_counts[source].values())
        return [(token, count / max(1, total)) for token, count in next_counts[source].most_common(top_k)]
    total = sum(global_counts.values())
    return [(token, count / max(1, total)) for token, count in global_counts.most_common(top_k)]


def hit_at(ranked: list[str], target: str, k: int) -> float:
    return float(target in ranked[:k])


def target_rank(ranked: list[str], target: str) -> int:
    try:
        return ranked.index(target) + 1
    except ValueError:
        return 0


def load_specialist_checkpoint(path: Path, device: str) -> tuple[Any, dict[str, dict[str, int]], dict[str, object], str]:
    torch, nn, _ = require_torch()
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    vocabs = checkpoint["vocabs"]
    config = checkpoint["config"]
    from protein_ensemble.corpus.neural_shard_transformer import build_model_class

    model_class = build_model_class(torch, nn)
    model = model_class(
        vocab_size=len(vocabs["token_to_id"]),
        family_size=len(vocabs["family_to_id"]),
        subfamily_size=len(vocabs["subfamily_to_id"]),
        d_model=int(config["d_model"]),
        n_heads=int(config["n_heads"]),
        n_layers=int(config["n_layers"]),
        max_len=int(config["max_len"]),
        dropout=0.0,
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, vocabs, config, device


def neural_scores_for_rows(
    *,
    checkpoint_path: Path,
    rows: list[dict[str, object]],
    device: str,
    batch_size: int,
) -> dict[str, dict[str, object]]:
    torch, _, DataLoader = require_torch()
    model, vocabs, config, device = load_specialist_checkpoint(checkpoint_path, device)
    id_to_token = {index: token for token, index in vocabs["token_to_id"].items()}
    collate = build_collate_fn(
        torch,
        max_len=int(config["max_len"]),
        pad_id=vocabs["token_to_id"]["[PAD]"],
        mask_id=vocabs["token_to_id"]["[MASK]"],
        unk_family_id=vocabs["family_to_id"]["[UNK]"],
        unk_subfamily_id=vocabs["subfamily_to_id"]["[UNK]"],
    )
    loader = DataLoader(rows, batch_size=batch_size, shuffle=False, collate_fn=collate)
    scores: dict[str, dict[str, object]] = {}
    with torch.no_grad():
        for raw_batch in loader:
            batch = move_batch(raw_batch, device)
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
            rows_index = torch.arange(batch["masked_ids"].shape[0], device=device)
            family_logits = masked_out["family_logits"][rows_index, batch["masked_positions"]]
            family_probs = torch.softmax(family_logits, dim=-1).detach().cpu().numpy()
            for index, record in enumerate(raw_batch["example_types"]):
                example_id = str(rows[len(scores)].get("example_id", ""))
                ranked_tokens = [id_to_token.get(int(token_id), "[UNK]") for token_id in top_ids[index].detach().cpu().numpy().tolist()]
                ranked_probs = [float(value) for value in top_probs[index].detach().cpu().numpy().tolist()]
                scores[example_id] = {
                    "neural_ranked": ranked_tokens,
                    "neural_probs": dict(zip(ranked_tokens, ranked_probs)),
                    "neural_transition_score": float(precursor_probs[index]),
                    "family_probs": family_probs[index],
                }
    return scores


def should_use_neural_gate(
    *,
    row: dict[str, object],
    det_ranked: list[tuple[str, float]],
    neural_transition_score: float,
) -> tuple[bool, str, float]:
    example_type = str(row.get("example_type", ""))
    det_gap = 1.0
    if len(det_ranked) >= 2:
        det_gap = det_ranked[0][1] - det_ranked[1][1]
    if example_type == "fold_switch_transition_path":
        return True, "fold_switch_exact_path", 1.0
    if example_type in {"same_sequence_shard_transition", "transition_recovery_candidate"}:
        return True, "same_sequence_or_recovery_candidate", 0.85
    if neural_transition_score >= 0.65:
        return True, "high_neural_transition_score", 0.75
    if det_gap < 0.12 and neural_transition_score >= 0.35:
        return True, "deterministic_uncertain", 0.55
    return False, "stable_or_easy_case", 0.0


def hybrid_rank_candidates(
    *,
    row: dict[str, object],
    det_ranked: list[tuple[str, float]],
    neural_score: dict[str, object],
    transition_prior: dict[str, float],
    token_family: dict[str, str],
    family_to_id: dict[str, int],
) -> tuple[list[tuple[str, float]], dict[str, object]]:
    neural_transition = row_float(neural_score.get("neural_transition_score"))
    use_neural, reason, gate_strength = should_use_neural_gate(
        row=row,
        det_ranked=det_ranked,
        neural_transition_score=neural_transition,
    )
    det_scores = {token: score for token, score in det_ranked}
    neural_probs = neural_score.get("neural_probs", {})
    family_probs = neural_score.get("family_probs")
    candidates = list(dict.fromkeys([token for token, _ in det_ranked] + list(neural_probs.keys())))
    scored: list[tuple[str, float]] = []
    for token in candidates:
        family = token_family.get(token, "[UNK]")
        family_id = family_to_id.get(family, family_to_id.get("[UNK]", 1))
        family_score = float(family_probs[family_id]) if family_probs is not None and family_id < len(family_probs) else 0.0
        det_score = det_scores.get(token, 0.0)
        neural_component = row_float(neural_probs.get(token))
        prior = transition_prior.get(token, 0.0)
        if use_neural:
            score = 0.72 * det_score + gate_strength * (0.20 * neural_component + 0.06 * family_score + 0.02 * prior)
        else:
            score = det_score
        scored.append((token, float(score)))
    scored.sort(key=lambda item: item[1], reverse=True)
    trace = {
        "use_neural": use_neural,
        "gate_reason": reason,
        "gate_strength": gate_strength,
        "neural_transition_score": neural_transition,
    }
    return scored, trace


def build_hybrid_reranker_outputs(
    *,
    out_dir: Path,
    rows: list[dict[str, object]],
    checkpoint_path: Path,
    device: str,
    batch_size: int,
    vocabs: dict[str, dict[str, int]],
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    eval_rows = [row for row in rows if row.get("split") == "test"]
    next_counts, global_counts, transition_prior, token_family = build_transition_counts(rows)
    neural_scores = neural_scores_for_rows(
        checkpoint_path=checkpoint_path,
        rows=eval_rows,
        device=device,
        batch_size=batch_size,
    )
    outputs: list[dict[str, object]] = []
    metrics: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for row in eval_rows:
        tokens = split_words(row.get("shard_tokens"))
        if len(tokens) < 2:
            continue
        source = tokens[-2]
        target = str(row.get("target_next_token", ""))
        example_id = str(row.get("example_id", ""))
        group = str(row.get("example_type", ""))
        det_ranked = ranked_from_counts(source, next_counts, global_counts, top_k=10)
        det_tokens = [token for token, _ in det_ranked]
        neural_score = neural_scores.get(example_id, {"neural_ranked": [], "neural_probs": {}, "neural_transition_score": 0.0})
        neural_tokens = list(neural_score.get("neural_ranked", []))
        hybrid_ranked, trace = hybrid_rank_candidates(
            row=row,
            det_ranked=det_ranked,
            neural_score=neural_score,
            transition_prior=transition_prior,
            token_family=token_family,
            family_to_id=vocabs["family_to_id"],
        )
        hybrid_tokens = [token for token, _ in hybrid_ranked]
        transition_label = boolish(row.get("transition_prone_label")) or group in {
            "fold_switch_transition_path",
            "transition_recovery_candidate",
        }
        transition_hit = float((row_float(trace["neural_transition_score"]) >= 0.5) == transition_label)
        precursor_hit = float((row_float(trace["neural_transition_score"]) >= 0.5) == boolish(row.get("precursor_label")))
        for model_name, ranked in (
            ("deterministic_grammar", det_tokens),
            ("neural_transition_specialist", neural_tokens),
            ("hybrid_reranker", hybrid_tokens),
        ):
            for target_group in ("all", group):
                metrics[(model_name, target_group)]["top1"].append(hit_at(ranked, target, 1))
                metrics[(model_name, target_group)]["top3"].append(hit_at(ranked, target, 3))
                metrics[(model_name, target_group)]["top5"].append(hit_at(ranked, target, 5))
                if model_name != "deterministic_grammar":
                    metrics[(model_name, target_group)]["transition_recovery"].append(transition_hit)
                    metrics[(model_name, target_group)]["precursor_recovery"].append(precursor_hit)
                else:
                    metrics[(model_name, target_group)]["transition_recovery"].append(float(transition_label))
                    metrics[(model_name, target_group)]["precursor_recovery"].append(float(boolish(row.get("precursor_label"))))
        outputs.append(
            {
                "example_id": example_id,
                "example_type": group,
                "source_id": row.get("source_id", ""),
                "target_next_token": target,
                "deterministic_top1": det_tokens[0] if det_tokens else "",
                "deterministic_top5": " ".join(det_tokens[:5]),
                "neural_top1": neural_tokens[0] if neural_tokens else "",
                "neural_top5": " ".join(neural_tokens[:5]),
                "hybrid_top1": hybrid_tokens[0] if hybrid_tokens else "",
                "hybrid_top5": " ".join(hybrid_tokens[:5]),
                "deterministic_target_rank": target_rank(det_tokens, target),
                "neural_target_rank": target_rank(neural_tokens, target),
                "hybrid_target_rank": target_rank(hybrid_tokens, target),
                "used_neural_reranking": trace["use_neural"],
                "gate_reason": trace["gate_reason"],
                "gate_strength": trace["gate_strength"],
                "neural_transition_score": trace["neural_transition_score"],
                "transition_prone_region": transition_label,
                "neural_helped": target_rank(hybrid_tokens, target) > 0 and (
                    target_rank(det_tokens, target) == 0 or target_rank(hybrid_tokens, target) < target_rank(det_tokens, target)
                ),
                "neural_hurt": target_rank(det_tokens, target) > 0 and (
                    target_rank(hybrid_tokens, target) == 0 or target_rank(hybrid_tokens, target) > target_rank(det_tokens, target)
                ),
            }
        )
    benchmark: list[dict[str, object]] = []
    for (model_name, group), values in sorted(metrics.items()):
        same_sequence = group in {"same_sequence_shard_transition", "transition_recovery_candidate"}
        benchmark.append(
            {
                "model": model_name,
                "benchmark_set": group,
                "eval_count": len(values["top1"]),
                "next_shard_top1": safe_mean(values["top1"]),
                "next_shard_top3": safe_mean(values["top3"]),
                "next_shard_top5": safe_mean(values["top5"]),
                "precursor_recovery": safe_mean(values["precursor_recovery"]),
                "transition_recovery": safe_mean(values["transition_recovery"]),
                "same_sequence_miss_rate": 1.0 - safe_mean(values["top5"]) if same_sequence else "",
                "fold_switch_exact_path_recovery": safe_mean(values["top5"]) if group == "fold_switch_transition_path" else "",
            }
        )
    write_csv(out_dir / "hybrid_reranker_outputs.csv", outputs)
    write_csv(out_dir / "hybrid_reranker_benchmark.csv", benchmark)
    return outputs, benchmark


def model_metric(benchmark: list[dict[str, object]], model: str, group: str, metric: str) -> float:
    for row in benchmark:
        if row.get("model") == model and row.get("benchmark_set") == group:
            return row_float(row.get(metric))
    return 0.0


def choose_promotion(benchmark: list[dict[str, object]]) -> str:
    det_top5 = model_metric(benchmark, "deterministic_grammar", "all", "next_shard_top5")
    hybrid_top5 = model_metric(benchmark, "hybrid_reranker", "all", "next_shard_top5")
    det_same = model_metric(benchmark, "deterministic_grammar", "same_sequence_shard_transition", "same_sequence_miss_rate")
    hybrid_same = model_metric(benchmark, "hybrid_reranker", "same_sequence_shard_transition", "same_sequence_miss_rate")
    det_fold = model_metric(benchmark, "deterministic_grammar", "fold_switch_transition_path", "fold_switch_exact_path_recovery")
    hybrid_fold = model_metric(benchmark, "hybrid_reranker", "fold_switch_transition_path", "fold_switch_exact_path_recovery")
    neural_transition = model_metric(benchmark, "neural_transition_specialist", "all", "transition_recovery")
    if hybrid_top5 >= det_top5 and hybrid_same <= det_same and hybrid_fold >= det_fold:
        if neural_transition >= 0.75:
            return "promote_neural_as_default_transition_specialist_for_hard_cases"
        return "promote_neural_to_optional_reranker"
    if hybrid_fold >= det_fold and hybrid_same <= det_same + 0.001:
        return "promote_neural_to_optional_reranker"
    return "keep_neural_model_shadow_only"


def write_hybrid_model(
    *,
    out_dir: Path,
    recommendation: str,
    benchmark: list[dict[str, object]],
    checkpoint_path: Path,
    config: dict[str, object],
) -> dict[str, object]:
    model = {
        "model_type": "hybrid_deterministic_neural_shard_reranker_v1",
        "front_door_status": "unchanged",
        "deterministic_grammar_role": "backbone",
        "neural_role": "transition_specialist_reranker",
        "checkpoint": str(checkpoint_path),
        "scoring_weights": {
            "deterministic_score": 0.72,
            "neural_next_score": 0.20,
            "generator_family_score": 0.06,
            "transition_prior": 0.02,
        },
        "confidence_gate": {
            "fold_switch_transition_path": "always_use_neural_reranking",
            "same_sequence_or_recovery_candidate": "use_neural_reranking",
            "high_neural_transition_score": 0.65,
            "deterministic_uncertain_gap": 0.12,
            "stable_or_easy_case": "skip_neural_reranking",
        },
        "promotion_recommendation": recommendation,
        "specialist_training_config": config,
        "benchmark_summary": benchmark,
    }
    (out_dir / "hybrid_reranker_model.json").write_text(json.dumps(model, indent=2, sort_keys=True), encoding="utf-8")
    return model


def write_report(
    *,
    out_dir: Path,
    recommendation: str,
    benchmark: list[dict[str, object]],
    outputs: list[dict[str, object]],
) -> None:
    helped = sum(1 for row in outputs if boolish(row.get("neural_helped")))
    hurt = sum(1 for row in outputs if boolish(row.get("neural_hurt")))
    used = sum(1 for row in outputs if boolish(row.get("used_neural_reranking")))
    lines = [
        "# Hybrid Shard Transition Specialist Report",
        "",
        "The deterministic shard grammar remains the backbone. The neural model is used as a gated transition specialist and reranker for hard cases only.",
        "",
        f"- Promotion recommendation: `{recommendation}`",
        f"- Reranked cases: `{used}`",
        f"- Cases improved by neural reranking: `{helped}`",
        f"- Cases hurt by neural reranking: `{hurt}`",
        "",
        "## Benchmark",
        "",
    ]
    for row in benchmark:
        if row.get("benchmark_set") != "all":
            continue
        lines.append(
            f"- `{row.get('model')}`: top-1 `{row.get('next_shard_top1')}`, top-5 `{row.get('next_shard_top5')}`, transition `{row.get('transition_recovery')}`"
        )
    lines.extend(["", "## Key Hard Sets", ""])
    for group in ("fold_switch_transition_path", "same_sequence_shard_transition", "transition_recovery_candidate"):
        for row in benchmark:
            if row.get("benchmark_set") == group:
                lines.append(
                    f"- `{row.get('model')}` on `{group}`: top-1 `{row.get('next_shard_top1')}`, top-5 `{row.get('next_shard_top5')}`, miss `{row.get('same_sequence_miss_rate')}`"
                )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "The hybrid layer is promotion-gated. It should only become active inside PEG when it preserves deterministic grammar coverage while improving hard transition or same-sequence recovery. It is not a front-door change.",
        ]
    )
    (out_dir / "hybrid_reranker_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_transition_specialist(
    *,
    grammar_dir: Path = DEFAULT_GRAMMAR_DIR,
    out_dir: Path = DEFAULT_OUT_DIR,
    epochs: int = 8,
    batch_size: int = 512,
    d_model: int = 128,
    n_heads: int = 8,
    n_layers: int = 4,
    max_len: int = 16,
    lr: float = 3e-4,
    device: str = "auto",
    seed: int = 23,
) -> dict[str, object]:
    out_dir.mkdir(parents=True, exist_ok=True)
    token_rows = read_csv(grammar_dir / "shard_tokenization_manifest.csv")
    example_rows = read_csv(grammar_dir / "shard_sequence_training_examples.csv")
    if not token_rows or not example_rows:
        raise FileNotFoundError("Run the deterministic shard grammar before building the transition specialist.")
    vocabs, token_attrs = build_vocabs(token_rows, example_rows)
    encoded = encode_examples(example_rows, vocabs, token_attrs)
    curriculum = build_hard_case_curriculum(encoded)
    write_csv(out_dir / "hard_case_curriculum.csv", curriculum)
    train_rows = expand_curriculum_rows(curriculum)
    model, metrics, neural_benchmark, resolved_device = train_model(
        out_dir=out_dir,
        rows=train_rows,
        vocabs=vocabs,
        epochs=epochs,
        batch_size=batch_size,
        d_model=d_model,
        n_heads=n_heads,
        n_layers=n_layers,
        max_len=max_len,
        lr=lr,
        train_limit=0,
        val_limit=0,
        test_limit=0,
        fold_switch_multiplier=1,
        seed=seed,
        device=device,
    )
    checkpoint_path = out_dir / SPECIALIST_CHECKPOINT
    shutil.copy2(out_dir / "neural_shard_transformer.pt", checkpoint_path)
    export_embeddings(out_dir=out_dir, model=model, vocabs=vocabs, rows=curriculum)
    write_csv(out_dir / "transition_specialist_training_metrics.csv", metrics)
    outputs, benchmark = build_hybrid_reranker_outputs(
        out_dir=out_dir,
        rows=curriculum,
        checkpoint_path=checkpoint_path,
        device=resolved_device,
        batch_size=batch_size,
        vocabs=vocabs,
    )
    recommendation = choose_promotion(benchmark)
    config = {
        "epochs": epochs,
        "batch_size": batch_size,
        "d_model": d_model,
        "n_heads": n_heads,
        "n_layers": n_layers,
        "max_len": max_len,
        "lr": lr,
        "seed": seed,
        "device": resolved_device,
        "hard_case_curriculum_rows": len(curriculum),
        "expanded_training_rows": len(train_rows),
    }
    write_hybrid_model(
        out_dir=out_dir,
        recommendation=recommendation,
        benchmark=benchmark,
        checkpoint_path=checkpoint_path,
        config=config,
    )
    write_report(out_dir=out_dir, recommendation=recommendation, benchmark=benchmark, outputs=outputs)
    metadata = {
        "output_dir": str(out_dir),
        "token_rows": len(token_rows),
        "encoded_examples": len(encoded),
        "curriculum_rows": len(curriculum),
        "expanded_training_rows": len(train_rows),
        "device": resolved_device,
        "promotion_recommendation": recommendation,
        "outputs": {
            "hard_case_curriculum": str(out_dir / "hard_case_curriculum.csv"),
            "specialist_checkpoint": str(checkpoint_path),
            "hybrid_reranker_model": str(out_dir / "hybrid_reranker_model.json"),
            "hybrid_reranker_outputs": str(out_dir / "hybrid_reranker_outputs.csv"),
            "hybrid_reranker_benchmark": str(out_dir / "hybrid_reranker_benchmark.csv"),
            "hybrid_reranker_report": str(out_dir / "hybrid_reranker_report.md"),
        },
    }
    (out_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")
    return metadata


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train a neural shard transition specialist and hybrid reranker.")
    parser.add_argument("--grammar-dir", type=Path, default=DEFAULT_GRAMMAR_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--n-heads", type=int, default=8)
    parser.add_argument("--n-layers", type=int, default=4)
    parser.add_argument("--max-len", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=23)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    metadata = build_transition_specialist(
        grammar_dir=args.grammar_dir,
        out_dir=args.out_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        max_len=args.max_len,
        lr=args.lr,
        device=args.device,
        seed=args.seed,
    )
    print(json.dumps(metadata, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
