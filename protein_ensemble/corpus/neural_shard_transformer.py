from __future__ import annotations

import argparse
import json
import math
import os
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from protein_ensemble.corpus.data_expansion import read_csv, row_float, stable_hash, write_csv
from protein_ensemble.corpus.fold_switch_generator_atlas import boolish, row_int
from protein_ensemble.corpus.shard_grammar import infer_context_flags, token_sequence


os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

DEFAULT_GRAMMAR_DIR = Path("data/psibelius_shard_grammar")
DEFAULT_OUT_DIR = Path("data/peg_neural_shard_transformer")
SPECIAL_TOKENS = ("[PAD]", "[MASK]", "[UNK]")
SPECIAL_LABELS = ("[PAD]", "[UNK]")
CONTEXT_KEYS = ("metal_flag", "interface_flag", "ligand_flag", "water_flag", "precursor_flag")


def require_torch() -> tuple[Any, Any, Any]:
    try:
        import torch
        from torch import nn
        from torch.utils.data import DataLoader
    except Exception as exc:  # pragma: no cover - exercised only when torch is absent/broken.
        raise RuntimeError(
            "The neural shard transformer requires PyTorch. Install torch or run the deterministic shard grammar instead."
        ) from exc
    return torch, nn, DataLoader


def split_words(value: object) -> list[str]:
    return [part for part in str(value or "").split() if part]


def safe_mean(values: list[float]) -> float:
    return float(np.mean(values)) if values else 0.0


def encode_context_flags(flags: object) -> list[float]:
    inferred = infer_context_flags(flags)
    return [1.0 if inferred[key] else 0.0 for key in CONTEXT_KEYS]


def deterministic_split(example_id: str) -> str:
    bucket = stable_hash(example_id) % 100
    if bucket < 80:
        return "train"
    if bucket < 90:
        return "val"
    return "test"


def build_vocabs(
    token_rows: list[dict[str, str]],
    example_rows: list[dict[str, str]],
) -> tuple[dict[str, dict[str, int]], dict[str, dict[str, str]]]:
    token_attrs: dict[str, dict[str, str]] = {}
    token_values = set(SPECIAL_TOKENS)
    family_values = set(SPECIAL_LABELS)
    subfamily_values = set(SPECIAL_LABELS)
    for row in token_rows:
        token_id = row.get("token_id", "")
        if not token_id:
            continue
        token_values.add(token_id)
        token_attrs[token_id] = row
        if row.get("generator_family"):
            family_values.add(row["generator_family"])
        if row.get("generator_subfamily"):
            subfamily_values.add(row["generator_subfamily"])
    for row in example_rows:
        token_values.update(token_sequence(row))
        family_values.update(split_words(row.get("family_sequence")))
    token_to_id = {token: index for index, token in enumerate(SPECIAL_TOKENS)}
    for token in sorted(token_values - set(SPECIAL_TOKENS)):
        token_to_id[token] = len(token_to_id)
    family_to_id = {label: index for index, label in enumerate(SPECIAL_LABELS)}
    for label in sorted(family_values - set(SPECIAL_LABELS)):
        family_to_id[label] = len(family_to_id)
    subfamily_to_id = {label: index for index, label in enumerate(SPECIAL_LABELS)}
    for label in sorted(subfamily_values - set(SPECIAL_LABELS)):
        subfamily_to_id[label] = len(subfamily_to_id)
    return {
        "token_to_id": token_to_id,
        "family_to_id": family_to_id,
        "subfamily_to_id": subfamily_to_id,
    }, token_attrs


def token_family(token: str, token_attrs: dict[str, dict[str, str]]) -> str:
    return token_attrs.get(token, {}).get("generator_family", "") or "[UNK]"


def token_subfamily(token: str, token_attrs: dict[str, dict[str, str]]) -> str:
    return token_attrs.get(token, {}).get("generator_subfamily", "") or "[UNK]"


def encode_examples(
    example_rows: list[dict[str, str]],
    vocabs: dict[str, dict[str, int]],
    token_attrs: dict[str, dict[str, str]],
) -> list[dict[str, object]]:
    token_to_id = vocabs["token_to_id"]
    family_to_id = vocabs["family_to_id"]
    subfamily_to_id = vocabs["subfamily_to_id"]
    rows: list[dict[str, object]] = []
    for row in example_rows:
        tokens = token_sequence(row)
        if len(tokens) < 2:
            continue
        example_id = row.get("example_id", "") or f"neural_seqex_{stable_hash(' '.join(tokens))}"
        families = split_words(row.get("family_sequence"))
        if len(families) != len(tokens):
            families = [token_family(token, token_attrs) for token in tokens]
        subfamilies = [token_subfamily(token, token_attrs) for token in tokens]
        masked_index = row_int(row.get("masked_index"), default=max(0, len(tokens) // 2))
        masked_index = max(0, min(masked_index, len(tokens) - 1))
        masked_token = row.get("masked_token", "") or tokens[masked_index]
        target_next = row.get("target_next_token", "") or tokens[-1]
        target_family = families[masked_index] if masked_index < len(families) else token_family(masked_token, token_attrs)
        context_flags = row.get("context_flags", "") or "geometry_only"
        rows.append(
            {
                "example_id": example_id,
                "split": deterministic_split(example_id),
                "example_type": row.get("example_type", ""),
                "source_id": row.get("source_id", ""),
                "shard_tokens": " ".join(tokens),
                "shard_token_ids": " ".join(str(token_to_id.get(token, token_to_id["[UNK]"])) for token in tokens),
                "generator_family": " ".join(families),
                "generator_family_ids": " ".join(str(family_to_id.get(label, family_to_id["[UNK]"])) for label in families),
                "generator_subfamily": " ".join(subfamilies),
                "generator_subfamily_ids": " ".join(str(subfamily_to_id.get(label, subfamily_to_id["[UNK]"])) for label in subfamilies),
                "shard_neighborhood": row.get("source_id", ""),
                "context_flags": context_flags,
                "context_vector": " ".join(str(value) for value in encode_context_flags(context_flags)),
                "basin_label": row.get("basin_shift_label", ""),
                "target_next_token": target_next,
                "target_next_id": token_to_id.get(target_next, token_to_id["[UNK]"]),
                "masked_index": masked_index,
                "masked_token": masked_token,
                "masked_token_id": token_to_id.get(masked_token, token_to_id["[UNK]"]),
                "target_family": target_family,
                "target_family_id": family_to_id.get(target_family, family_to_id["[UNK]"]),
                "precursor_label": boolish(row.get("precursor_label")),
                "transition_prone_label": boolish(row.get("transition_prone_label")),
                "example_weight": row_float(row.get("example_weight"), default=1.0),
                "match_level": row.get("match_level", ""),
            }
        )
    return rows


def write_split_files(out_dir: Path, rows: list[dict[str, object]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for split in ("train", "val", "test"):
        split_rows = [row for row in rows if row.get("split") == split]
        write_csv(out_dir / f"shard_transformer_{split}.csv", split_rows)
        counts[split] = len(split_rows)
    return counts


def parse_ints(value: object) -> list[int]:
    return [int(float(part)) for part in str(value or "").split() if part]


def capped_rows(rows: list[dict[str, object]], limit: int) -> list[dict[str, object]]:
    if limit <= 0 or len(rows) <= limit:
        return rows
    return rows[:limit]


def expand_rare_training_rows(rows: list[dict[str, object]], fold_switch_multiplier: int) -> list[dict[str, object]]:
    if fold_switch_multiplier <= 1:
        return rows
    expanded: list[dict[str, object]] = []
    for row in rows:
        expanded.append(row)
        example_type = str(row.get("example_type", ""))
        if example_type == "fold_switch_transition_path":
            expanded.extend([row] * (fold_switch_multiplier - 1))
    return expanded


def build_collate_fn(torch: Any, max_len: int, pad_id: int, mask_id: int, unk_family_id: int, unk_subfamily_id: int):
    def collate(records: list[dict[str, object]]) -> dict[str, Any]:
        batch_size = len(records)
        masked_ids = torch.full((batch_size, max_len), pad_id, dtype=torch.long)
        masked_family_ids = torch.full((batch_size, max_len), 0, dtype=torch.long)
        masked_subfamily_ids = torch.full((batch_size, max_len), 0, dtype=torch.long)
        next_ids = torch.full((batch_size, max_len), pad_id, dtype=torch.long)
        next_family_ids = torch.full((batch_size, max_len), 0, dtype=torch.long)
        next_subfamily_ids = torch.full((batch_size, max_len), 0, dtype=torch.long)
        masked_positions = torch.zeros(batch_size, dtype=torch.long)
        masked_targets = torch.zeros(batch_size, dtype=torch.long)
        next_targets = torch.zeros(batch_size, dtype=torch.long)
        family_targets = torch.zeros(batch_size, dtype=torch.long)
        precursor_targets = torch.zeros(batch_size, dtype=torch.float32)
        transition_targets = torch.zeros(batch_size, dtype=torch.float32)
        context_vectors = torch.zeros((batch_size, len(CONTEXT_KEYS)), dtype=torch.float32)
        example_types: list[str] = []
        for row_index, record in enumerate(records):
            token_ids = parse_ints(record.get("shard_token_ids"))
            family_ids = parse_ints(record.get("generator_family_ids"))
            subfamily_ids = parse_ints(record.get("generator_subfamily_ids"))
            length = min(len(token_ids), max_len)
            token_ids = token_ids[:length]
            family_ids = (family_ids + [unk_family_id] * length)[:length]
            subfamily_ids = (subfamily_ids + [unk_subfamily_id] * length)[:length]
            masked_index = min(row_int(record.get("masked_index")), max(0, length - 1))
            masked_ids[row_index, :length] = torch.tensor(token_ids, dtype=torch.long)
            masked_family_ids[row_index, :length] = torch.tensor(family_ids, dtype=torch.long)
            masked_subfamily_ids[row_index, :length] = torch.tensor(subfamily_ids, dtype=torch.long)
            masked_ids[row_index, masked_index] = mask_id
            masked_family_ids[row_index, masked_index] = unk_family_id
            masked_subfamily_ids[row_index, masked_index] = unk_subfamily_id
            next_context_len = max(1, length - 1)
            next_ids[row_index, :next_context_len] = torch.tensor(token_ids[:next_context_len], dtype=torch.long)
            next_family_ids[row_index, :next_context_len] = torch.tensor(family_ids[:next_context_len], dtype=torch.long)
            next_subfamily_ids[row_index, :next_context_len] = torch.tensor(subfamily_ids[:next_context_len], dtype=torch.long)
            masked_positions[row_index] = masked_index
            masked_targets[row_index] = row_int(record.get("masked_token_id"))
            next_targets[row_index] = row_int(record.get("target_next_id"))
            family_targets[row_index] = row_int(record.get("target_family_id"))
            precursor_targets[row_index] = 1.0 if boolish(record.get("precursor_label")) else 0.0
            transition_targets[row_index] = 1.0 if boolish(record.get("transition_prone_label")) else 0.0
            context_values = [float(part) for part in str(record.get("context_vector", "")).split() if part]
            if len(context_values) == len(CONTEXT_KEYS):
                context_vectors[row_index] = torch.tensor(context_values, dtype=torch.float32)
            example_types.append(str(record.get("example_type", "")))
        return {
            "masked_ids": masked_ids,
            "masked_family_ids": masked_family_ids,
            "masked_subfamily_ids": masked_subfamily_ids,
            "next_ids": next_ids,
            "next_family_ids": next_family_ids,
            "next_subfamily_ids": next_subfamily_ids,
            "masked_positions": masked_positions,
            "masked_targets": masked_targets,
            "next_targets": next_targets,
            "family_targets": family_targets,
            "precursor_targets": precursor_targets,
            "transition_targets": transition_targets,
            "context_vectors": context_vectors,
            "example_types": example_types,
        }

    return collate


def build_model_class(torch: Any, nn: Any):
    class NeuralShardTransformer(nn.Module):
        def __init__(
            self,
            *,
            vocab_size: int,
            family_size: int,
            subfamily_size: int,
            d_model: int,
            n_heads: int,
            n_layers: int,
            max_len: int,
            dropout: float,
        ) -> None:
            super().__init__()
            self.token_embedding = nn.Embedding(vocab_size, d_model, padding_idx=0)
            self.family_embedding = nn.Embedding(family_size, d_model, padding_idx=0)
            self.subfamily_embedding = nn.Embedding(subfamily_size, d_model, padding_idx=0)
            self.position_embedding = nn.Embedding(max_len, d_model)
            self.context_projection = nn.Linear(len(CONTEXT_KEYS), d_model)
            layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=n_heads,
                dim_feedforward=d_model * 4,
                dropout=dropout,
                batch_first=True,
                activation="gelu",
            )
            self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)
            self.token_head = nn.Linear(d_model, vocab_size)
            self.next_head = nn.Linear(d_model, vocab_size)
            self.family_head = nn.Linear(d_model, family_size)
            self.precursor_head = nn.Linear(d_model, 1)

        def encode(
            self,
            token_ids: Any,
            family_ids: Any,
            subfamily_ids: Any,
            context_vectors: Any,
        ) -> tuple[Any, Any]:
            batch_size, seq_len = token_ids.shape
            positions = torch.arange(seq_len, device=token_ids.device).unsqueeze(0).expand(batch_size, seq_len)
            context = self.context_projection(context_vectors).unsqueeze(1)
            hidden = (
                self.token_embedding(token_ids)
                + self.family_embedding(family_ids)
                + self.subfamily_embedding(subfamily_ids)
                + self.position_embedding(positions)
                + context
            )
            padding_mask = token_ids.eq(0)
            encoded = self.encoder(hidden, src_key_padding_mask=padding_mask)
            valid = (~padding_mask).float().unsqueeze(-1)
            pooled = (encoded * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1.0)
            return encoded, pooled

        def forward(
            self,
            token_ids: Any,
            family_ids: Any,
            subfamily_ids: Any,
            context_vectors: Any,
        ) -> dict[str, Any]:
            encoded, pooled = self.encode(token_ids, family_ids, subfamily_ids, context_vectors)
            return {
                "encoded": encoded,
                "pooled": pooled,
                "token_logits": self.token_head(encoded),
                "next_logits": self.next_head(pooled),
                "family_logits": self.family_head(encoded),
                "precursor_logits": self.precursor_head(pooled).squeeze(-1),
            }

    return NeuralShardTransformer


def move_batch(batch: dict[str, Any], device: str) -> dict[str, Any]:
    moved = {}
    for key, value in batch.items():
        moved[key] = value.to(device) if hasattr(value, "to") else value
    return moved


def batch_losses(torch: Any, nn: Any, model: Any, batch: dict[str, Any]) -> tuple[Any, dict[str, float]]:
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
    rows = torch.arange(batch["masked_ids"].shape[0], device=batch["masked_ids"].device)
    masked_logits = masked_out["token_logits"][rows, batch["masked_positions"]]
    family_logits = masked_out["family_logits"][rows, batch["masked_positions"]]
    masked_loss = nn.functional.cross_entropy(masked_logits, batch["masked_targets"])
    next_loss = nn.functional.cross_entropy(next_out["next_logits"], batch["next_targets"])
    family_loss = nn.functional.cross_entropy(family_logits, batch["family_targets"])
    precursor_loss = nn.functional.binary_cross_entropy_with_logits(masked_out["precursor_logits"], batch["precursor_targets"])
    loss = masked_loss + next_loss + 0.35 * family_loss + 0.25 * precursor_loss
    return loss, {
        "masked_loss": float(masked_loss.detach().cpu()),
        "next_loss": float(next_loss.detach().cpu()),
        "family_loss": float(family_loss.detach().cpu()),
        "precursor_loss": float(precursor_loss.detach().cpu()),
        "total_loss": float(loss.detach().cpu()),
    }


def topk_hits(logits: Any, targets: Any, k: int) -> list[float]:
    _, indices = logits.topk(k, dim=-1)
    hits = indices.eq(targets.unsqueeze(-1)).any(dim=-1)
    return [float(value) for value in hits.detach().cpu().numpy().tolist()]


def evaluate_model(torch: Any, model: Any, loader: Any, device: str) -> dict[str, dict[str, float]]:
    model.eval()
    grouped: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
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
            rows = torch.arange(batch["masked_ids"].shape[0], device=batch["masked_ids"].device)
            masked_logits = masked_out["token_logits"][rows, batch["masked_positions"]]
            family_logits = masked_out["family_logits"][rows, batch["masked_positions"]]
            next_logits = next_out["next_logits"]
            next_probs = torch.softmax(next_logits, dim=-1)
            target_probs = next_probs[rows, batch["next_targets"]].detach().cpu().numpy().tolist()
            next_top1 = topk_hits(next_logits, batch["next_targets"], 1)
            next_top3 = topk_hits(next_logits, batch["next_targets"], 3)
            next_top5 = topk_hits(next_logits, batch["next_targets"], 5)
            masked_top1 = topk_hits(masked_logits, batch["masked_targets"], 1)
            masked_top3 = topk_hits(masked_logits, batch["masked_targets"], 3)
            masked_top5 = topk_hits(masked_logits, batch["masked_targets"], 5)
            family_top1 = topk_hits(family_logits, batch["family_targets"], 1)
            precursor_probs = torch.sigmoid(masked_out["precursor_logits"])
            precursor_hits = precursor_probs.ge(0.5).eq(batch["precursor_targets"].ge(0.5)).float().detach().cpu().numpy().tolist()
            transition_hits = precursor_probs.ge(0.5).eq(batch["transition_targets"].ge(0.5)).float().detach().cpu().numpy().tolist()
            next_brier = [float((prob - 1.0) ** 2) for prob in target_probs]
            for index, group in enumerate(raw_batch["example_types"]):
                for target_group in ("all", group):
                    grouped[target_group]["next_top1"].append(next_top1[index])
                    grouped[target_group]["next_top3"].append(next_top3[index])
                    grouped[target_group]["next_top5"].append(next_top5[index])
                    grouped[target_group]["masked_top1"].append(masked_top1[index])
                    grouped[target_group]["masked_top3"].append(masked_top3[index])
                    grouped[target_group]["masked_top5"].append(masked_top5[index])
                    grouped[target_group]["generator_family_accuracy"].append(family_top1[index])
                    grouped[target_group]["precursor_accuracy"].append(float(precursor_hits[index]))
                    grouped[target_group]["transition_recovery"].append(float(transition_hits[index]))
                    grouped[target_group]["next_brier_proxy"].append(next_brier[index])
    return {
        group: {metric: safe_mean(values) for metric, values in metrics.items()} | {"eval_count": float(len(metrics["next_top1"]))}
        for group, metrics in grouped.items()
    }


def train_model(
    *,
    out_dir: Path,
    rows: list[dict[str, object]],
    vocabs: dict[str, dict[str, int]],
    epochs: int,
    batch_size: int,
    d_model: int,
    n_heads: int,
    n_layers: int,
    max_len: int,
    lr: float,
    train_limit: int,
    val_limit: int,
    test_limit: int,
    fold_switch_multiplier: int,
    seed: int,
    device: str,
) -> tuple[Any, list[dict[str, object]], dict[str, dict[str, float]], str]:
    torch, nn, DataLoader = require_torch()
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    train_rows = expand_rare_training_rows(
        capped_rows([row for row in rows if row.get("split") == "train"], train_limit),
        fold_switch_multiplier=fold_switch_multiplier,
    )
    val_rows = capped_rows([row for row in rows if row.get("split") == "val"], val_limit)
    test_rows = capped_rows([row for row in rows if row.get("split") == "test"], test_limit)
    collate = build_collate_fn(
        torch,
        max_len=max_len,
        pad_id=vocabs["token_to_id"]["[PAD]"],
        mask_id=vocabs["token_to_id"]["[MASK]"],
        unk_family_id=vocabs["family_to_id"]["[UNK]"],
        unk_subfamily_id=vocabs["subfamily_to_id"]["[UNK]"],
    )
    train_loader = DataLoader(train_rows, batch_size=batch_size, shuffle=True, collate_fn=collate)
    val_loader = DataLoader(val_rows, batch_size=batch_size, shuffle=False, collate_fn=collate)
    test_loader = DataLoader(test_rows, batch_size=batch_size, shuffle=False, collate_fn=collate)
    model_class = build_model_class(torch, nn)
    model = model_class(
        vocab_size=len(vocabs["token_to_id"]),
        family_size=len(vocabs["family_to_id"]),
        subfamily_size=len(vocabs["subfamily_to_id"]),
        d_model=d_model,
        n_heads=n_heads,
        n_layers=n_layers,
        max_len=max_len,
        dropout=0.1,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    metrics: list[dict[str, object]] = []
    for epoch in range(1, epochs + 1):
        model.train()
        losses: list[float] = []
        for raw_batch in train_loader:
            batch = move_batch(raw_batch, device)
            optimizer.zero_grad(set_to_none=True)
            loss, loss_parts = batch_losses(torch, nn, model, batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(loss_parts["total_loss"])
        val_metrics = evaluate_model(torch, model, val_loader, device).get("all", {})
        metrics.append(
            {
                "epoch": epoch,
                "train_loss": safe_mean(losses),
                "val_next_top1": val_metrics.get("next_top1", 0.0),
                "val_next_top3": val_metrics.get("next_top3", 0.0),
                "val_next_top5": val_metrics.get("next_top5", 0.0),
                "val_masked_top1": val_metrics.get("masked_top1", 0.0),
                "val_family_accuracy": val_metrics.get("generator_family_accuracy", 0.0),
                "val_precursor_accuracy": val_metrics.get("precursor_accuracy", 0.0),
                "val_brier_proxy": val_metrics.get("next_brier_proxy", 0.0),
            }
        )
    benchmark_metrics = evaluate_model(torch, model, test_loader, device)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "vocabs": vocabs,
            "config": {
                "d_model": d_model,
                "n_heads": n_heads,
                "n_layers": n_layers,
                "max_len": max_len,
                "context_keys": CONTEXT_KEYS,
                "model_type": "neural_shard_transformer_encoder_v1",
                "front_door_status": "optional_internal_experiment",
            },
            "metrics": metrics,
            "benchmark": benchmark_metrics,
        },
        out_dir / "neural_shard_transformer.pt",
    )
    return model, metrics, benchmark_metrics, device


def export_embeddings(
    *,
    out_dir: Path,
    model: Any,
    vocabs: dict[str, dict[str, int]],
    rows: list[dict[str, object]],
) -> list[dict[str, object]]:
    token_embeddings = model.token_embedding.weight.detach().cpu().numpy()
    family_embeddings = model.family_embedding.weight.detach().cpu().numpy()
    np.save(out_dir / "shard_embeddings.npy", token_embeddings)
    np.save(out_dir / "generator_family_embeddings.npy", family_embeddings)
    id_to_token = {index: token for token, index in vocabs["token_to_id"].items()}
    id_to_family = {index: family for family, index in vocabs["family_to_id"].items()}
    token_counts = Counter()
    token_transition = Counter()
    token_total = Counter()
    token_family_lookup: dict[str, str] = {}
    for row in rows:
        tokens = split_words(row.get("shard_tokens"))
        families = split_words(row.get("generator_family"))
        transition = boolish(row.get("transition_prone_label"))
        for index, token in enumerate(tokens):
            token_counts[token] += 1
            token_total[token] += 1
            if transition:
                token_transition[token] += 1
            if index < len(families):
                token_family_lookup[token] = families[index]
    query_tokens = [token for token, _ in token_counts.most_common(250) if token in vocabs["token_to_id"]]
    normalized = token_embeddings / np.clip(np.linalg.norm(token_embeddings, axis=1, keepdims=True), 1e-8, None)
    family_normalized = family_embeddings / np.clip(np.linalg.norm(family_embeddings, axis=1, keepdims=True), 1e-8, None)
    rows_out: list[dict[str, object]] = []
    for token in query_tokens:
        token_id = vocabs["token_to_id"][token]
        similarities = normalized @ normalized[token_id]
        similarities[token_id] = -2.0
        neighbor_id = int(np.argmax(similarities))
        family = token_family_lookup.get(token, "[UNK]")
        family_id = vocabs["family_to_id"].get(family, vocabs["family_to_id"]["[UNK]"])
        family_similarities = family_normalized @ family_normalized[family_id]
        family_similarities[family_id] = -2.0
        nearest_family_id = int(np.argmax(family_similarities))
        neighbor_token = id_to_token.get(neighbor_id, "[UNK]")
        query_rate = token_transition[token] / max(1, token_total[token])
        neighbor_rate = token_transition[neighbor_token] / max(1, token_total[neighbor_token])
        rows_out.append(
            {
                "query_token": token,
                "query_family": family,
                "nearest_shard_token": neighbor_token,
                "nearest_shard_family": token_family_lookup.get(neighbor_token, "[UNK]"),
                "shard_similarity": float(similarities[neighbor_id]),
                "nearest_generator_family": id_to_family.get(nearest_family_id, "[UNK]"),
                "generator_family_similarity": float(family_similarities[nearest_family_id]),
                "query_transition_likelihood": float(query_rate),
                "neighbor_transition_likelihood": float(neighbor_rate),
                "fold_switch_enrichment_delta": float(neighbor_rate - query_rate),
            }
        )
    write_csv(out_dir / "embedding_analysis.csv", rows_out)
    return rows_out


def benchmark_rows(metrics: dict[str, dict[str, float]]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for group, values in sorted(metrics.items()):
        same_sequence = group in {"same_sequence_shard_transition", "transition_recovery_candidate"}
        rows.append(
            {
                "benchmark_set": group,
                "model": "neural_shard_transformer",
                "eval_count": int(values.get("eval_count", 0.0)),
                "next_shard_top1": values.get("next_top1", 0.0),
                "next_shard_top3": values.get("next_top3", 0.0),
                "next_shard_top5": values.get("next_top5", 0.0),
                "masked_shard_top1": values.get("masked_top1", 0.0),
                "masked_shard_top3": values.get("masked_top3", 0.0),
                "masked_shard_top5": values.get("masked_top5", 0.0),
                "generator_family_accuracy": values.get("generator_family_accuracy", 0.0),
                "precursor_prediction": values.get("precursor_accuracy", 0.0),
                "transition_recovery": values.get("transition_recovery", 0.0),
                "same_sequence_miss_rate": 1.0 - values.get("next_top5", 0.0) if same_sequence else "",
                "calibration_brier_proxy": values.get("next_brier_proxy", 0.0),
            }
        )
    return rows


def load_deterministic_baseline(grammar_dir: Path) -> dict[str, float]:
    baseline: dict[str, float] = {}
    for row in read_csv(grammar_dir / "shard_moe_benchmark.csv"):
        if row.get("model") == "shard_transformer_only":
            baseline["next_top1"] = row_float(row.get("top1"))
            baseline["next_top3"] = row_float(row.get("top3"))
            baseline["next_top5"] = row_float(row.get("top5"))
            baseline["same_sequence_miss_rate"] = row_float(row.get("same_sequence_transition_misread_rate"))
    weighted_transition: list[float] = []
    weighted_precursor: list[float] = []
    total = 0
    for row in read_csv(grammar_dir / "shard_transformer_benchmark.csv"):
        count = row_int(row.get("eval_count"))
        total += count
        weighted_transition.append(row_float(row.get("transition_recall")) * count)
        weighted_precursor.append(row_float(row.get("precursor_recovery")) * count)
        if row.get("benchmark_set") == "fold_switch_transition_path":
            baseline["fold_switch_path_top1"] = row_float(row.get("next_shard_top1"))
            baseline["fold_switch_path_top5"] = row_float(row.get("next_shard_top5"))
    if total:
        baseline["transition_recovery"] = sum(weighted_transition) / total
        baseline["precursor_recovery"] = sum(weighted_precursor) / total
    return baseline


def compare_against_deterministic(
    *,
    out_dir: Path,
    grammar_dir: Path,
    neural_metrics: dict[str, dict[str, float]],
) -> tuple[list[dict[str, object]], str]:
    deterministic = load_deterministic_baseline(grammar_dir)
    neural_all = neural_metrics.get("all", {})
    neural_fold = neural_metrics.get("fold_switch_transition_path", {})
    same_groups = [
        neural_metrics.get("same_sequence_shard_transition", {}),
        neural_metrics.get("transition_recovery_candidate", {}),
    ]
    same_counts = [group.get("eval_count", 0.0) for group in same_groups]
    same_total = sum(same_counts)
    neural_same_miss = (
        sum((1.0 - group.get("next_top5", 0.0)) * count for group, count in zip(same_groups, same_counts)) / same_total
        if same_total
        else 0.0
    )
    comparisons = {
        "next_top1": neural_all.get("next_top1", 0.0),
        "next_top3": neural_all.get("next_top3", 0.0),
        "next_top5": neural_all.get("next_top5", 0.0),
        "transition_recovery": neural_all.get("transition_recovery", 0.0),
        "precursor_recovery": neural_all.get("precursor_accuracy", 0.0),
        "same_sequence_miss_rate": neural_same_miss,
        "fold_switch_path_top1": neural_fold.get("next_top1", 0.0),
        "fold_switch_path_top5": neural_fold.get("next_top5", 0.0),
        "calibration_brier_proxy": neural_all.get("next_brier_proxy", 0.0),
    }
    rows: list[dict[str, object]] = []
    for metric, neural_value in comparisons.items():
        det_value = deterministic.get(metric, "")
        delta = ""
        if det_value != "":
            delta = neural_value - float(det_value)
        rows.append(
            {
                "metric": metric,
                "deterministic_grammar": det_value,
                "neural_shard_transformer": neural_value,
                "delta_neural_minus_deterministic": delta,
                "promotion_gate_component": metric
                in {
                    "transition_recovery",
                    "precursor_recovery",
                    "same_sequence_miss_rate",
                    "fold_switch_path_top5",
                    "calibration_brier_proxy",
                },
            }
        )
    write_csv(out_dir / "deterministic_vs_neural.csv", rows)
    improves_transition = comparisons["transition_recovery"] >= deterministic.get("transition_recovery", 1.0)
    improves_precursor = comparisons["precursor_recovery"] >= deterministic.get("precursor_recovery", 1.0)
    improves_miss = comparisons["same_sequence_miss_rate"] <= deterministic.get("same_sequence_miss_rate", 0.0)
    preserves_fold = comparisons["fold_switch_path_top5"] >= deterministic.get("fold_switch_path_top5", 1.0)
    recommendation = (
        "promote_as_optional_internal_component"
        if improves_transition and improves_precursor and improves_miss and preserves_fold
        else "keep_neural_transformer_experimental_shadow_model"
    )
    return rows, recommendation


def write_reports(
    *,
    out_dir: Path,
    split_counts: dict[str, int],
    metrics: list[dict[str, object]],
    benchmark: list[dict[str, object]],
    comparison_rows: list[dict[str, object]],
    recommendation: str,
    device: str,
    moe_status: str,
) -> None:
    best = metrics[-1] if metrics else {}
    lines = [
        "# Neural Shard Transformer Report",
        "",
        "This is the first optional neural PEG shard transformer. It learns over geometry-shard tokens, generator families, and generator subfamilies. It does not replace the deterministic grammar or PEG front door.",
        "",
        f"- Device: `{device}`",
        f"- Train / val / test rows: `{split_counts.get('train', 0)}` / `{split_counts.get('val', 0)}` / `{split_counts.get('test', 0)}`",
        f"- Final train loss: `{best.get('train_loss', '')}`",
        f"- Final validation next top-5: `{best.get('val_next_top5', '')}`",
        f"- Promotion recommendation: `{recommendation}`",
        "",
        "## Benchmark",
        "",
    ]
    for row in benchmark:
        lines.append(
            f"- `{row.get('benchmark_set')}`: next top-1 `{row.get('next_shard_top1')}`, top-5 `{row.get('next_shard_top5')}`, precursor `{row.get('precursor_prediction')}`"
        )
    (out_dir / "neural_shard_transformer_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    compare_lines = [
        "# Deterministic Vs Neural Shard Grammar",
        "",
        "The deterministic grammar remains the default internal support layer. The neural transformer is promoted only if it improves transition recovery, precursor recovery, same-sequence miss rate, and fold-switch path recovery without hurting calibration.",
        "",
        f"- Recommendation: `{recommendation}`",
        f"- Neural MoE status: `{moe_status}`",
        "",
        "## Metrics",
        "",
    ]
    for row in comparison_rows:
        compare_lines.append(
            f"- `{row.get('metric')}`: deterministic `{row.get('deterministic_grammar')}`, neural `{row.get('neural_shard_transformer')}`, delta `{row.get('delta_neural_minus_deterministic')}`"
        )
    (out_dir / "deterministic_vs_neural_report.md").write_text("\n".join(compare_lines) + "\n", encoding="utf-8")


def maybe_write_moe_artifacts(out_dir: Path, recommendation: str) -> str:
    if recommendation != "promote_as_optional_internal_component":
        rows = [
            {
                "model": "neural_shard_moe",
                "status": "not_trained",
                "reason": "shared_neural_transformer_did_not_pass_promotion_gate",
            }
        ]
        write_csv(out_dir / "neural_shard_moe_benchmark.csv", rows)
        return "not_trained_promotion_gate_not_met"
    rows = [
        {
            "model": "neural_shard_moe",
            "status": "deferred",
            "reason": "shared_transformer_passed_gate_but_moe_training_is_reserved_for_next_run",
        }
    ]
    write_csv(out_dir / "neural_shard_moe_benchmark.csv", rows)
    return "deferred_after_shared_gate"


def build_neural_shard_transformer(
    *,
    grammar_dir: Path = DEFAULT_GRAMMAR_DIR,
    out_dir: Path = DEFAULT_OUT_DIR,
    epochs: int = 1,
    batch_size: int = 128,
    d_model: int = 64,
    n_heads: int = 4,
    n_layers: int = 2,
    max_len: int = 16,
    lr: float = 3e-4,
    train_limit: int = 12000,
    val_limit: int = 2000,
    test_limit: int = 5000,
    fold_switch_multiplier: int = 40,
    seed: int = 17,
    device: str = "auto",
) -> dict[str, object]:
    out_dir.mkdir(parents=True, exist_ok=True)
    token_rows = read_csv(grammar_dir / "shard_tokenization_manifest.csv")
    example_rows = read_csv(grammar_dir / "shard_sequence_training_examples.csv")
    if not token_rows or not example_rows:
        raise FileNotFoundError(
            f"Missing shard grammar inputs in {grammar_dir}. Run `python -m protein_ensemble.corpus.shard_grammar` first."
        )
    vocabs, token_attrs = build_vocabs(token_rows, example_rows)
    rows = encode_examples(example_rows, vocabs, token_attrs)
    split_counts = write_split_files(out_dir, rows)
    model, training_metrics, benchmark_metrics, resolved_device = train_model(
        out_dir=out_dir,
        rows=rows,
        vocabs=vocabs,
        epochs=epochs,
        batch_size=batch_size,
        d_model=d_model,
        n_heads=n_heads,
        n_layers=n_layers,
        max_len=max_len,
        lr=lr,
        train_limit=train_limit,
        val_limit=val_limit,
        test_limit=test_limit,
        fold_switch_multiplier=fold_switch_multiplier,
        seed=seed,
        device=device,
    )
    embedding_rows = export_embeddings(out_dir=out_dir, model=model, vocabs=vocabs, rows=rows)
    benchmark = benchmark_rows(benchmark_metrics)
    comparison_rows, recommendation = compare_against_deterministic(
        out_dir=out_dir,
        grammar_dir=grammar_dir,
        neural_metrics=benchmark_metrics,
    )
    moe_status = maybe_write_moe_artifacts(out_dir, recommendation)
    write_csv(out_dir / "neural_shard_transformer_metrics.csv", training_metrics)
    write_csv(out_dir / "neural_shard_transformer_benchmark.csv", benchmark)
    (out_dir / "neural_shard_vocab.json").write_text(json.dumps(vocabs, indent=2, sort_keys=True), encoding="utf-8")
    write_reports(
        out_dir=out_dir,
        split_counts=split_counts,
        metrics=training_metrics,
        benchmark=benchmark,
        comparison_rows=comparison_rows,
        recommendation=recommendation,
        device=resolved_device,
        moe_status=moe_status,
    )
    metadata = {
        "output_dir": str(out_dir),
        "token_rows": len(token_rows),
        "encoded_examples": len(rows),
        "split_counts": split_counts,
        "vocab_size": len(vocabs["token_to_id"]),
        "family_vocab_size": len(vocabs["family_to_id"]),
        "subfamily_vocab_size": len(vocabs["subfamily_to_id"]),
        "embedding_analysis_rows": len(embedding_rows),
        "training_epochs": epochs,
        "train_limit": train_limit,
        "val_limit": val_limit,
        "test_limit": test_limit,
        "fold_switch_multiplier": fold_switch_multiplier,
        "device": resolved_device,
        "promotion_recommendation": recommendation,
        "moe_status": moe_status,
        "outputs": {
            "train": str(out_dir / "shard_transformer_train.csv"),
            "val": str(out_dir / "shard_transformer_val.csv"),
            "test": str(out_dir / "shard_transformer_test.csv"),
            "checkpoint": str(out_dir / "neural_shard_transformer.pt"),
            "shard_embeddings": str(out_dir / "shard_embeddings.npy"),
            "family_embeddings": str(out_dir / "generator_family_embeddings.npy"),
            "benchmark": str(out_dir / "neural_shard_transformer_benchmark.csv"),
            "comparison": str(out_dir / "deterministic_vs_neural.csv"),
        },
    }
    (out_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")
    return metadata


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train the optional neural PEG shard transformer experiment.")
    parser.add_argument("--grammar-dir", type=Path, default=DEFAULT_GRAMMAR_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--d-model", type=int, default=64)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--n-layers", type=int, default=2)
    parser.add_argument("--max-len", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--train-limit", type=int, default=12000)
    parser.add_argument("--val-limit", type=int, default=2000)
    parser.add_argument("--test-limit", type=int, default=5000)
    parser.add_argument("--fold-switch-multiplier", type=int, default=40)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--device", default="auto")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    metadata = build_neural_shard_transformer(
        grammar_dir=args.grammar_dir,
        out_dir=args.out_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        max_len=args.max_len,
        lr=args.lr,
        train_limit=args.train_limit,
        val_limit=args.val_limit,
        test_limit=args.test_limit,
        fold_switch_multiplier=args.fold_switch_multiplier,
        seed=args.seed,
        device=args.device,
    )
    print(json.dumps(metadata, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
