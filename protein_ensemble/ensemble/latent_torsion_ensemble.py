"""First learned PEG 1.0 sequence/context-to-torsion ensemble model.

This is intentionally a small conditional latent-variable model, not diffusion and
not a single-structure predictor.  A sequence/context prior predicts a categorical
latent basin distribution.  During training an observed torsion encoder supplies a
posterior; a circular decoder learns torsion means and concentrations.  At inference
we sample several latent basins and several torsion paths per basin.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from pathlib import Path
from typing import Any

import numpy as np


AA_ALPHABET = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_ID = {aa: index + 2 for index, aa in enumerate(AA_ALPHABET)}
PAD_ID, UNK_ID = 0, 1
DEFAULT_CORPUS_DIR = Path("data/peg_coordinate_training_corpus")
DEFAULT_OUT_DIR = Path("data/peg_latent_torsion_generator")
DEFAULT_MODEL_PATH = DEFAULT_OUT_DIR / "latent_basin_model.pt"


def require_torch() -> tuple[Any, Any, Any]:
    try:
        import torch
        from torch import nn
        from torch.utils.data import DataLoader
    except Exception as exc:  # pragma: no cover - environment dependent.
        raise RuntimeError("PEG latent torsion generation requires PyTorch. Install psibelius[neural].") from exc
    return torch, nn, DataLoader


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists() or path.stat().st_size == 0:
        return []
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def clean_sequence(value: object) -> str:
    return "".join(char if char in AA_TO_ID else "X" for char in str(value or "").upper() if char.isalpha())


def encode_sequence(sequence: str, max_len: int) -> np.ndarray:
    values = [AA_TO_ID.get(aa, UNK_ID) for aa in clean_sequence(sequence)[:max_len]]
    return np.asarray(values, dtype=np.int64)


def parse_vector(text: object, expected: int) -> np.ndarray:
    values: list[float] = []
    for value in str(text or "").replace(",", " ").split():
        try:
            values.append(float(value))
        except ValueError:
            values.append(0.0)
    values = values[:expected] + [0.0] * max(0, expected - len(values))
    return np.asarray(values, dtype=np.float32)


def context_vector_from_preset(preset: Any, sequence: str) -> np.ndarray:
    """Map an inference preset to the coordinate-corpus context convention."""

    metals = tuple(getattr(preset, "metals", ()) or ())
    ligands = tuple(getattr(preset, "ligands", ()) or ())
    partner = str(getattr(preset, "partner_chain_assumption", "") or "").lower()
    crowding = str(getattr(preset, "crowding", "") or "").lower()
    redox = str(getattr(preset, "redox_state", "") or "").lower()
    return np.asarray(
        [
            min(1.0, len(ligands) / 4.0),
            min(1.0, len(metals) / 3.0),
            0.0,  # water networks are not known from a sequence-only query.
            1.0 if partner not in {"", "none"} else 0.0,
            0.75 if partner not in {"", "none"} else 0.0,
            0.0,
            1.0 if partner not in {"", "none"} else 0.0,
            1.0 if partner not in {"", "none"} or crowding in {"high", "protein_rich"} or "oxid" in redox else 0.0,
        ],
        dtype=np.float32,
    )


class TorsionCorpusDataset:
    def __init__(self, rows: list[dict[str, str]], max_len: int, context_size: int):
        self.rows = rows
        self.max_len = max_len
        self.context_size = context_size

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.rows[index]
        sequence = clean_sequence(row.get("sequence", ""))
        with np.load(Path(row["geometry_npz"]), allow_pickle=False) as data:
            sincos = np.asarray(data["torsion_sincos"], dtype=np.float32)
            mask = np.asarray(data["torsion_mask"], dtype=np.float32)
        length = min(len(sequence), sincos.shape[0])
        # Deterministic windows prevent long proteins dominating fixed-size batches.
        if length > self.max_len:
            span = length - self.max_len + 1
            start = (index * 7919) % span
            length = self.max_len
        else:
            start = 0
        return {
            "row": row,
            "aa": encode_sequence(sequence[start : start + length], self.max_len),
            "sincos": sincos[start : start + length].reshape(length, 6),
            "torsion_mask": mask[start : start + length],
            "context": parse_vector(row.get("context_vector"), self.context_size),
        }


def make_collate(torch: Any, max_len: int, context_size: int):
    def collate(records: list[dict[str, Any]]) -> dict[str, Any]:
        batch = len(records)
        aa = torch.full((batch, max_len), PAD_ID, dtype=torch.long)
        torsions = torch.zeros((batch, max_len, 6), dtype=torch.float32)
        torsion_mask = torch.zeros((batch, max_len, 3), dtype=torch.float32)
        mask = torch.zeros((batch, max_len), dtype=torch.float32)
        context = torch.zeros((batch, context_size), dtype=torch.float32)
        rows = []
        for index, record in enumerate(records):
            length = len(record["aa"])
            aa[index, :length] = torch.from_numpy(record["aa"])
            torsions[index, :length] = torch.from_numpy(record["sincos"])
            torsion_mask[index, :length] = torch.from_numpy(record["torsion_mask"])
            mask[index, :length] = 1.0
            context[index] = torch.from_numpy(record["context"])
            rows.append(record["row"])
        return {"aa": aa, "torsions": torsions, "torsion_mask": torsion_mask, "mask": mask, "context": context, "rows": rows}

    return collate


def build_model_class(torch: Any, nn: Any):
    class LatentTorsionEnsembleModel(nn.Module):
        def __init__(self, *, max_len: int, context_size: int, d_model: int, n_heads: int, n_layers: int, latent_count: int, dropout: float):
            super().__init__()
            self.max_len = max_len
            self.latent_count = latent_count
            self.aa_embed = nn.Embedding(len(AA_TO_ID) + 2, d_model, padding_idx=PAD_ID)
            self.pos_embed = nn.Embedding(max_len, d_model)
            self.context_proj = nn.Linear(context_size, d_model)
            layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 4, dropout=dropout, batch_first=True, activation="gelu")
            self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)
            self.prior_head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, latent_count))
            self.observed_proj = nn.Sequential(nn.Linear(6, d_model), nn.GELU(), nn.Linear(d_model, d_model))
            self.posterior_head = nn.Sequential(nn.LayerNorm(d_model * 2), nn.Linear(d_model * 2, latent_count))
            self.latent_embed = nn.Embedding(latent_count, d_model)
            self.decoder = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, 9))

        def encode(self, aa: Any, mask: Any, context: Any) -> tuple[Any, Any]:
            batch, length = aa.shape
            positions = torch.arange(length, device=aa.device).unsqueeze(0).expand(batch, length)
            x = self.aa_embed(aa) + self.pos_embed(positions) + self.context_proj(context).unsqueeze(1)
            encoded = self.encoder(x, src_key_padding_mask=mask <= 0)
            pooled = (encoded * mask.unsqueeze(-1)).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0).unsqueeze(-1)
            return encoded, pooled

        def forward(self, aa: Any, mask: Any, context: Any, observed_torsions: Any | None = None, sample_latent: Any | None = None) -> dict[str, Any]:
            encoded, pooled = self.encode(aa, mask, context)
            prior_logits = self.prior_head(pooled)
            posterior_logits = None
            if observed_torsions is not None:
                observed = self.observed_proj(observed_torsions)
                observed_pooled = (observed * mask.unsqueeze(-1)).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0).unsqueeze(-1)
                posterior_logits = self.posterior_head(torch.cat((pooled, observed_pooled), dim=-1))
            latent_probs = torch.softmax(posterior_logits if posterior_logits is not None else prior_logits, dim=-1)
            if sample_latent is None:
                latent = latent_probs @ self.latent_embed.weight
            else:
                latent = self.latent_embed(sample_latent)
            decoded = self.decoder(encoded + latent.unsqueeze(1))
            raw = decoded[..., :6].reshape(*decoded.shape[:2], 3, 2)
            means = raw / raw.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            concentration = torch.nn.functional.softplus(decoded[..., 6:]) + 0.15
            return {"means": means, "concentration": concentration, "prior_logits": prior_logits, "posterior_logits": posterior_logits}

    return LatentTorsionEnsembleModel


def _move(batch: dict[str, Any], device: str) -> dict[str, Any]:
    return {key: value if key == "rows" else value.to(device) if hasattr(value, "to") else value for key, value in batch.items()}


def loss_function(torch: Any, output: dict[str, Any], batch: dict[str, Any], kl_weight: float) -> tuple[Any, dict[str, float]]:
    target = batch["torsions"].reshape(*batch["torsions"].shape[:2], 3, 2)
    target = target / target.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    cosine = (output["means"] * target).sum(dim=-1)
    mask = batch["torsion_mask"] * batch["mask"].unsqueeze(-1)
    reconstruction = ((1.0 - cosine) * mask).sum() / mask.sum().clamp_min(1.0)
    posterior = torch.softmax(output["posterior_logits"], dim=-1)
    prior_log = torch.log_softmax(output["prior_logits"], dim=-1)
    kl = (posterior * (torch.log(posterior.clamp_min(1e-8)) - prior_log)).sum(dim=-1).mean()
    # A weak concentration penalty stops the model assigning infinite confidence.
    confidence = output["concentration"].mean()
    total = reconstruction + kl_weight * kl + 0.002 * confidence
    return total, {"loss": float(total.detach().cpu()), "circular_reconstruction": float(reconstruction.detach().cpu()), "latent_kl": float(kl.detach().cpu())}


def train_latent_torsion_model(*, corpus_csv: Path, out_dir: Path, epochs: int = 20, batch_size: int = 32, max_len: int = 256, d_model: int = 160, n_heads: int = 4, n_layers: int = 4, latent_count: int = 12, dropout: float = 0.10, learning_rate: float = 2e-4, device: str = "auto", seed: int = 17) -> dict[str, object]:
    torch, nn, DataLoader = require_torch()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA was requested but this PyTorch build cannot see a GPU. "
            "Install an NVIDIA-enabled PyTorch wheel, then verify torch.cuda.is_available() is True."
        )
    chosen_device = "cuda" if device == "auto" and torch.cuda.is_available() else "cpu" if device == "auto" else device
    rows = [row for row in read_csv(corpus_csv) if row.get("split") == "train" and Path(row.get("geometry_npz", "")).exists()]
    val_rows = [row for row in read_csv(corpus_csv) if row.get("split") == "val" and Path(row.get("geometry_npz", "")).exists()]
    if not rows:
        raise RuntimeError(f"No usable training rows in {corpus_csv}")
    context_size = len(parse_vector(rows[0].get("context_vector"), 8))
    model = build_model_class(torch, nn)(max_len=max_len, context_size=context_size, d_model=d_model, n_heads=n_heads, n_layers=n_layers, latent_count=latent_count, dropout=dropout).to(chosen_device)
    collate = make_collate(torch, max_len, context_size)
    train_loader = DataLoader(TorsionCorpusDataset(rows, max_len, context_size), batch_size=batch_size, shuffle=True, collate_fn=collate)
    val_loader = DataLoader(TorsionCorpusDataset(val_rows or rows[: min(len(rows), batch_size)], max_len, context_size), batch_size=batch_size, shuffle=False, collate_fn=collate)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    history: list[dict[str, object]] = []
    best_loss, best_state = float("inf"), None
    for epoch in range(1, epochs + 1):
        for stage, loader in (("train", train_loader), ("val", val_loader)):
            model.train(stage == "train")
            total = {"loss": 0.0, "circular_reconstruction": 0.0, "latent_kl": 0.0}
            count = 0
            for batch in loader:
                batch = _move(batch, chosen_device)
                with torch.set_grad_enabled(stage == "train"):
                    output = model(batch["aa"], batch["mask"], batch["context"], batch["torsions"])
                    loss, metrics = loss_function(torch, output, batch, kl_weight=min(0.15, epoch / 10.0 * 0.15))
                    if stage == "train":
                        optimizer.zero_grad(set_to_none=True)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        optimizer.step()
                for key, value in metrics.items():
                    total[key] += value
                count += 1
            history.append({"epoch": epoch, "stage": stage, **{key: value / max(count, 1) for key, value in total.items()}})
            if stage == "val" and total["loss"] / max(count, 1) < best_loss:
                best_loss = total["loss"] / max(count, 1)
                best_state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = {"model_state_dict": model.state_dict(), "config": {"max_len": max_len, "context_size": context_size, "d_model": d_model, "n_heads": n_heads, "n_layers": n_layers, "latent_count": latent_count, "dropout": dropout}, "aa_to_id": AA_TO_ID, "history": history}
    torch.save(checkpoint, out_dir / "latent_basin_model.pt")
    write_csv(out_dir / "latent_torsion_training_history.csv", history)
    metadata = {"device": chosen_device, "train_examples": len(rows), "val_examples": len(val_rows), "best_val_loss": best_loss, "model": str(out_dir / "latent_basin_model.pt"), "note": "Circular torsion reconstruction plus categorical latent basin prior; observed-state support, not thermodynamic occupancy."}
    (out_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return metadata


def load_latent_model(model_path: Path, device: str = "auto") -> tuple[Any, dict[str, Any], str]:
    torch, nn, _ = require_torch()
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA was requested but this PyTorch build cannot see a GPU. "
            "Install an NVIDIA-enabled PyTorch wheel, then verify torch.cuda.is_available() is True."
        )
    selected = "cuda" if device == "auto" and torch.cuda.is_available() else "cpu" if device == "auto" else device
    checkpoint = torch.load(model_path, map_location=selected, weights_only=False)
    model = build_model_class(torch, nn)(**checkpoint["config"]).to(selected)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, checkpoint["config"], selected


def sample_latent_torsion_ensemble(*, model_path: Path, sequence: str, context: np.ndarray, num_candidates: int, device: str = "auto", seed: int = 17) -> list[dict[str, object]]:
    torch, _nn, _loader = require_torch()
    model, config, selected = load_latent_model(model_path, device)
    sequence = clean_sequence(sequence)
    if len(sequence) > int(config["max_len"]):
        raise ValueError(f"Learned PEG 1.0 model currently supports sequences up to {config['max_len']} residues; chunk before sampling longer queries.")
    aa = torch.from_numpy(encode_sequence(sequence, int(config["max_len"]))).unsqueeze(0).to(selected)
    padded = torch.full((1, int(config["max_len"])), PAD_ID, dtype=torch.long, device=selected)
    padded[:, : aa.shape[1]] = aa
    mask = torch.zeros((1, int(config["max_len"])), dtype=torch.float32, device=selected)
    mask[:, : aa.shape[1]] = 1.0
    context_tensor = torch.from_numpy(np.asarray(context, dtype=np.float32)[: int(config["context_size"])]).unsqueeze(0).to(selected)
    if context_tensor.shape[1] < int(config["context_size"]):
        context_tensor = torch.nn.functional.pad(context_tensor, (0, int(config["context_size"]) - context_tensor.shape[1]))
    with torch.no_grad():
        base = model(padded, mask, context_tensor)
        probabilities = torch.softmax(base["prior_logits"], dim=-1)[0].detach().cpu().numpy()
    rng = np.random.default_rng(seed)
    order = np.argsort(-probabilities)
    samples: list[dict[str, object]] = []
    for rank in range(num_candidates):
        latent_id = int(order[rank % len(order)])
        latent = torch.tensor([latent_id], device=selected)
        with torch.no_grad():
            output = model(padded, mask, context_tensor, sample_latent=latent)
        mean = output["means"][0, : len(sequence)].detach().cpu().numpy()
        concentration = output["concentration"][0, : len(sequence)].detach().cpu().numpy()
        angles = np.full((len(sequence), 3), np.nan, dtype=np.float32)
        for residue in range(len(sequence)):
            for torsion in range(3):
                mu = math.atan2(float(mean[residue, torsion, 0]), float(mean[residue, torsion, 1]))
                kappa = min(100.0, float(concentration[residue, torsion]))
                angles[residue, torsion] = rng.vonmises(mu, kappa)
        if len(sequence):
            angles[0, 0] = np.nan
            angles[-1, 1:] = np.nan
        torsion_mask = ~np.isnan(angles)
        samples.append({"latent_basin_id": f"z{latent_id:02d}", "latent_probability": float(probabilities[latent_id]), "torsion_angles": angles, "torsion_mask": torsion_mask, "uncertainty": float(1.0 - probabilities[latent_id]), "rank": rank + 1})
    return samples


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train or sample PEG's latent sequence/context-to-torsion ensemble generator.")
    parser.add_argument("--corpus-csv", type=Path, default=DEFAULT_CORPUS_DIR / "torsion_training_examples.csv")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-len", type=int, default=256)
    parser.add_argument("--d-model", type=int, default=160)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--n-layers", type=int, default=4)
    parser.add_argument("--latent-count", type=int, default=12)
    parser.add_argument("--dropout", type=float, default=0.10)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.train:
        raise SystemExit("Pass --train to train a latent torsion ensemble model.")
    metadata = train_latent_torsion_model(corpus_csv=args.corpus_csv, out_dir=args.out_dir, epochs=args.epochs, batch_size=args.batch_size, max_len=args.max_len, d_model=args.d_model, n_heads=args.n_heads, n_layers=args.n_layers, latent_count=args.latent_count, dropout=args.dropout, learning_rate=args.learning_rate, device=args.device)
    print(json.dumps(metadata, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
