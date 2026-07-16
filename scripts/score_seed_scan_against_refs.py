from __future__ import annotations

import argparse
import csv
import json
import math
import re
from pathlib import Path

import numpy as np


def parse_ca(path: Path) -> np.ndarray:
    coords: list[list[float]] = []
    with path.open("r", encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            if not line.startswith(("ATOM  ", "HETATM")):
                continue
            if line[12:16].strip() != "CA":
                continue
            try:
                coords.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
            except ValueError:
                continue
    return np.asarray(coords, dtype=float)


def kabsch_rmsd(a: np.ndarray, b: np.ndarray) -> float:
    n = min(len(a), len(b))
    if n < 3:
        return math.nan
    aa = a[:n] - a[:n].mean(axis=0)
    bb = b[:n] - b[:n].mean(axis=0)
    covariance = aa.T @ bb
    v, _s, wt = np.linalg.svd(covariance)
    correction = np.eye(3)
    correction[2, 2] = np.sign(np.linalg.det(v @ wt))
    rotation = v @ correction @ wt
    aligned = aa @ rotation
    return float(np.sqrt(np.mean(np.sum((aligned - bb) ** 2, axis=1))))


def seed_from_path(path: Path) -> str:
    for part in path.parts:
        match = re.search(r"seed[_-](\d+)", part)
        if match:
            return match.group(1)
    match = re.search(r"seed[_-](\d+)", path.name)
    return match.group(1) if match else ""


def score_json_for_pdb(path: Path) -> dict[str, str]:
    candidates = list(path.parent.glob(path.stem.replace("_unrelaxed_", "_scores_") + "*.json"))
    if not candidates:
        candidates = list(path.parent.glob("*scores*.json"))
    if not candidates:
        return {"plddt": "", "ptm": ""}
    try:
        payload = json.loads(candidates[0].read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {"plddt": "", "ptm": ""}
    plddt = payload.get("plddt", "")
    if isinstance(plddt, list) and plddt:
        plddt = sum(float(x) for x in plddt) / len(plddt)
    return {
        "plddt": f"{float(plddt):.3f}" if plddt != "" else "",
        "ptm": f"{float(payload.get('ptm', '')):.3f}" if payload.get("ptm", "") != "" else "",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Score seed-scan PDBs against two reference folds using CA RMSD.")
    parser.add_argument("--pred-root", type=Path, required=True)
    parser.add_argument("--ref-a", type=Path, required=True)
    parser.add_argument("--ref-b", type=Path, required=True)
    parser.add_argument("--ref-a-label", default="fold_a")
    parser.add_argument("--ref-b-label", default="fold_b")
    parser.add_argument("--out-csv", type=Path, required=True)
    args = parser.parse_args()

    ref_a = parse_ca(args.ref_a)
    ref_b = parse_ca(args.ref_b)
    rows: list[dict[str, str]] = []
    for pdb in sorted(args.pred_root.rglob("*.pdb")):
        pred = parse_ca(pdb)
        rmsd_a = kabsch_rmsd(pred, ref_a)
        rmsd_b = kabsch_rmsd(pred, ref_b)
        if math.isnan(rmsd_a) and math.isnan(rmsd_b):
            nearest = "unscored"
            delta = ""
        elif math.isnan(rmsd_b) or rmsd_a <= rmsd_b:
            nearest = args.ref_a_label
            delta = f"{(rmsd_b - rmsd_a):.3f}" if not math.isnan(rmsd_b) else ""
        else:
            nearest = args.ref_b_label
            delta = f"{(rmsd_a - rmsd_b):.3f}" if not math.isnan(rmsd_a) else ""
        scores = score_json_for_pdb(pdb)
        rows.append(
            {
                "prediction": str(pdb),
                "seed": seed_from_path(pdb),
                "pred_ca_count": str(len(pred)),
                "ref_a": args.ref_a_label,
                "ref_a_ca_count": str(len(ref_a)),
                "ref_a_rmsd": f"{rmsd_a:.3f}" if not math.isnan(rmsd_a) else "",
                "ref_b": args.ref_b_label,
                "ref_b_ca_count": str(len(ref_b)),
                "ref_b_rmsd": f"{rmsd_b:.3f}" if not math.isnan(rmsd_b) else "",
                "nearest_ref": nearest,
                "nearest_margin_rmsd": delta,
                **scores,
            }
        )

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "prediction",
        "seed",
        "pred_ca_count",
        "ref_a",
        "ref_a_ca_count",
        "ref_a_rmsd",
        "ref_b",
        "ref_b_ca_count",
        "ref_b_rmsd",
        "nearest_ref",
        "nearest_margin_rmsd",
        "plddt",
        "ptm",
    ]
    with args.out_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows to {args.out_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
