"""Generate data-backed figures for the shard calculus manuscript."""

from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from protein_ensemble.chunking.registry import ramachandran_basin
from protein_ensemble.preprocessing.geometry import CA_IDX, compute_backbone_torsions
from protein_ensemble.preprocessing.structure import extract_backbone_chain


COLORS = {
    "alpha_right": "#e05a47",
    "beta_extended": "#3269a8",
    "alpha_left": "#b779c6",
    "turn_bridge": "#d99432",
    "gly_flexible": "#4b9b74",
    "loop_or_boundary": "#8b96a5",
    "unknown": "#c7cbd1",
}


def csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def save(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.05)
    fig.savefig(path.with_suffix(".png"), bbox_inches="tight", pad_inches=0.05, dpi=220)
    plt.close(fig)


def pipeline_figure(path: Path) -> None:
    fig, ax = plt.subplots(figsize=(11.5, 3.2))
    ax.set_xlim(0, 10.8)
    ax.set_ylim(0, 3.2)
    ax.axis("off")
    boxes = [
        (0.25, "Amino-acid sequence", "context-aware input", "#163f67"),
        (2.35, "Local geometry", "phi/psi + local frames", "#8f3f3f"),
        (4.45, "Shard sentence", "tokens + contact graph", "#5b4b91"),
        (6.55, "State ensemble", "basins, bridges, branches", "#2f7359"),
        (8.65, "Learning layer", "retrieval, language, generation", "#a56724"),
    ]
    for left, title, subtitle, color in boxes:
        patch = FancyBboxPatch((left, 1.25), 1.7, 0.78, boxstyle="round,pad=0.07,rounding_size=0.08", facecolor=color, edgecolor="#16222f", linewidth=1.0)
        ax.add_patch(patch)
        ax.text(left + 0.85, 1.72, title, ha="center", va="center", color="white", fontsize=10, weight="bold")
        ax.text(left + 0.85, 1.43, subtitle, ha="center", va="center", color="#ecf2f6", fontsize=7.5)
    for left, _, _, _ in boxes[:-1]:
        ax.add_patch(FancyArrowPatch((left + 1.72, 1.64), (left + 2.05, 1.64), arrowstyle="-|>", mutation_scale=15, linewidth=1.4, color="#43515f"))
    ax.text(5.4, 2.78, "A coordinate-derived representation for structural comparison and conformational ensembles", ha="center", fontsize=13, weight="bold", color="#192735")
    ax.text(5.4, 0.55, "Coordinates remain available throughout; shard vectors make local geometry, topology, and state occupancy separately comparable.", ha="center", fontsize=9, color="#43515f")
    save(fig, path)


def chain_labels(chain) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    angles, _, valid = compute_backbone_torsions(chain.coords)
    phi = np.degrees(angles[:, 0])
    psi = np.degrees(angles[:, 1])
    labels = []
    for index, aa in enumerate(chain.sequence):
        labels.append(ramachandran_basin(angles[index, 0], angles[index, 1], aa) if valid[index, 0] and valid[index, 1] else "unknown")
    return phi, psi, np.asarray(labels)


def structure_ramapath_figure(root: Path, path: Path) -> None:
    ref = extract_backbone_chain(root / "data/mmcif/bk/9bk5.cif.gz", "9BK5", "A")
    mobile = extract_backbone_chain(root / "data/mmcif/dk/7dkk.cif.gz", "7DKK", "C")
    fig = plt.figure(figsize=(11.5, 6.1))
    ax3a = fig.add_subplot(2, 3, 1, projection="3d")
    ax3b = fig.add_subplot(2, 3, 2, projection="3d")
    axrama = fig.add_subplot(2, 3, 3)
    axstrip = fig.add_subplot(2, 1, 2)
    for axis, chain, title in ((ax3a, ref, "9BK5 chain A"), (ax3b, mobile, "7DKK chain C")):
        _, _, labels = chain_labels(chain)
        ca = chain.coords[:, CA_IDX]
        axis.plot(ca[:, 0], ca[:, 1], ca[:, 2], color="#8090a0", linewidth=1.0, alpha=0.7)
        for label, color in COLORS.items():
            mask = labels == label
            if np.any(mask):
                axis.scatter(ca[mask, 0], ca[mask, 1], ca[mask, 2], s=15, c=color, label=label.replace("_", " "), depthshade=False)
        axis.set_title(title, fontsize=10, pad=2)
        axis.set_axis_off()
        axis.view_init(elev=20, azim=-62)
        axis.set_box_aspect(np.ptp(ca, axis=0))
    phi_a, psi_a, labels_a = chain_labels(ref)
    phi_b, psi_b, labels_b = chain_labels(mobile)
    for phi, psi, labels, marker, name in ((phi_a, psi_a, labels_a, "o", "9BK5"), (phi_b, psi_b, labels_b, "x", "7DKK")):
        valid = np.isfinite(phi) & np.isfinite(psi)
        for label, color in COLORS.items():
            mask = valid & (labels == label)
            if np.any(mask):
                axrama.scatter(phi[mask], psi[mask], s=22, marker=marker, color=color, alpha=0.75, edgecolors="none")
    axrama.axhline(0, color="#d6dbe0", linewidth=0.7)
    axrama.axvline(0, color="#d6dbe0", linewidth=0.7)
    axrama.set(xlim=(-180, 180), ylim=(-180, 180), xlabel="phi (degrees)", ylabel="psi (degrees)", title="Ramachandran paths")
    axrama.grid(alpha=0.18)
    legend = [plt.Line2D([], [], marker="o", linestyle="", color=color, label=label.replace("_", " ")) for label, color in COLORS.items() if label != "unknown"]
    axrama.legend(handles=legend, loc="lower left", fontsize=6.5, frameon=False, ncol=2)
    strip_rows = ((ref, labels_a, "9BK5 A"), (mobile, labels_b, "7DKK C"))
    for row_index, (chain, labels, name) in enumerate(strip_rows):
        for i, label in enumerate(labels):
            axstrip.add_patch(plt.Rectangle((i, 1 - row_index), 1, 0.72, color=COLORS[label], ec="white", lw=0.18))
        axstrip.text(-2, 1.34 - row_index, name, ha="right", va="center", fontsize=8, weight="bold")
    axstrip.set_xlim(0, max(len(ref.sequence), len(mobile.sequence)))
    axstrip.set_ylim(-0.2, 1.95)
    axstrip.set_yticks([])
    axstrip.set_xlabel("resolved residue order; colored by Ramachandran shard basin")
    axstrip.set_title("Local shard words retain geometry beyond secondary-structure order", loc="left", fontsize=10, pad=7)
    axstrip.spines[["top", "left", "right"]].set_visible(False)
    fig.suptitle("Observed coordinate example: related SSE order, distinct local geometry", fontsize=13, weight="bold", y=0.99)
    fig.tight_layout()
    save(fig, path)


def grammar_graph_figure(root: Path, path: Path) -> None:
    metrics = csv_rows(root / "data/peg_protein_language_atlas/shard_family_graph_metrics.csv")
    edges = csv_rows(root / "data/peg_protein_language_atlas/shard_family_graph.csv")
    recurrence = defaultdict(float)
    for row in metrics:
        recurrence[row["token"].split("-")[0]] += float(row["recurrence_frequency"])
    weights = defaultdict(float)
    for row in edges:
        left, right = row["source_token"].split("-")[0], row["target_token"].split("-")[0]
        if left != right:
            weights[tuple(sorted((left, right)))] += float(row["total_weight"])
    families = sorted(recurrence)
    angles = {family: 2 * math.pi * i / len(families) + math.pi / 2 for i, family in enumerate(families)}
    pos = {family: (math.cos(angles[family]), math.sin(angles[family])) for family in families}
    fig, ax = plt.subplots(figsize=(7.1, 7.1))
    top_edges = sorted(weights.items(), key=lambda item: item[1], reverse=True)[:55]
    max_weight = max(weight for _, weight in top_edges)
    for (left, right), weight in top_edges:
        x1, y1 = pos[left]
        x2, y2 = pos[right]
        ax.plot([x1, x2], [y1, y2], color="#7890aa", alpha=0.12 + 0.45 * weight / max_weight, linewidth=0.3 + 2.2 * weight / max_weight, zorder=1)
    max_recurrence = max(recurrence.values())
    for family in families:
        x, y = pos[family]
        size = 120 + 900 * math.sqrt(recurrence[family] / max_recurrence)
        ax.scatter(x, y, s=size, color="#315f8d", edgecolor="white", linewidth=1.0, zorder=2)
        ax.text(1.10 * x, 1.10 * y, family, ha="center", va="center", fontsize=7.5, weight="bold", color="#1d2c3c")
    ax.text(0, 0.04, "22 shard\nfamilies", ha="center", va="center", fontsize=16, weight="bold", color="#20374d")
    ax.text(0, -0.24, "edge width: observed\naggregate grammar support", ha="center", va="center", fontsize=7.5, color="#566574")
    fig.suptitle("Observed shard-family grammar graph", fontsize=13, weight="bold", y=0.985)
    ax.text(0.5, 0.015, "Nodes are sized by atlas recurrence; only the 55 strongest between-family relations are drawn.", transform=ax.transAxes, ha="center", fontsize=8, color="#566574")
    ax.axis("off")
    ax.set_aspect("equal")
    ax.set_xlim(-1.34, 1.34)
    ax.set_ylim(-1.34, 1.34)
    fig.subplots_adjust(top=0.93, bottom=0.05)
    save(fig, path)


def trajectory_figure(root: Path, path: Path) -> None:
    rows = csv_rows(root / "data/peg_ensemble_branch_generation/protein_state_slideshow.csv")
    groups: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        if row["protein"] == "XCL1":
            groups[row["example_id"]].append(row)
    example_id, states = sorted(groups.items(), key=lambda item: item[0])[0]
    states = sorted(states, key=lambda row: int(row["slide_index"]))[:6]
    fig, ax = plt.subplots(figsize=(10.8, 3.8))
    x = np.arange(1, len(states) + 1)
    p = np.asarray([float(row["state_probability"]) for row in states])
    role_color = {"dominant_state": "#2f7359", "alternate_state": "#8f5d2f", "bridge_state": "#7059a6"}
    for i, row in enumerate(states):
        color = role_color.get(row["trajectory_role"], "#537ca3")
        ax.scatter(x[i], p[i], s=450, color=color, edgecolor="white", linewidth=1.4, zorder=3)
        ax.text(x[i], p[i], str(i + 1), ha="center", va="center", color="white", fontsize=9, weight="bold", zorder=4)
        ax.text(x[i], p[i] + 0.018, f"{row['shard_sentence']}\n{row['state_class'].replace('_', ' ')}", ha="center", va="bottom", fontsize=7.5, color="#405265")
        if i + 1 < len(states):
            ax.add_patch(FancyArrowPatch((x[i] + 0.22, p[i]), (x[i + 1] - 0.22, p[i + 1]), arrowstyle="-|>", mutation_scale=14, linewidth=1.7, color="#8090a0"))
    ax.fill_between(x, 0, p, color="#dfe8ef", alpha=0.65, zorder=0)
    ax.set(xlim=(0.5, len(states) + 0.5), ylim=(0, max(p) + 0.16), xticks=x, xlabel="ranked modeled state", ylabel="modeled occupancy")
    ax.set_xticklabels([f"State {int(row['slide_index'])}" for row in states])
    ax.grid(axis="y", alpha=0.2)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("XCL1 modeled shard-state trajectory under one atlas context", loc="left", fontsize=13, weight="bold")
    ax.text(0.5, -0.30, "Illustrative model output, not an experimentally measured kinetic trajectory. Branch-state labels identify competing shard sentences for follow-up.", transform=ax.transAxes, ha="center", fontsize=8, color="#566574")
    save(fig, path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--out-dir", type=Path, default=Path("reports/shard_calculus_paper/figures"))
    args = parser.parse_args()
    root = args.root.resolve()
    output = args.out_dir if args.out_dir.is_absolute() else root / args.out_dir
    pipeline_figure(output / "figure_1_representation_pipeline.pdf")
    structure_ramapath_figure(root, output / "figure_2_ramapath_geometry.pdf")
    grammar_graph_figure(root, output / "figure_3_grammar_graph.pdf")
    trajectory_figure(root, output / "figure_4_state_trajectory.pdf")
    print(f"Wrote figures to {output}")


if __name__ == "__main__":
    main()
