from __future__ import annotations

from dataclasses import dataclass

import numpy as np


ATOM_NAMES = ("N", "CA", "C", "O")
TORSION_NAMES = ("phi", "psi", "omega")
N_IDX, CA_IDX, C_IDX, O_IDX = range(4)


@dataclass(frozen=True)
class GraphEdges:
    edge_index: np.ndarray
    edge_kind: np.ndarray
    edge_distance: np.ndarray


def _normalize(vectors: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return vectors / np.maximum(norms, eps)


def dihedral(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> np.ndarray:
    """Return signed dihedral angles in radians for points with trailing xyz dims."""

    p0 = np.asarray(p0, dtype=np.float64)
    p1 = np.asarray(p1, dtype=np.float64)
    p2 = np.asarray(p2, dtype=np.float64)
    p3 = np.asarray(p3, dtype=np.float64)

    b0 = -(p1 - p0)
    b1 = p2 - p1
    b2 = p3 - p2

    b1 = _normalize(b1)
    v = b0 - np.sum(b0 * b1, axis=-1, keepdims=True) * b1
    w = b2 - np.sum(b2 * b1, axis=-1, keepdims=True) * b1

    x = np.sum(v * w, axis=-1)
    y = np.sum(np.cross(b1, v) * w, axis=-1)
    return np.arctan2(y, x)


def compute_backbone_torsions(coords: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute phi, psi, and omega from backbone coordinates.

    Args:
        coords: Array with shape ``(L, 4, 3)`` in atom order ``N, CA, C, O``.

    Returns:
        ``(angles, sincos, mask)`` where angles has shape ``(L, 3)``, sincos has
        shape ``(L, 3, 2)``, and mask marks valid torsions.
    """

    coords = np.asarray(coords, dtype=np.float32)
    if coords.ndim != 3 or coords.shape[1:] != (4, 3):
        raise ValueError(f"Expected coords with shape (L, 4, 3), got {coords.shape}")

    length = coords.shape[0]
    angles = np.full((length, 3), np.nan, dtype=np.float32)
    mask = np.zeros((length, 3), dtype=bool)

    if length > 1:
        angles[1:, 0] = dihedral(
            coords[:-1, C_IDX],
            coords[1:, N_IDX],
            coords[1:, CA_IDX],
            coords[1:, C_IDX],
        ).astype(np.float32)
        mask[1:, 0] = True

        angles[:-1, 1] = dihedral(
            coords[:-1, N_IDX],
            coords[:-1, CA_IDX],
            coords[:-1, C_IDX],
            coords[1:, N_IDX],
        ).astype(np.float32)
        mask[:-1, 1] = True

        angles[:-1, 2] = dihedral(
            coords[:-1, CA_IDX],
            coords[:-1, C_IDX],
            coords[1:, N_IDX],
            coords[1:, CA_IDX],
        ).astype(np.float32)
        mask[:-1, 2] = True

    sincos = np.zeros((length, 3, 2), dtype=np.float32)
    sincos[..., 0] = np.where(mask, np.sin(angles), 0.0)
    sincos[..., 1] = np.where(mask, np.cos(angles), 0.0)
    return angles, sincos, mask


def compute_residue_frames(coords: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Build CA-centered residue frames from N, CA, and C atoms.

    The returned frame stores basis vectors as rows: x points from CA to C, y is
    the N direction after removing its x component, and z is x cross y.
    """

    coords = np.asarray(coords, dtype=np.float32)
    if coords.ndim != 3 or coords.shape[1:] != (4, 3):
        raise ValueError(f"Expected coords with shape (L, 4, 3), got {coords.shape}")

    origin = coords[:, CA_IDX]
    x_axis = _normalize(coords[:, C_IDX] - origin)
    n_vec = coords[:, N_IDX] - origin
    y_axis = n_vec - np.sum(n_vec * x_axis, axis=-1, keepdims=True) * x_axis
    y_axis = _normalize(y_axis)
    z_axis = _normalize(np.cross(x_axis, y_axis))
    frames = np.stack([x_axis, y_axis, z_axis], axis=1).astype(np.float32)
    return frames, origin.astype(np.float32)


def build_backbone_graph(coords: np.ndarray, k_neighbors: int = 16) -> GraphEdges:
    """Build directed sequential and CA k-nearest-neighbor graph edges."""

    coords = np.asarray(coords, dtype=np.float32)
    if coords.ndim != 3 or coords.shape[1:] != (4, 3):
        raise ValueError(f"Expected coords with shape (L, 4, 3), got {coords.shape}")
    if k_neighbors < 0:
        raise ValueError("k_neighbors must be non-negative")

    ca = coords[:, CA_IDX]
    length = ca.shape[0]
    edges: dict[tuple[int, int], int] = {}

    for i in range(max(length - 1, 0)):
        edges[(i, i + 1)] = edges.get((i, i + 1), 0) | 1
        edges[(i + 1, i)] = edges.get((i + 1, i), 0) | 1

    if length > 1 and k_neighbors > 0:
        k_eff = min(k_neighbors, length - 1)
        deltas = ca[:, None, :] - ca[None, :, :]
        distances = np.linalg.norm(deltas, axis=-1)
        np.fill_diagonal(distances, np.inf)
        nearest = np.argpartition(distances, kth=k_eff - 1, axis=1)[:, :k_eff]

        for i in range(length):
            ordered = nearest[i][np.argsort(distances[i, nearest[i]])]
            for j in ordered:
                pair = (int(i), int(j))
                edges[pair] = edges.get(pair, 0) | 2

    if not edges:
        return GraphEdges(
            edge_index=np.zeros((2, 0), dtype=np.int64),
            edge_kind=np.zeros((0,), dtype=np.uint8),
            edge_distance=np.zeros((0,), dtype=np.float32),
        )

    ordered_edges = sorted(edges)
    edge_index = np.asarray(ordered_edges, dtype=np.int64).T
    edge_kind = np.asarray([edges[pair] for pair in ordered_edges], dtype=np.uint8)
    edge_distance = np.asarray(
        [np.linalg.norm(ca[src] - ca[dst]) for src, dst in ordered_edges],
        dtype=np.float32,
    )
    return GraphEdges(edge_index=edge_index, edge_kind=edge_kind, edge_distance=edge_distance)

