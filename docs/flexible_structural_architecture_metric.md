# Flexible Structural Architecture Comparison

## Purpose

RMSD and TM-score evaluate coordinate superposition. They are indispensable,
but can understate a visually or functionally meaningful similarity when two
structures retain an ordered set of helices and strands while loops, relative
packing, or domain orientation differ. The prototype in
`protein_ensemble.benchmarks.architecture_similarity` reports that distinction
as an explicit profile rather than replacing coordinate alignment with a new
opaque score.

## Structural Architecture Concordance

The optional summary is:

```
SAC = 0.35 * SSE-order + 0.30 * contact-topology
    + 0.20 * backbone-torsion + 0.15 * flexible-local-geometry
```

- **SSE token order**: the H/E segment order only, ignoring segment length.
- **SSE architecture**: ordered helix/strand segments, with modest tolerance
  for segment-length differences. This is the existing `sse_order_similarity`.
- **Contact topology**: Jaccard similarity of aligned, nonlocal CA contacts.
- **Backbone torsion**: circular phi/psi agreement.
- **Ramapath shard profile**: direct agreement of the coarse local geometry
  shards (`alpha_right`, `beta_extended`, `turn_bridge`, `gly_flexible`, and
  `loop_or_boundary`) and of adjacent shard transitions. It is reported as an
  annotation, not hidden inside SAC.
- **Continuous shard profile**: phi/psi circular-kernel agreement plus a
  local-frame, local-scale-normalized CA-neighborhood comparison. It asks
  whether a shard has the same intrinsic backbone geometry even if it occurs at
  another global pose. Global scale is retained as a separate diagnostic rather
  than silently normalised away.
- **Residue-size diagnostic**: aligned amino-acid side-chain-volume difference
  and its correlation with CA residual. CA-only misalignment cannot be caused
  directly by side-chain size; this diagnostic only asks whether compositional
  differences may contribute indirectly through packing.
- **Flexible local geometry**: post-superposition CA agreement with a 2 A
  secondary-structure tolerance, 3 A loop tolerance, and 4 A glycine
  tolerance. This is deliberately bounded: mobility lowers a local penalty but
  cannot turn different global architectures into an equivalence.

SAC is a hypothesis-generating **profile summary**, not a validated replacement
for TM-score/RMSD, a homology measure, or an energy function. Always report all
four components alongside the conventional measurements.

## Initial motivating comparison

The repository already contains the coordinate files:

- `data/mmcif/bk/9bk5.cif.gz`: compare chain A only, the designed LNG binder.
- `data/mmcif/dk/7dkk.cif.gz`: compare chains A--D individually, which are
  independent crystal copies of the 89-residue SCUBA design.

Run from the Linux environment with `gemmi` and `numpy`:

```bash
python scripts/compare_structure_architecture.py \
  --reference data/mmcif/bk/9bk5.cif.gz --reference-id 9BK5 --reference-chain A \
  --mobile data/mmcif/dk/7dkk.cif.gz --mobile-id 7DKK --mobile-chains A,B,C,D \
  --out-dir data/structure_architecture_metric/9BK5_7DKK
```

On the currently deposited, backbone-complete coordinates, 9BK5 chain A
contains 78 residues (not the 121-residue design sequence) and aligns to 77
residues of each 7DKK copy. The first result separates the intuitive
observation cleanly: 9BK5-A vs 7DKK has SSE-order `0.67--0.80`, but contact
topology near `0.40`, flexible local geometry near `0.01`, and SAC
`0.47--0.50`. 7DKK crystal copies provide the positive internal control:
SAC `0.82--0.92`, CA RMSD `0.43--0.72 A`, and TM-like `0.96--0.98`.

That supports the narrower conclusion that the pair shares elements of
secondary-structure ordering while differing strongly in coordinate-faithful
local geometry and packing. It does **not** yet establish a new biological
fold-equivalence class.

## What makes this publishable

The next step is a preregistered benchmark, not tuning weights on this pair:

1. Same-design or crystal-copy controls.
2. Designs with similar SSE order but intentionally different contact topology.
3. Unrelated decoys matched for length and helix/strand content.
4. Known alternate-state and fold-switching pairs.
5. Expert or functional labels that state what "same architecture" means.

Assess calibration and discriminative performance of every component and keep
SAC as a transparent composite only if it adds reproducible information beyond
RMSD, TM-score, and existing Ramachandran/SSE metrics.
