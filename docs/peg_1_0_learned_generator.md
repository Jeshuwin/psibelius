# PEG 1.0 Learned Sequence-to-Ensemble Generator

PEG 1.0 replaces the hand-authored A-E torsion templates with a conditional
latent torsion model when a trained checkpoint is available. The model predicts
`P(z | sequence, context)` and a circular distribution for phi, psi, and omega
at every residue. Sampling several `z` values produces an ensemble before the
existing ideal-backbone reconstruction and steric refinement stages.

This is an experimental-state model. A PDB collection supplies observed-state
support, not an equilibrium population. Reported latent probabilities must not
be interpreted as thermodynamic occupancies until calibrated with appropriate
population measurements such as NMR data.

## 1. Prepare experimental worker shards

```bash
python scripts/prepare_coordinate_corpus_shards.py \
  --index data/pdb/index/pdb_metadata_index.csv \
  --out-dir data/peg_coordinate_build_plan \
  --target 10000 --shard-size 250 --max-resolution 2.5
```

Run the generated `run_coordinate_corpus_shards.sh` with a job scheduler or a
bounded worker pool. Each shard uses the existing PDBe/SIFTS and biological
assembly extraction worker. Do not run all shards from a laptop shell at once.

## 2. Compile coordinate supervision

```bash
sources=()
for source in data/peg_coordinate_source_shards/*; do
  sources+=(--source-dir "$source")
done
python scripts/build_coordinate_ensemble_corpus.py \
  --out-dir data/peg_coordinate_training_corpus "${sources[@]}"
```

The compiler writes `coordinate_training_corpus.csv`, same-sequence state
groups, family-disjoint split assignments, and an empirical basin catalog.

## 3. Train the latent torsion model

```bash
python scripts/train_latent_torsion_ensemble.py --train \
  --corpus-csv data/peg_coordinate_training_corpus/torsion_training_examples.csv \
  --out-dir data/peg_latent_torsion_generator \
  --epochs 40 --batch-size 32 --device cuda
```

## 4. Generate an ensemble

```bash
python scripts/run_peg_inference.py \
  --fasta query.fasta \
  --context-preset extracellular \
  --generator-mode latent \
  --latent-torsion-model data/peg_latent_torsion_generator/latent_basin_model.pt \
  --num-candidates 10 \
  --out-dir data/peg_runs/query_001
```

`ranked_ensemble.csv` contains only accepted structures. `basin_candidates.csv`
and `accepted_vs_rejected.csv` preserve all sampled latent candidates and their
validation status for diagnosis.
