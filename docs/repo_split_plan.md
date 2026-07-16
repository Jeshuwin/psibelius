# Psibelius / Proteus Repo Split Plan

## Target Repos

- `Jeshuwin/psibelius`
- `Jeshuwin/proteus`

## Psibelius Scope

Psibelius is the research and modeling stack:

- experimental corpus builders
- fold-switcher benchmarks
- context and perturbation layers
- chunk registry, coupling, propagation
- basin occupancy and fusion models
- shard grammar and sequence-to-shard-state predictors
- torsion-path sampling and physics filtering
- OpenMM planning utilities

Initial source layout:

```text
protein_ensemble/
  benchmarks/
  chemistry/
  chunking/
  corpus/
  ensemble/
  preprocessing/
  proteome/
  simulation/
scripts/
tests/
docs/
```

Excluded from the Psibelius repo:

- `protein_ensemble/proteus/`
- `proteus_ui/`
- Proteus viewer scripts
- full `data/`
- `external/`
- `pisces/`
- notebooks, screenshots, model weights, PDB/mmCIF archives

## Proteus Scope

Proteus is the ensemble browser and visualization layer:

- `.prba` schema and loader
- PyMOL overlay bridge
- shard/assembly/ribbon render payload builders
- Proteus UI
- small `.prba` examples
- small physical assembly/ribbon annotation fixtures

Initial source layout:

```text
protein_ensemble/
  __init__.py
  proteus/
proteus_ui/
scripts/
tests/
docs/proteus/
data/proteus/prba_examples/
data/proteus/physical_shard_assembly/
proteus_viewer_app.py
```

The first Proteus extraction intentionally keeps the Python import path
`protein_ensemble.proteus` to avoid a risky refactor. A later cleanup can rename this to a
top-level `proteus` package once tests and examples are stable.

## Shared Contract

Psibelius emits:

- `.prba`
- assembly/ribbon annotation tables
- shard-state and ensemble metadata

Proteus consumes:

- `.prba`
- optional mmCIF/PDB
- optional Proteus example tables

The boundary should remain file-based. Proteus should not import Psibelius modeling code.

## First Push Strategy

1. Run `python scripts\stage_repos.py --out-dir repo_staging`.
2. Inspect `repo_staging\psibelius` and `repo_staging\proteus`.
3. Clone the GitHub repos into a separate directory.
4. Copy staged files into each clone.
5. Commit with a reproducibility-first message.
6. Push after smoke tests pass inside each clone.

Do not push large archives or local scratch data.
