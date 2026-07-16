# Psibelius

Psibelius is a geometry-first protein ensemble generation research toolkit.

The project is intentionally not an AlphaFold clone. It focuses on:

- experimental structure preprocessing
- fold-switcher and metamorphic-protein benchmarks
- context-aware residue/environment features
- shard grammar and generator families
- basin occupancy and context attribution
- torsion-path ensemble generation
- physics filtering and validation

## Install

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e .[dev]
```

Conda:

```bash
conda env create -f environment.yml
conda activate psibelius
```

## Smoke Test

```bash
python -m pytest
python -m compileall protein_ensemble scripts
```

## Data

Large data is not committed. Keep PDB/mmCIF archives, UniRef databases, CF-random installs,
model checkpoints, and generated atlas outputs outside git unless they are tiny fixtures.

## Relationship To Proteus

Psibelius emits `.prba` and shard/assembly/ribbon artifacts. Proteus consumes those artifacts
for interactive ensemble visualization.
