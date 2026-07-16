# Reproducibility Guide

This workspace currently contains two projects:

- **Psibelius**: the geometry-first protein ensemble generator and analysis stack.
- **Proteus**: the `.prba` protein ensemble browser and ribbon/state visualization layer.

The goal is to keep both projects reproducible from source while avoiding large local data,
PDB archives, notebooks, model checkpoints, and generated scratch outputs in git.

## Clean Install

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e .[dev]
```

Conda equivalent:

```powershell
conda env create -f environment.yml
conda activate psibelius
```

## Core Smoke Tests

```powershell
python -m pytest tests\test_proteus.py
python -m compileall protein_ensemble scripts
```

For Proteus UI:

```powershell
cd proteus_ui
npm ci
npm run test:smoke
```

## Data Policy

Keep these out of git:

- `data/mmcif/`
- full PDB archives
- UniRef/JackHMMER databases
- CF-random / ColabFold installs and weights
- model checkpoints
- ad hoc notebooks and screenshots

Small, curated examples can be committed when they are required for a deterministic smoke test.
The staging script currently includes Proteus `.prba` examples and the small Proteus physical
assembly example outputs.

## Rebuild Order From Scratch

Near-term deterministic build order:

1. Install Python dependencies.
2. Run unit tests.
3. Build Proteus physical assemblies from existing small `.prba` examples:

   ```powershell
   python scripts\build_physical_shard_assemblies.py `
     --out-dir data\proteus\physical_shard_assembly `
     --assemblies-per-protein 6
   ```

4. Build Proteus ribbon/DSSP-compatible annotations:

   ```powershell
   python scripts\build_proteus_ribbon_annotations.py `
     --assembly-dir data\proteus\physical_shard_assembly
   ```

5. Regenerate `.prba` examples:

   ```powershell
   python scripts\build_proteus_prba_examples.py `
     --branch-dir data\peg_ensemble_branch_generation `
     --predictor-dir data\peg_sequence_shard_state_predictor_residue_exact `
     --out-dir data\proteus\prba_examples `
     --geometry-atlas-dir data\proteus\proteus_geometry_atlas `
     --contact-atlas-dir data\proteus\proteus_geometry_contact_atlas `
     --assembly-dir data\proteus\physical_shard_assembly
   ```

Some upstream Psibelius artifacts are still research outputs rather than fully bootstrapped
fixtures. The next reproducibility step is to add tiny fixture datasets for each stage so every
command can be run on a clean machine without the full PDB or private scratch data.

## Repo Staging

Generate clean repo directories:

```powershell
python scripts\stage_repos.py --out-dir repo_staging
```

This writes:

- `repo_staging\psibelius`
- `repo_staging\proteus`

Inspect those directories before committing or pushing to GitHub.
