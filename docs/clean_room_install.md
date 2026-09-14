# Clean-Room Installation

This guide separates the small source installation from large, versioned research
artifacts. A fresh machine can run Psibelius in one of two modes:

- **Runtime reproduction** downloads the frozen atlas and model bundles used by
  release `0.2.0`.
- **Atlas rebuild** downloads the pinned PISCES chain set and materializes mmCIF
  coordinates before rebuilding shards and grammar.

## Disk Plan

Put the repository and biological data on a drive with enough space. The frozen
runtime is under 1 GiB. A PISCES coordinate rebuild needs several GiB. UniRef90 is
about 30 GiB compressed and substantially larger when decompressed. A full local
ColabFold database is roughly 940 GiB and is not part of the default install.

Set a cache outside a small system drive when needed:

```bash
export PSIBELIUS_CACHE=/data/psibelius-cache
```

PowerShell:

```powershell
$env:PSIBELIUS_CACHE = "D:\psibelius-cache"
```

## Core Install

Linux, macOS, or WSL:

```bash
git clone https://github.com/Jeshuwin/psibelius.git
cd psibelius
bash install/bootstrap.sh dev
source .venv/bin/activate
```

Windows PowerShell:

```powershell
git clone https://github.com/Jeshuwin/psibelius.git
Set-Location psibelius
powershell -ExecutionPolicy Bypass -File .\install\bootstrap.ps1 -Profile dev
.\.venv\Scripts\Activate.ps1
```

No administrator rights are required when Python is already available.

## Frozen Runtime

```bash
python scripts/psibelius_assets.py fetch runtime
python scripts/psibelius_assets.py doctor --require-runtime
python scripts/psibelius_assets.py smoke-test
```

The downloader verifies SHA-256 checksums and writes receipts to
`data/provenance/artifact_receipts.jsonl`.

## PISCES And mmCIF Rebuild

Fetch the exact PISCES snapshot used for the original 3,121-chain geometry corpus:

```bash
python scripts/psibelius_assets.py fetch training-baseline
```

Test ten chains before launching a full rebuild:

```bash
PISCES_LIMIT=10 bash install/rebuild_pisces_shards.sh
```

Run all chains:

```bash
bash install/rebuild_pisces_shards.sh
```

The preprocessing stage downloads canonical mmCIF coordinate files from RCSB and
records failures in `data/processed/manifest.jsonl`. It is safe to rerun.

For a full archive mirror, use the official divided mmCIF rsync endpoint and place
the result under `data/pdb/mmcif`:

```bash
rsync -rlpt -v -z --delete rsync.rcsb.org::ftp_data/structures/divided/mmCIF/ data/pdb/mmcif/
```

The full mirror is optional and is never started by an installer.

## Neural Environment

Use a CUDA-enabled PyTorch build appropriate for the machine. The core bootstrap
does not guess the local NVIDIA driver/toolkit combination. Verify it with:

```bash
python - <<'PY'
import torch
print(torch.__version__)
print(torch.cuda.is_available())
print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")
PY
```

## ColabFold

ColabFold is optional and intentionally installed into its own environment:

```bash
bash install/install_colabfold_linux.sh
```

Use `--cpu` for a CPU-only installation or `--no-weights` to defer the model
weights. Windows GPU users should run this command inside WSL2. The script pins
ColabFold `1.6.3`; changing `COLABFOLD_VERSION` makes that change explicit.

## MSA Tools

Install HMMER and Foldseek into an active Conda environment:

```bash
bash install/install_external_tools.sh
```

UniRef90 is deliberately opt-in:

```bash
python scripts/psibelius_assets.py fetch msa --accept-large-downloads
```

The current-release UniRef URL is mutable. Its exact downloaded SHA-256 is saved
in the receipt. For publication-grade reruns, retain that file and receipt rather
than redownloading `current_release` later.

## Auxiliary Research Repositories

CF-random, ACE, CAAT, GREMLIN-JAX, and the extant fold-switch benchmark are
optional. Install their source trees at the exact audited commits with:

```bash
python scripts/install_external_sources.py
python scripts/install_external_sources.py --status
```

Use `--name cf-random` or another lockfile name to install only one repository.
The lockfile records upstream license metadata as reported by GitHub. A value of
`NOASSERTION` means downstream users must inspect that repository's terms before
redistributing it; Psibelius does not vendor those sources.

## Fresh-Machine Acceptance Test

The install is accepted when all three commands pass:

```bash
python scripts/psibelius_assets.py doctor --require-runtime
python scripts/psibelius_assets.py smoke-test
python scripts/run_peg_inference.py --help
```

ColabFold, OpenMM, HMMER, Foldseek, and UniRef90 are optional validation layers;
their absence does not invalidate the geometry-only PEG core.
