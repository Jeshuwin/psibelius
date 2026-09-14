# Reproducibility Contract

Psibelius separates source, frozen runtime artifacts, and rebuild inputs.

## Versioned Source

Python package code, command wrappers, tests, environment specifications, and
installer scripts live in Git. Release `0.2.0` supports Python 3.10 or newer and
is continuously smoke-tested on Windows, Linux, and macOS.

## Frozen Runtime

GitHub release `v0.2.0` contains three checksummed archives:

- the geometry-shard, generator-family, shard-grammar, and fold-switch atlases;
- PEG model weights, vocabularies, and small learned model files;
- the exact PISCES snapshot used by the original 3,121-chain geometry corpus.

The authoritative URLs and SHA-256 digests are in
`config/reproducibility_manifest.json`. Install receipts record the exact bytes,
source URL, platform, Python version, and timestamp.

## External Data

mmCIF coordinates are downloaded from RCSB using explicit PDB identifiers. Full
PDB and UniRef90 mirrors are mutable upstream datasets and are not silently
downloaded. Preserve their local files and generated receipts for a publication
rerun.

## External Tools

ColabFold is installed into a separate environment to isolate its JAX, CUDA, and
OpenMM dependency stack. The release manifest records the tested ColabFold,
Foldseek, and HMMER versions. These tools are orthogonal validation layers rather
than dependencies of the geometry-only core.

## Acceptance

A clean runtime installation must pass:

```bash
python scripts/psibelius_assets.py doctor --require-runtime
python scripts/psibelius_assets.py smoke-test
python scripts/run_peg_inference.py --help
```

See `docs/clean_room_install.md` for complete commands, disk planning, PISCES
rebuilding, ColabFold, and UniRef90 setup.
