from __future__ import annotations

import argparse
import shutil
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

COMMON_IGNORE_DIRS = {
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".git",
    "node_modules",
    "target",
    "build",
    "dist",
}

COMMON_IGNORE_SUFFIXES = {
    ".pyc",
    ".pyo",
}

PSIBELIUS_PACKAGE_DIRS = [
    "benchmarks",
    "chemistry",
    "chunking",
    "corpus",
    "ensemble",
    "preprocessing",
    "proteome",
    "reproducibility",
    "simulation",
]

PROTEUS_SCRIPTS = {
    "build_physical_shard_assemblies.py",
    "build_proteus_contact_atlas.py",
    "build_proteus_geometry_atlas.py",
    "build_proteus_prba_examples.py",
    "build_proteus_ribbon_annotations.py",
    "proteus_viewer.py",
    "test_proteus_secondary_switching.py",
}

PSIBELIUS_SCRIPT_PREFIX_EXCLUDE = ("build_proteus_", "proteus_")


PSIBELIUS_README = """# Psibelius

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
source .venv/bin/activate  # Windows: .venv\\Scripts\\Activate.ps1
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
"""


PROTEUS_README = """# Proteus

Proteus is a native-first protein ensemble browser for Psibelius outputs. Its Rust desktop viewer
uses `egui` for the interface and `wgpu` for depth-tested molecular rendering while keeping every
representation on the same coordinate source.

It loads:

- `.prba`
- mmCIF
- PDB

and renders:

- shard-state metadata
- assembly-state geometry
- smooth cartoon ribbons with lit helix, sheet, and loop meshes
- ball-and-stick and space-filling atoms
- a coarse 1.4 A-probe solvent-accessible surface and area estimate
- branch/bridge/fold-switch region overlays
- PyMOL-compatible overlays

## Native Desktop Viewer

Install stable Rust, then build from the locked dependency set:

```bash
cd native
cargo test --locked
cargo run --release -- ../data/proteus/prba_examples/SNAP25.prba
```

Windows with Visual Studio Build Tools can use the same commands in PowerShell. On a Windows
machine without MSVC, install Scoop GCC and use the included GNU build helper:

```powershell
scoop install gcc
cd native
.\\scripts\\build.ps1 -Gnu -Release
```

The optional administrator-friendly MSVC setup is documented in
[docs/windows_build_tools.md](docs/windows_build_tools.md). The build does not install or modify
Visual Studio automatically.

Native controls include:

- **Open** for PRBA, mmCIF, PDB, and gzipped coordinate files
- **Fetch** for direct RCSB entry or biological-assembly retrieval
- **Compare** for CA RMSD or an explicitly labeled TM-score approximation
- **Generate** for sequence/region setup with Proteus v0, Psibelius, ColabFold, or binder backends
- mouse rotation, wheel zoom, residue selection, state selection, and representation switching

Proteus v0 currently generates only a local idealized geometry preview. Psibelius, ColabFold, and
binder choices are external handoffs and are not presented as completed predictions.

See [docs/native_architecture.md](docs/native_architecture.md) for the coordinate contract and
format behavior. Renderer concepts were adapted from the MIT-licensed Rust-mol-viewer project;
see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Legacy Python/Web Prototype

### Python Install

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e .[dev]
```

### UI Install

```bash
cd proteus_ui
npm ci
npm run test:smoke
```

### Run The Viewer

```bash
python proteus_viewer_app.py --port 8765
```

Open:

```text
http://127.0.0.1:8765/proteus_ui/index.html
```

## Fixtures

This repo includes small `.prba` and Proteus assembly/ribbon fixtures under `data/proteus/`
so the viewer can smoke-test without a full Psibelius atlas.
"""


PSIBELIUS_PYPROJECT = """[build-system]
requires = ["setuptools>=70", "wheel"]
build-backend = "setuptools.build_meta"

[project]
name = "psibelius"
version = "0.1.0"
description = "Geometry-first protein ensemble generation research toolkit."
readme = "README.md"
requires-python = ">=3.10"
dependencies = [
  "gemmi>=0.7",
  "matplotlib>=3.8",
  "numpy>=2.0",
]

[project.optional-dependencies]
dev = ["pytest>=8"]
neural = ["torch>=2.0"]
openmm = ["openmm>=8.0", "pdbfixer>=1.12"]
cf-random = ["biopython>=1.83"]

[tool.setuptools.packages.find]
include = ["protein_ensemble*"]

[tool.pytest.ini_options]
testpaths = ["tests"]
pythonpath = ["."]
"""


PROTEUS_PYPROJECT = """[build-system]
requires = ["setuptools>=70", "wheel"]
build-backend = "setuptools.build_meta"

[project]
name = "proteus-prba"
version = "0.1.0"
description = "Minimal protein ensemble browser and PRBA visualization toolkit."
readme = "README.md"
requires-python = ">=3.10"
dependencies = [
  "gemmi>=0.7",
]

[project.optional-dependencies]
dev = ["pytest>=8"]

[tool.setuptools.packages.find]
include = ["protein_ensemble*"]

[tool.pytest.ini_options]
testpaths = ["tests"]
pythonpath = ["."]
"""


BASE_GITIGNORE = """# Python
__pycache__/
*.py[cod]
.pytest_cache/
*.egg-info/
build/
dist/
.venv/
venv/

# Local scratch
reports/
external/
*.pt
*.pth
*.ckpt
*.npz

# Editor / OS
.DS_Store
Thumbs.db
"""


PSIBELIUS_GITIGNORE = BASE_GITIGNORE + """
# Large biological data
data/
pisces/
*.cif
*.cif.gz
*.pdb
*.pdb.gz
*.fasta
*.fa
*.a3m
*.sto
"""


PROTEUS_GITIGNORE = BASE_GITIGNORE + """
# Node
proteus_ui/node_modules/
npm-debug.log*

# Local validation artifacts
proteus_ui_*.png
native/*.png

# Rust
native/target/

# Keep only curated Proteus fixtures under data/proteus.
data/*
!data/proteus/
!data/proteus/prba_examples/
!data/proteus/prba_examples/**
!data/proteus/physical_shard_assembly/
!data/proteus/physical_shard_assembly/**
!data/proteus/secondary_structure_switching/
!data/proteus/secondary_structure_switching/**
"""


GITATTRIBUTES = """* text=auto eol=lf

*.png binary
*.jpg binary
*.jpeg binary
*.gif binary
*.pdf binary
*.npz binary
*.pt binary
*.pth binary
*.ckpt binary
"""


def should_skip(path: Path) -> bool:
    if path.name in COMMON_IGNORE_DIRS:
        return True
    if path.suffix in COMMON_IGNORE_SUFFIXES:
        return True
    return False


def copy_tree(src: Path, dst: Path) -> None:
    if not src.exists():
        return
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst, ignore=lambda folder, names: [name for name in names if should_skip(Path(folder) / name)])


def copy_file(src: Path, dst: Path) -> None:
    if not src.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.rstrip() + "\n", encoding="utf-8")


def reset_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    for item in path.iterdir():
        if item.name == ".git":
            continue
        if item.is_dir():
            shutil.rmtree(item)
        else:
            item.unlink()


def stage_psibelius(dst: Path) -> None:
    reset_dir(dst)
    package_root = dst / "protein_ensemble"
    package_root.mkdir(parents=True, exist_ok=True)
    copy_file(ROOT / "protein_ensemble" / "__init__.py", package_root / "__init__.py")
    for name in PSIBELIUS_PACKAGE_DIRS:
        copy_tree(ROOT / "protein_ensemble" / name, package_root / name)

    scripts_dst = dst / "scripts"
    scripts_dst.mkdir(parents=True, exist_ok=True)
    for script in sorted((ROOT / "scripts").glob("*.py")):
        if script.name in PROTEUS_SCRIPTS or script.name.startswith(PSIBELIUS_SCRIPT_PREFIX_EXCLUDE):
            continue
        copy_file(script, scripts_dst / script.name)

    tests_dst = dst / "tests"
    tests_dst.mkdir(parents=True, exist_ok=True)
    for test in sorted((ROOT / "tests").glob("test_*.py")):
        if test.name == "test_proteus.py":
            continue
        copy_file(test, tests_dst / test.name)

    if (ROOT / "docs").exists():
        copy_tree(ROOT / "docs", dst / "docs")
        shutil.rmtree(dst / "docs" / "proteus", ignore_errors=True)

    copy_tree(ROOT / "config", dst / "config")
    copy_tree(ROOT / "install", dst / "install")
    copy_file(ROOT / ".github" / "workflows" / "psibelius-ci.yml", dst / ".github" / "workflows" / "ci.yml")

    for name in (
        "README.md",
        "CHANGELOG.md",
        "pyproject.toml",
        "requirements.txt",
        "requirements-dev.txt",
        "requirements-neural.txt",
        "requirements-openmm.txt",
        "environment.yml",
    ):
        copy_file(ROOT / name, dst / name)
    write_text(dst / ".gitignore", PSIBELIUS_GITIGNORE)
    write_text(dst / ".gitattributes", GITATTRIBUTES)


def stage_proteus(dst: Path) -> None:
    reset_dir(dst)
    package_root = dst / "protein_ensemble"
    package_root.mkdir(parents=True, exist_ok=True)
    write_text(package_root / "__init__.py", '"""Proteus PRBA viewer namespace."""\n')
    copy_tree(ROOT / "protein_ensemble" / "proteus", package_root / "proteus")
    copy_tree(ROOT / "proteus_ui", dst / "proteus_ui")
    copy_tree(ROOT / "native", dst / "native")
    copy_tree(ROOT / ".github", dst / ".github")
    copy_file(ROOT / "proteus_viewer_app.py", dst / "proteus_viewer_app.py")

    scripts_dst = dst / "scripts"
    scripts_dst.mkdir(parents=True, exist_ok=True)
    for name in sorted(PROTEUS_SCRIPTS):
        copy_file(ROOT / "scripts" / name, scripts_dst / name)

    tests_dst = dst / "tests"
    copy_file(ROOT / "tests" / "test_proteus.py", tests_dst / "test_proteus.py")
    copy_tree(ROOT / "docs" / "proteus", dst / "docs" / "proteus")
    copy_file(ROOT / "docs" / "proteus" / "native_architecture.md", dst / "docs" / "native_architecture.md")
    copy_file(ROOT / "docs" / "proteus" / "windows_build_tools.md", dst / "docs" / "windows_build_tools.md")
    copy_file(ROOT / "docs" / "proteus" / "THIRD_PARTY_NOTICES.md", dst / "THIRD_PARTY_NOTICES.md")
    copy_tree(ROOT / "data" / "proteus" / "prba_examples", dst / "data" / "proteus" / "prba_examples")
    copy_tree(ROOT / "data" / "proteus" / "physical_shard_assembly", dst / "data" / "proteus" / "physical_shard_assembly")
    copy_tree(ROOT / "data" / "proteus" / "secondary_structure_switching", dst / "data" / "proteus" / "secondary_structure_switching")

    write_text(dst / "README.md", PROTEUS_README)
    write_text(dst / "pyproject.toml", PROTEUS_PYPROJECT)
    write_text(dst / "requirements.txt", "gemmi>=0.7\n")
    write_text(dst / "requirements-dev.txt", "pytest>=8\n")
    write_text(
        dst / "environment.yml",
        "name: proteus\nchannels:\n  - conda-forge\ndependencies:\n  - python=3.11\n  - pip\n  - gemmi>=0.7\n  - pytest>=8\n  - pip:\n      - -e .\n",
    )
    write_text(dst / ".gitignore", PROTEUS_GITIGNORE)
    write_text(dst / ".gitattributes", GITATTRIBUTES)


def count_files(path: Path) -> int:
    return sum(1 for item in path.rglob("*") if item.is_file())


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage clean Psibelius and Proteus repo trees from the research workspace.")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "repo_staging")
    parser.add_argument("--project", choices=["all", "psibelius", "proteus"], default="all")
    args = parser.parse_args()

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    staged: list[Path] = []
    if args.project in {"all", "psibelius"}:
        dst = out_dir / "psibelius"
        stage_psibelius(dst)
        staged.append(dst)
    if args.project in {"all", "proteus"}:
        dst = out_dir / "proteus"
        stage_proteus(dst)
        staged.append(dst)

    for path in staged:
        print(f"{path}: {count_files(path)} files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
