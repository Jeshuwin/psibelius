#!/usr/bin/env bash
set -euo pipefail

VERSION="${COLABFOLD_VERSION:-1.6.3}"
INSTALL_DIR="${COLABFOLD_DIR:-$HOME/.local/share/psibelius/colabfold-$VERSION}"
CUDA="${COLABFOLD_CUDA:-12}"
DOWNLOAD_WEIGHTS=1

for arg in "$@"; do
  case "$arg" in
    --cpu) CUDA="cpu" ;;
    --no-weights) DOWNLOAD_WEIGHTS=0 ;;
    *) echo "Usage: $0 [--cpu] [--no-weights]" >&2; exit 2 ;;
  esac
done

python3 -c 'import sys; assert sys.version_info >= (3, 10), "ColabFold requires Python 3.10+"'
python3 -m venv "$INSTALL_DIR"
source "$INSTALL_DIR/bin/activate"
python -m pip install --upgrade pip setuptools wheel

if [[ "$CUDA" == "cpu" ]]; then
  python -m pip install "colabfold[alphafold,openmm]==$VERSION"
else
  python -m pip install "colabfold[alphafold,openmm]==$VERSION" "jax[cuda$CUDA]" "openmm[cuda$CUDA]"
fi

if [[ "$DOWNLOAD_WEIGHTS" == 1 ]]; then
  python -m colabfold.download
fi

colabfold_batch --help >/dev/null
cat <<EOF

ColabFold $VERSION is installed separately at $INSTALL_DIR
Activate it with:
  source "$INSTALL_DIR/bin/activate"

For persistent JAX compilation caching:
  export JAX_COMPILATION_CACHE_DIR="${JAX_COMPILATION_CACHE_DIR:-$HOME/.cache/colabfold_jax}"
EOF
