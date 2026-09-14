#!/usr/bin/env bash
set -euo pipefail

FOLDSEEK_VERSION="10-941cd33"

if command -v conda >/dev/null 2>&1; then
  conda install -y -c conda-forge -c bioconda "hmmer=3.4" "foldseek=$FOLDSEEK_VERSION" || \
    conda install -y -c conda-forge -c bioconda "hmmer=3.4" foldseek
else
  echo "conda was not found. Install HMMER 3.4 and Foldseek $FOLDSEEK_VERSION with your package manager." >&2
  echo "Official Foldseek release: https://github.com/steineggerlab/foldseek/releases/tag/$FOLDSEEK_VERSION" >&2
  exit 1
fi

jackhmmer -h | head -n 2
foldseek version
