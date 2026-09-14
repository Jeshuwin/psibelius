#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-python3}"
VENV="${PSIBELIUS_VENV:-$ROOT/.venv}"
PROFILE="${1:-core}"

"$PYTHON" -c 'import sys; assert sys.version_info >= (3, 10), "Psibelius requires Python 3.10+"'
"$PYTHON" -m venv "$VENV"
source "$VENV/bin/activate"
python -m pip install --upgrade pip setuptools wheel

case "$PROFILE" in
  core) python -m pip install -e "$ROOT" ;;
  dev) python -m pip install -e "$ROOT[dev]" ;;
  neural) python -m pip install -e "$ROOT[dev,neural]" ;;
  openmm) python -m pip install -e "$ROOT[dev,openmm]" ;;
  *) echo "Usage: $0 [core|dev|neural|openmm]" >&2; exit 2 ;;
esac

python "$ROOT/scripts/psibelius_assets.py" --root "$ROOT" doctor
cat <<EOF

Psibelius core is installed in $VENV
Activate it with:
  source "$VENV/bin/activate"

Install frozen runtime assets with:
  python scripts/psibelius_assets.py fetch runtime
EOF
