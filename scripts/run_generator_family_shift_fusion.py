from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from protein_ensemble.ensemble.generator_family_shift_fusion import main


if __name__ == "__main__":
    raise SystemExit(main())
