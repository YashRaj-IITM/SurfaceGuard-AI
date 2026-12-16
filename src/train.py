"""Entry point at the path suggested by the course repository guidelines (`src/train.py`).

The implementation lives in `src/surfaceguard/train.py`; this file only forwards to it, so
`python src/train.py --help` and `python -m surfaceguard.train --help` are equivalent.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from surfaceguard.train import main  # noqa: E402

if __name__ == "__main__":
    main()
