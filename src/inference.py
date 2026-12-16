"""Entry point at the path suggested by the course repository guidelines (`src/inference.py`).

The implementation lives in `src/surfaceguard/inference.py`; this file only forwards to it, so
`python src/inference.py --help` and `python -m surfaceguard.inference --help` are equivalent.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from surfaceguard.inference import main  # noqa: E402

if __name__ == "__main__":
    main()
