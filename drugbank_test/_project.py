"""Make the source checkout available to standalone experiment scripts."""
from pathlib import Path
import sys
import hashlib

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def core_hashes():
    """Include the underlying implementation alongside historical script hashes."""
    return {
        path.relative_to(ROOT).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted((ROOT / "sparc_ddi").glob("*.py"))
        if path.name not in {"smoke.py", "__main__.py", "evaluation.py"}
    }
