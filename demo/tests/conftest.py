import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # make `import guide` work

from guide import ensure_nltk  # noqa: E402

ensure_nltk()
