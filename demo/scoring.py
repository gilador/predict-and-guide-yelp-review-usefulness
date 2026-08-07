"""Model-side of the Guide demo: bundle loading, MiniLM aspect coverage, YelpBERT draft
encoding, and the calibrated write-time score. Ports of notebook cells 37 (detect_aspects,
one draft at a time), 70 (encode_meanpool) and 86 (SCORE_ARMS/ENCODE_DRAFTS)."""
import json
import threading
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from guide import ASPECT_ORDER, QUAL_COLS, ensure_nltk, sentences, surface_features

ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"
BUNDLE_DIR = ARTIFACTS_DIR / "demo_bundle"


def _require(path: Path) -> Path:
    if not path.exists():
        raise FileNotFoundError(
            f"{path} is missing. Run the Stage 8.4-demo cell on Colab, then copy "
            f"Drive:text_mining_final/demo_bundle/ and the ftd_modernbert_* checkpoint "
            f"dir into {ARTIFACTS_DIR}/")
    return path


def load_bundle(artifacts_dir: Path = ARTIFACTS_DIR) -> dict:
    bdir = _require(Path(artifacts_dir) / "demo_bundle")
    manifest = json.loads(_require(bdir / "manifest.json").read_text())

    import sklearn
    want, have = manifest.get("sklearn", ""), sklearn.__version__
    if want.split(".")[:2] != have.split(".")[:2]:
        raise RuntimeError(
            f"scikit-learn {have} installed but the bundle was written with {want}. "
            f"joblib pickles are version-sensitive: pip install scikit-learn=={want}")

    lift_rows = json.loads(_require(bdir / "lift_table.json").read_text())
    return {
        "manifest": manifest,
        "feature_columns": json.loads(_require(bdir / "feature_columns.json").read_text()),
        "aspects": json.loads(_require(bdir / "aspects.json").read_text()),
        "applicability": json.loads(_require(bdir / "applicability.json").read_text()),
        "gates": json.loads(_require(bdir / "guide_gates.json").read_text()),
        "lift": {r["aspect"]: float(r["lift"]) for r in lift_rows if r["quotable"]},
        "reference_drafts": json.loads(_require(bdir / "reference_drafts.json").read_text()),
    }


def _device() -> str:
    return "mps" if torch.backends.mps.is_available() else "cpu"


class Scorer:
    """Loads every model once; scores one draft per call."""

    def __init__(self, artifacts_dir: Path = ARTIFACTS_DIR):
        ensure_nltk()
        # FastAPI's threadpool can overlap requests; torch/MPS forward passes must not
        # run concurrently.
        self._lock = threading.Lock()
        artifacts_dir = Path(artifacts_dir)
        self.bundle = load_bundle(artifacts_dir)
        bdir = artifacts_dir / "demo_bundle"

        # joblib pickle: TRUSTED source - written by the user's own notebook export
        # cell (Stage 8.4-demo) into their own Drive; never load a bundle from elsewhere.
        self.final = joblib.load(_require(bdir / "final.joblib"))
        self.columns = self.bundle["feature_columns"]
        self.char_len_cap = float(self.bundle["gates"]["char_len_cap"])
        self.max_len = int(self.bundle["manifest"]["max_len"])

        cents = np.load(_require(bdir / "aspect_centroids.npz"))
        self.centroids = {a: cents[a] for a in ASPECT_ORDER}
        self.thresholds = {a: float(t)
                           for a, t in self.bundle["aspects"]["thresholds"].items()}

        from sentence_transformers import SentenceTransformer
        self.minilm = SentenceTransformer("all-MiniLM-L6-v2")

        ckpt = _require(artifacts_dir / self.bundle["manifest"]["checkpoint_dir"])
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(str(ckpt))
        self.device = _device()
        # cell 86 encodes through .base_model of the sequence-classification head
        self.encoder = (AutoModelForSequenceClassification.from_pretrained(str(ckpt))
                        .eval().base_model.to(self.device))

    def coverage(self, text: str) -> tuple[dict, bool]:
        """Port of detect_aspects (cell 37) for ONE draft. All-zero + readable=False
        means UNREAD, not 'covers nothing'."""
        with self._lock:
            sents = sentences(text)
            if not sents:
                return {a: 0 for a in ASPECT_ORDER}, False
            E = self.minilm.encode(sents, convert_to_numpy=True, normalize_embeddings=True)
            cov = {a: int(bool((E @ self.centroids[a] >= self.thresholds[a]).any()))
                   for a in ASPECT_ORDER}
            return cov, True

    @torch.no_grad()
    def _encode_draft(self, text: str) -> np.ndarray:
        """Port of encode_meanpool (cell 70) / ENCODE_DRAFTS (cell 86): masked mean pool
        over last_hidden_state, max_length from the manifest (256)."""
        t = self.tokenizer([str(text)], truncation=True, max_length=self.max_len,
                           padding=True, return_tensors="pt").to(self.device)
        h = self.encoder(**t).last_hidden_state
        m = t["attention_mask"].unsqueeze(-1)
        return ((h * m).sum(1) / m.sum(1)).float().cpu().numpy()   # (1, 768)

    def score(self, text: str, stars: float) -> float:
        """Port of SCORE_ARMS (cell 86) for one NEW draft: text embedding + recomputed
        surface + write-time rating block, reordered to the training frame's columns."""
        with self._lock:
            emb = self._encode_draft(text)
            surf = surface_features(text, self.char_len_cap)
            row = {f"yelpbert_{i}": float(emb[0, i]) for i in range(emb.shape[1])}
            row["stars"] = float(stars)
            row["rating_extreme"] = abs(float(stars) - 3.0)
            for c in QUAL_COLS:
                row[c] = float(surf[c])
            X = pd.DataFrame([row])[self.columns]
            return float(self.final.predict_proba(X)[:, 1][0])
