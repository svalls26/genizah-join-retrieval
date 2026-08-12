"""Shared schema, IO and image helpers for the Genizah unit-extraction pipeline.

HARD CONSTRAINT: no detector or helper in this package ever writes a crop image
to disk. Detection persists *geometry only* (one parquet per fragment). Crops are
rendered on the fly by contact_sheets.py, which is the only module allowed to
write PNGs.
"""
from __future__ import annotations

import json
import os
import platform
import socket
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

Image.MAX_IMAGE_PIXELS = None  # Genizah plates legitimately exceed the decompression-bomb guard

REPO_ROOT = Path(__file__).resolve().parent
DATA_ROOT = Path(os.environ.get("GENIZAH_DATA_ROOT", str(REPO_ROOT.parent / "data")))
# Overridable so a second corpus can be segmented and embedded with the SAME
# code path. Default is unchanged, so every published result stays reproducible
# from this file without setting anything.
IMAGES_ROOT = Path(os.environ.get("GX_IMAGES_ROOT", str(DATA_ROOT / "images")))
MODELS_ROOT = Path(os.environ.get("GENIZAH_MODELS_ROOT", str(REPO_ROOT.parent / "models")))
# All stage outputs (detections, token stores, descriptors, results) live here,
# never inside the source tree.
RUN_ROOT = Path(os.environ.get("GENIZAH_RUN_ROOT", str(REPO_ROOT.parent / "runs")))
SEED = 42

# ---------------------------------------------------------------- unit schema

UNIT_COLUMNS = [
    "fragment_id",
    "source_image",
    "unit_id",
    "x",
    "y",
    "w",
    "h",
    "area_px",
    "aspect",
    "ink_ratio",
    "line_id",
    "line_height_px",
    "reading_order",
    "valid",
    "reject_reason",
]

# Nullable dtypes throughout: a detector that cannot supply line_id (global_cc)
# must write null, not a sentinel that a downstream query could mistake for data.
UNIT_DTYPES = {
    "fragment_id": "string",
    "source_image": "string",
    "unit_id": "string",
    "x": "int32",
    "y": "int32",
    "w": "int32",
    "h": "int32",
    "area_px": "int64",
    "aspect": "float32",
    "ink_ratio": "float32",
    "line_id": "string",
    "line_height_px": "float32",
    "reading_order": "Int32",
    "valid": "boolean",
    "reject_reason": "string",
}

SUMMARY_COLUMNS = [
    "fragment_id",
    "n_units",
    "n_valid",
    "n_lines",
    "image_w",
    "image_h",
    "elapsed_s",
    "error",
]

SUMMARY_DTYPES = {
    "fragment_id": "string",
    "n_units": "int64",
    "n_valid": "int64",
    "n_lines": "Int64",
    "image_w": "Int64",
    "image_h": "Int64",
    "elapsed_s": "float64",
    "error": "string",
}


def empty_units() -> pd.DataFrame:
    return pd.DataFrame({c: pd.Series(dtype=UNIT_DTYPES[c]) for c in UNIT_COLUMNS})


def coerce_units(rows) -> pd.DataFrame:
    """Build a schema-exact unit frame from a list of dicts."""
    if not rows:
        return empty_units()
    df = pd.DataFrame(rows)
    for c in UNIT_COLUMNS:
        if c not in df.columns:
            df[c] = None
    df = df[UNIT_COLUMNS]
    return df.astype(UNIT_DTYPES)


def coerce_summary(rows) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame({c: pd.Series(dtype=SUMMARY_DTYPES[c]) for c in SUMMARY_COLUMNS})
    df = pd.DataFrame(rows)
    for c in SUMMARY_COLUMNS:
        if c not in df.columns:
            df[c] = None
    return df[SUMMARY_COLUMNS].astype(SUMMARY_DTYPES)


# ---------------------------------------------------------------- output tree


def detector_dir(out_root: Path, detector: str) -> Path:
    d = Path(out_root) / "detections" / detector
    d.mkdir(parents=True, exist_ok=True)
    return d


def fragment_parquet(out_root: Path, detector: str, fragment_id: str) -> Path:
    return detector_dir(out_root, detector) / f"{fragment_id}.parquet"


def write_atomic_parquet(df: pd.DataFrame, path: Path) -> None:
    """Write via a temp file so an interrupted job never leaves a half parquet
    that the resume logic would then skip."""
    path = Path(path)
    tmp = path.with_suffix(path.suffix + f".tmp{os.getpid()}")
    df.to_parquet(tmp, index=False, compression="zstd")
    os.replace(tmp, path)


# ---------------------------------------------------------------- provenance


def git_hash(repo: Path = REPO_ROOT) -> str:
    try:
        out = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=20,
        )
        h = out.stdout.strip()
        dirty = subprocess.run(
            ["git", "-C", str(repo), "status", "--porcelain"],
            capture_output=True, text=True, timeout=20,
        ).stdout.strip()
        return (h + ("-dirty" if dirty else "")) if h else "no-git"
    except Exception:
        return "no-git"


# importlib.metadata keys differ from import names for several of these
_DIST_NAMES = {"cv2": "opencv-python-headless", "PIL": "pillow", "skimage": "scikit-image"}


def package_versions() -> dict:
    from importlib import metadata

    v = {"python": sys.version.split()[0]}
    for mod in ("numpy", "pandas", "pyarrow", "scipy", "skimage", "cv2", "PIL", "kraken", "torch"):
        try:
            m = __import__(mod)
        except Exception:
            v[mod] = None
            continue
        ver = getattr(m, "__version__", None)
        if not ver:
            # kraken exposes no __version__; fall back to the installed dist
            try:
                ver = metadata.version(_DIST_NAMES.get(mod, mod))
            except Exception:
                ver = "?"
        v[mod] = ver
    return v


def write_manifest(out_root: Path, detector: str, params: dict, extra: dict | None = None) -> Path:
    """Merge-write _manifest.json. Sharded array jobs all call this; the merge
    keeps a per-shard record so a partially re-run detector is still auditable."""
    d = detector_dir(out_root, detector)
    path = d / "_manifest.json"
    stamp = {
        "detector": detector,
        "params": params,
        "versions": package_versions(),
        "git_hash": git_hash(),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "host": socket.gethostname(),
        "platform": platform.platform(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID"),
        "seed": SEED,
    }
    doc = {"runs": []}
    if path.exists():
        try:
            doc = json.loads(path.read_text())
            doc.setdefault("runs", [])
        except Exception:
            doc = {"runs": []}
    doc["runs"].append(stamp)
    doc["latest"] = stamp
    tmp = path.with_suffix(f".json.tmp{os.getpid()}")
    tmp.write_text(json.dumps(doc, indent=2, default=str))
    os.replace(tmp, path)
    return path


def append_errors(out_root: Path, detector: str, rows: list[dict]) -> None:
    """Append to _errors.csv. Shard-safe: one file per shard, merged by
    detect.py --finalize."""
    if not rows:
        return
    d = detector_dir(out_root, detector)
    shard = os.environ.get("GX_SHARD_TAG", "single")
    path = d / f"_errors.shard{shard}.csv"
    df = pd.DataFrame(rows)
    df.to_csv(path, mode="a", header=not path.exists(), index=False)


# ---------------------------------------------------------------- image access


IMAGE_SUFFIXES = {".jpg", ".jpeg"}  # the corpus mixes *.jpg and *.JPG


def fragment_images(fragment_id: str, images_root: Path = IMAGES_ROOT) -> list[Path]:
    d = Path(images_root) / fragment_id
    if not d.is_dir():
        return []
    return sorted(
        (p for p in d.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES),
        key=lambda p: p.name,
    )


def load_gray(path: Path) -> np.ndarray:
    """Grayscale uint8 at native resolution. No binarisation, no rescaling:
    kraken deprecates binarisation for the baseline segmenter and it measurably
    degrades faint / unevenly-lit Genizah material."""
    with Image.open(path) as im:
        im = im.convert("L")
        return np.asarray(im, dtype=np.uint8)


def load_rgb(path: Path) -> Image.Image:
    with Image.open(path) as im:
        return im.convert("RGB")


def image_size(path: Path) -> tuple[int, int]:
    with Image.open(path) as im:
        return im.size  # (w, h)


# ---------------------------------------------------------------- geometry


def bbox_stats(x: int, y: int, w: int, h: int, ink_px: int) -> dict:
    return {
        "x": int(x),
        "y": int(y),
        "w": int(w),
        "h": int(h),
        "area_px": int(w) * int(h),
        "aspect": float(w) / float(h) if h else 0.0,
        "ink_ratio": float(ink_px) / float(w * h) if w * h else 0.0,
    }


def merge_summary(sample: pd.DataFrame, smry: pd.DataFrame) -> pd.DataFrame:
    """Join sample metadata to a detector summary, letting the SUMMARY win on
    any shared column name.

    `n_images` exists in both — the sample carries the catalogue's count, the
    summary the count actually processed — and a plain merge silently suffixes
    them to n_images_x/_y, so every later reference to `n_images` raises. Shared
    columns are dropped from the sample side rather than suffixed."""
    dupes = (set(sample.columns) & set(smry.columns)) - {"fragment_id"}
    return sample.drop(columns=list(dupes)).merge(smry, on="fragment_id", how="inner")


class Timer:
    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *a):
        self.elapsed = time.perf_counter() - self.t0

    @property
    def now(self) -> float:
        return time.perf_counter() - self.t0
