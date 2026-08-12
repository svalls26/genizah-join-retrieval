#!/usr/bin/env python
"""Track D — DINOv3 embedding extraction over the full corpus.

    python extract_embeddings.py --pass-id 1 --shard 0 --nshards 16

Each image is decoded ONCE per pass and every granularity is cut from that one
decode; decoding dominates cost, so decoding per granularity would multiply the
expensive part by three for no benefit.

TOKEN LAYOUT (verified, not assumed). transformers' DINOv3ViTModel returns
[B, 1 + 4 + N, D]: CLS at 0, four registers at 1..4, patch tokens from 5. At a
256x256 input and patch 16 that is 1 + 4 + 256 = 261, confirmed empirically
before this script was written. `out.hidden_states` has 25 entries: index 0 is
the patch-embedding output and index L+1 is the output of block L, so
`layer_output(L) = hidden_states[L+1]` and layer 23 is the final block. The
model is used with output_hidden_states=True and its pooler is never touched —
several published "DINOv3 is bad at retrieval" results trace to accidentally
reading an average-pooled head instead of the tokens.

RESIZE, NEVER PAD. Padding a 60 px letter into a 256 px frame puts it at ~4x4 of
a 16x16 token grid, far outside anything the model saw in training.

FOREGROUND FILTERING. A patch token is kept when its 16x16 receptive field
contains >= 10 ink pixels, ink being a per-crop Sauvola binarisation. Units with
no surviving token fall back to the mean over all tokens and are flagged
(`n_fg_tokens = 0`) so the fallback is visible downstream rather than silent.

OUTPUT: one .npy per (shard, rendering, granularity, layer, descriptor_type),
rows sorted by fragment_id then unit_id, plus one index parquet per
(shard, granularity). No memmap: Lustre handles page-level random access badly
and a memmap file carries no dtype or shape of its own.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import MODELS_ROOT, REPO_ROOT, SEED, fragment_images  # noqa: E402

Image.MAX_IMAGE_PIXELS = None

MODEL_DIR = os.environ.get("DINOV3_MODEL_DIR", str(MODELS_ROOT / "dinov3-vitl16"))
CROP = 256
PATCH = 16
GRID = CROP // PATCH          # 16
N_PATCH_TOKENS = GRID * GRID  # 256
PREFIX = 5                    # CLS + 4 registers
MIN_INK_PER_TOKEN = 10
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

PASSES = {
    1: dict(rendering="raw", granularities=("glyphs", "lines", "patches"),
            layers=(18, 23), descriptors=("meanfg", "cls"), token_level=False),
    2: dict(rendering="binarised", granularities=("glyphs", "lines", "patches"),
            layers=(18, 23), descriptors=("meanfg", "cls"), token_level=False),
    3: dict(rendering="raw", granularities=("patches",),
            layers=(23,), descriptors=("tokens",), token_level=True),
}


# ---------------------------------------------------------------- rendering


def sauvola_ink(gray: np.ndarray, window: int = 31, k: float = 0.2) -> np.ndarray:
    """Ink mask (True = ink) via Sauvola, matching the detector's binarisation
    family so the foreground filter refers to the same notion of ink."""
    from skimage.filters import threshold_sauvola
    w = max(3, min(window | 1, (min(gray.shape) - 1) | 1))
    if w < 3 or gray.size == 0:
        return np.zeros(gray.shape, dtype=bool)
    try:
        return gray < threshold_sauvola(gray, window_size=w, k=k)
    except Exception:
        return gray < max(int(gray.mean()) - 1, 1)


def crop_to_tensor(bgr_crop: np.ndarray, rendering: str):
    """Resize a crop to CROPxCROP, return (normalised CHW float32, ink mask)."""
    if bgr_crop.size == 0 or min(bgr_crop.shape[:2]) < 2:
        return None, None
    rgb = cv2.resize(bgr_crop, (CROP, CROP), interpolation=cv2.INTER_AREA)
    if rgb.ndim == 2:
        rgb = cv2.cvtColor(rgb, cv2.COLOR_GRAY2RGB)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    ink = sauvola_ink(gray)
    if rendering == "binarised":
        # the model sees the binarisation itself: ink black on white
        b = np.where(ink, 0, 255).astype(np.uint8)
        rgb = np.stack([b, b, b], axis=-1)
    x = rgb.astype(np.float32) / 255.0
    x = (x - IMAGENET_MEAN) / IMAGENET_STD
    return np.transpose(x, (2, 0, 1)), ink


def token_fg_mask(ink: np.ndarray) -> np.ndarray:
    """Per-token ink count over its 16x16 receptive field -> keep mask (GRID*GRID,)."""
    counts = ink.reshape(GRID, PATCH, GRID, PATCH).sum(axis=(1, 3))
    return (counts >= MIN_INK_PER_TOKEN).reshape(-1)


# ---------------------------------------------------------------- unit boxes


def units_for_fragment(gl: pd.DataFrame, ln: pd.DataFrame, pa: pd.DataFrame,
                       granularity: str, img_name: str, W: int, H: int):
    """Return list of (unit_id, x0, y0, x1, y1) in image coords for this image."""
    out = []
    if granularity == "glyphs":
        d = gl[gl.source_image == img_name]
        for r in d.itertuples(index=False):
            mx, my = int(r.w * 0.10) + 2, int(r.h * 0.10) + 2
            out.append((r.component_id, max(r.x - mx, 0), max(r.y - my, 0),
                        min(r.x + r.w + mx, W), min(r.y + r.h + my, H)))
    elif granularity == "patches":
        d = pa[pa.source_image == img_name]
        for r in d.itertuples(index=False):
            out.append((r.patch_id, max(r.x, 0), max(r.y, 0),
                        min(r.x + r.w, W), min(r.y + r.h, H)))
    return out


def line_windows(ln: pd.DataFrame, img_name: str, W: int, H: int):
    """Line -> resize so height = CROP -> CROPxCROP windows at stride CROP/2.
    Returns (unit_id, x0,y0,x1,y1, wx0, wx1) where wx are window bounds in the
    height-normalised strip's coordinate frame."""
    out = []
    d = ln[ln.source_image == img_name]
    for r in d.itertuples(index=False):
        x0, y0 = max(int(r.x), 0), max(int(r.y), 0)
        x1, y1 = min(int(r.x) + int(r.w), W), min(int(r.y) + int(r.h), H)
        h = y1 - y0
        w = x1 - x0
        if h < 4 or w < 4:
            continue
        scale = CROP / float(h)
        wpx = max(int(round(w * scale)), CROP)
        stride = CROP // 2
        starts = list(range(0, max(wpx - CROP, 0) + 1, stride)) or [0]
        if starts[-1] != wpx - CROP and wpx > CROP:
            starts.append(wpx - CROP)
        for k, s in enumerate(starts):
            out.append((f"{r.line_id}#w{k:03d}", x0, y0, x1, y1, s, s + CROP, wpx))
    return out


# ---------------------------------------------------------------- model


def build_model(device: str):
    from transformers import AutoModel
    torch.manual_seed(SEED)
    m = AutoModel.from_pretrained(MODEL_DIR, local_files_only=True)
    m.eval().to(device)
    if device.startswith("cuda"):
        # bfloat16, NOT float16. DINOv3 overflows fp16 in the FIRST transformer
        # block (reproduced deterministically: hidden_states[1] is already NaN),
        # because its RoPE attention produces values outside fp16's range. bf16
        # has fp32's exponent range and matches fp32 at cosine 0.99997.
        m = m.to(torch.bfloat16)
    return m


@torch.no_grad()
def embed_batch(model, xs: np.ndarray, fgs: np.ndarray, layers, descriptors,
                device: str, token_level: bool):
    """xs [B,3,H,W] float32; fgs [B,256] bool. Returns dict keyed (layer, desc)."""
    t = torch.from_numpy(xs).to(device)
    if device.startswith("cuda"):
        t = t.to(torch.bfloat16)
    out = model(pixel_values=t, output_hidden_states=True)
    hs = out.hidden_states
    # Fail loudly rather than write a terabyte of NaN. An entire 36 GB pass was
    # produced as NaN before this guard existed.
    if not torch.isfinite(hs[-1]).all():
        raise FloatingPointError(
            "non-finite activations from the backbone — check dtype "
            f"(input {t.dtype}, model {next(model.parameters()).dtype})")
    res = {}
    fg = torch.from_numpy(fgs).to(device)
    for L in layers:
        h = hs[L + 1]                      # block L output; see module docstring
        cls = h[:, 0]
        pat = h[:, PREFIX:]                # strip CLS + 4 registers
        if token_level:
            res[(L, "tokens")] = (pat.float().cpu().numpy(), fgs)
            continue
        if "cls" in descriptors:
            res[(L, "cls")] = cls.float().cpu().numpy()
        if "meanfg" in descriptors:
            m = fg.unsqueeze(-1).to(pat.dtype)
            s = (pat * m).sum(dim=1)
            n = m.sum(dim=1).clamp(min=1e-6)
            mean_fg = s / n
            # units with no surviving token fall back to the all-token mean
            empty = (fg.sum(dim=1) == 0)
            if empty.any():
                mean_fg[empty] = pat[empty].mean(dim=1)
            res[(L, "meanfg")] = mean_fg.float().cpu().numpy()
    return res


# ---------------------------------------------------------------- driver


def out_paths(root: Path, pass_id: int, gran: str):
    cfg = PASSES[pass_id]
    d = root / "embeddings" / f"pass{pass_id}_{cfg['rendering']}" / gran
    d.mkdir(parents=True, exist_ok=True)
    return d


def shard_done(root: Path, pass_id: int, gran: str, tag: str) -> bool:
    cfg = PASSES[pass_id]
    d = out_paths(root, pass_id, gran)
    if not (d / f"{tag}_index.parquet").exists():
        return False
    for L in cfg["layers"]:
        for desc in cfg["descriptors"]:
            if not (d / f"L{L}_{desc}_{tag}.npy").exists():
                return False
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pass-id", type=int, required=True, choices=(1, 2, 3))
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=16)
    ap.add_argument("--out-root", type=Path, default=REPO_ROOT)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--limit-fragments", type=int, default=None)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    cfg = PASSES[args.pass_id]
    root, der = args.out_root, args.out_root / "derived"
    det = args.out_root / "detections" / "kraken"

    uni = pd.read_parquet(der / "eval_universe.parquet")
    keep = set(uni[uni.role != "excluded"].fragment_id)
    fids = sorted(f for f in keep)
    mine = [f for i, f in enumerate(fids) if i % args.nshards == args.shard]
    if args.limit_fragments:
        mine = mine[: args.limit_fragments]
    tag = f"shard{args.shard:03d}of{args.nshards:03d}"

    todo_gran = [g for g in cfg["granularities"]
                 if args.overwrite or not shard_done(root, args.pass_id, g, tag)]
    print(f"[pass{args.pass_id}] {tag}: {len(mine)} fragments, "
          f"granularities to do: {todo_gran or 'NONE (resume)'}", flush=True)
    if not todo_gran:
        return

    t0 = time.perf_counter()
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    model = build_model(device)
    startup_s = time.perf_counter() - t0
    print(f"[pass{args.pass_id}] startup {startup_s:.1f}s device={device} "
          f"host={os.uname().nodename}", flush=True)

    glyphs_all = pd.read_parquet(der / "glyphs_filtered.parquet",
                                 columns=["fragment_id", "source_image", "component_id",
                                          "x", "y", "w", "h"])
    acc = {g: {(L, d): [] for L in cfg["layers"] for d in cfg["descriptors"]}
           for g in todo_gran}
    idx = {g: [] for g in todo_gran}
    tok_counts = {g: [] for g in todo_gran}

    errors, n_units, t_compute = [], 0, time.perf_counter()
    for fi, fid in enumerate(mine, 1):
        try:
            gl = glyphs_all[glyphs_all.fragment_id == fid]
            ln = pd.read_parquet(det / fid / "lines.parquet",
                                 columns=["source_image", "line_id", "x", "y", "w", "h"]) \
                if "lines" in todo_gran else pd.DataFrame()
            pa = pd.read_parquet(det / fid / "patches.parquet",
                                 columns=["source_image", "patch_id", "x", "y", "w", "h"]) \
                if "patches" in todo_gran else pd.DataFrame()

            for path in fragment_images(fid):
                try:
                    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
                    if bgr is None:
                        raise IOError("cv2.imread returned None")
                    rgb_full = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                except Exception as e:
                    errors.append({"fragment_id": fid, "source_image": path.name,
                                   "stage": "decode", "error": f"{type(e).__name__}: {e}"})
                    continue
                H, W = rgb_full.shape[:2]

                for gran in todo_gran:
                    if gran == "lines":
                        specs = line_windows(ln, path.name, W, H)
                    else:
                        specs = units_for_fragment(gl, ln, pa, gran, path.name, W, H)
                    if not specs:
                        continue
                    bx, bf, bmeta = [], [], []
                    for sp in specs:
                        if gran == "lines":
                            uid, x0, y0, x1, y1, wx0, wx1, wpx = sp
                            sub = rgb_full[y0:y1, x0:x1]
                            if sub.size == 0 or min(sub.shape[:2]) < 2:
                                continue
                            strip = cv2.resize(sub, (max(wpx, CROP), CROP),
                                               interpolation=cv2.INTER_AREA)
                            crop = strip[:, wx0:wx1]
                        else:
                            uid, x0, y0, x1, y1 = sp
                            crop = rgb_full[y0:y1, x0:x1]
                        x, ink = crop_to_tensor(crop, cfg["rendering"])
                        if x is None:
                            continue
                        bx.append(x)
                        bf.append(token_fg_mask(ink))
                        bmeta.append((uid, x0, y0, x1, y1))
                        if len(bx) >= args.batch:
                            _flush(model, bx, bf, bmeta, cfg, device, acc[gran],
                                   idx[gran], tok_counts[gran], fid, path.name)
                            n_units += len(bx)
                            bx, bf, bmeta = [], [], []
                    if bx:
                        _flush(model, bx, bf, bmeta, cfg, device, acc[gran],
                               idx[gran], tok_counts[gran], fid, path.name)
                        n_units += len(bx)
        except Exception as e:
            errors.append({"fragment_id": fid, "source_image": "", "stage": "fragment",
                           "error": f"{type(e).__name__}: {e}",
                           "traceback": traceback.format_exc()[-1500:]})
        if fi % 25 == 0:
            el = time.perf_counter() - t_compute
            print(f"  [{fi}/{len(mine)}] {n_units:,} units, {el/60:.1f} min, "
                  f"{n_units/max(el,1e-9):.0f} u/s", flush=True)

    compute_s = time.perf_counter() - t_compute
    for gran in todo_gran:
        d = out_paths(root, args.pass_id, gran)
        ix = pd.DataFrame(idx[gran])
        if len(ix):
            order = np.lexsort((ix["unit_id"].astype(str).to_numpy(),
                                ix["fragment_id"].astype(str).to_numpy()))
        else:
            order = np.array([], dtype=int)
        for (L, desc), chunks in acc[gran].items():
            if cfg["token_level"]:
                continue
            arr = np.concatenate(chunks, axis=0).astype(np.float16) if chunks \
                else np.zeros((0, 1024), np.float16)
            np.save(d / f"L{L}_{desc}_{tag}.npy", arr[order] if len(order) else arr)
        if cfg["token_level"]:
            _save_tokens(d, tag, acc[gran], idx[gran], tok_counts[gran], cfg, order)
        if len(ix):
            ix = ix.iloc[order].reset_index(drop=True)
            ix["row"] = np.arange(len(ix))
        ix.to_parquet(d / f"{tag}_index.parquet", index=False)
        print(f"  wrote {gran}: {len(ix):,} rows -> {d}", flush=True)

    if errors:
        pd.DataFrame(errors).to_csv(
            root / "embeddings" / f"_errors_pass{args.pass_id}_{tag}.csv", index=False)
    meta = {"pass": args.pass_id, "rendering": cfg["rendering"], "shard": args.shard,
            "nshards": args.nshards, "startup_s": round(startup_s, 2),
            "compute_s": round(compute_s, 2), "n_units": n_units,
            "units_per_s": round(n_units / max(compute_s, 1e-9), 1),
            "device": device, "host": os.uname().nodename, "errors": len(errors),
            "model": MODEL_DIR, "crop": CROP, "min_ink_per_token": MIN_INK_PER_TOKEN,
            "layers": list(cfg["layers"]), "descriptors": list(cfg["descriptors"]),
            "seed": SEED}
    (root / "embeddings" / f"_manifest_pass{args.pass_id}_{tag}.json").write_text(
        json.dumps(meta, indent=2))
    print(f"[pass{args.pass_id}] done: {n_units:,} units, startup {startup_s:.1f}s, "
          f"compute {compute_s/60:.1f} min ({n_units/max(compute_s,1e-9):.0f} u/s), "
          f"{len(errors)} errors", flush=True)


def _flush(model, bx, bf, bmeta, cfg, device, acc, idx, tok_counts, fid, img):
    xs = np.stack(bx).astype(np.float32)
    fgs = np.stack(bf)
    res = embed_batch(model, xs, fgs, cfg["layers"], cfg["descriptors"], device,
                      cfg["token_level"])
    for key, val in res.items():
        # token_level values are (tokens, fg_mask) pairs and BOTH are needed
        # by _save_tokens; keeping only the tokens silently loses the filter.
        acc[key].append(val)
    for j, (uid, x0, y0, x1, y1) in enumerate(bmeta):
        idx.append({"fragment_id": fid, "source_image": img, "unit_id": str(uid),
                    "x": int(x0), "y": int(y0), "w": int(x1 - x0), "h": int(y1 - y0),
                    "n_fg_tokens": int(fgs[j].sum())})
        tok_counts.append(int(fgs[j].sum()))


def _save_tokens(d: Path, tag: str, acc, idx, tok_counts, cfg, order):
    """Ragged token store: all kept tokens concatenated, plus offsets in the
    index. fp16 halves the footprint and cosine similarity is unaffected."""
    L = cfg["layers"][0]
    chunks = acc[(L, "tokens")]
    keeps = []
    for arr, fgs in chunks:
        for j in range(arr.shape[0]):
            m = fgs[j]
            keeps.append(arr[j][m] if m.any() else arr[j].mean(axis=0, keepdims=True))
    if order is not None and len(order):
        keeps = [keeps[i] for i in order]
    counts = np.array([k.shape[0] for k in keeps], dtype=np.int64)
    flat = np.concatenate(keeps, axis=0).astype(np.float16) if keeps \
        else np.zeros((0, 1024), np.float16)
    np.save(d / f"L{L}_tokens_{tag}.npy", flat)
    np.save(d / f"L{L}_tokens_{tag}_counts.npy", counts)


if __name__ == "__main__":
    main()
