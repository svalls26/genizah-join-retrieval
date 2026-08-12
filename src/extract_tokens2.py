#!/usr/bin/env python
"""Token-level extraction, parameterised over resolution, rendering, granularity
and layer set. Overnight-2 tracks G1 (448px + layer sweep), G2 (greyscale) and
G3 (glyphs / lines).

    python extract_tokens2.py --stage fit    --tag g1_448 --crop 448 \
        --grans patches --layers 16 18 20 22
    python extract_tokens2.py --stage extract --tag g1_448 --crop 448 \
        --grans patches --layers 16 18 20 22 --shard 0 --nshards 64

WHY A SECOND FILE. extract_tokens.py produced the current headline (m-VLAD
0.5780) with CROP and LAYERS baked in as module constants. Editing it to take
parameters would make that result unreproducible from the file that generated
it, so this is a separate, fully parameterised implementation writing to its own
`--tag` directory. Nothing here can collide with the existing store.

RESOLUTION. At 448px a crop yields 28x28 = 784 patch tokens against 256 at
256px, so a faint letter covers ~3x more tokens and is likelier to clear a
foreground threshold. That is the point of G1: it targets the same recall
problem as the t_fg sweep, from the other side.

bfloat16 ONLY. DINOv3 overflows float16 in block 1 and yields all-NaN. The
finiteness guard below is deliberate and must not be removed.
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
from common import REPO_ROOT, RUN_ROOT, SEED, fragment_images  # noqa: E402
from extract_embeddings import (  # noqa: E402
    IMAGENET_MEAN, IMAGENET_STD, PREFIX, build_model, sauvola_ink,
)

Image.MAX_IMAGE_PIXELS = None
OUTROOT = RUN_ROOT / "embeddings_tokens"
DER = RUN_ROOT / "derived"
PATCH = 16
PCA_DIM = 128
PCA_FIT_FRAGMENTS = 250
PCA_FIT_TOKENS = 400_000
MIN_INK_STORE = 1          # zero-ink tokens are never stored: they describe
                           # parchment and capture conditions, not the hand.


def crop_to_tensor(bgr_crop: np.ndarray, rendering: str, crop: int):
    """Resize to crop x crop; return (normalised CHW float32, ink mask).

    `rendering`: raw | grey | binarised. `grey` replicates the luminance channel
    across RGB, so the model sees identical geometry with colour removed — the
    G2 ablation for whether the blue mount and purple accession numbers were
    load-bearing.
    """
    if bgr_crop.size == 0 or min(bgr_crop.shape[:2]) < 2:
        return None, None
    rgb = cv2.resize(bgr_crop, (crop, crop), interpolation=cv2.INTER_AREA)
    if rgb.ndim == 2:
        rgb = cv2.cvtColor(rgb, cv2.COLOR_GRAY2RGB)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    ink = sauvola_ink(gray)
    if rendering == "binarised":
        b = np.where(ink, 0, 255).astype(np.uint8)
        rgb = np.stack([b, b, b], axis=-1)
    elif rendering == "grey":
        rgb = np.stack([gray, gray, gray], axis=-1)
    x = rgb.astype(np.float32) / 255.0
    x = (x - IMAGENET_MEAN) / IMAGENET_STD
    return np.transpose(x, (2, 0, 1)), ink


def token_ink_counts(ink: np.ndarray, grid: int) -> np.ndarray:
    return ink.reshape(grid, PATCH, grid, PATCH).sum(axis=(1, 3)).reshape(-1)


def unit_boxes(fid: str, gran: str, det: Path, gl: pd.DataFrame, img_name: str,
               W: int, H: int, crop: int):
    """(unit_id, x0, y0, x1, y1) plus, for lines, the strip window bounds."""
    out = []
    if gran == "glyphs":
        d = gl[(gl.fragment_id == fid) & (gl.source_image == img_name)]
        for r in d.itertuples(index=False):
            mx, my = int(r.w * 0.10) + 2, int(r.h * 0.10) + 2
            out.append((str(r.component_id), max(r.x - mx, 0), max(r.y - my, 0),
                        min(r.x + r.w + mx, W), min(r.y + r.h + my, H), None))
    elif gran == "patches":
        p = det / fid / "patches.parquet"
        if not p.exists():
            return out
        d = pd.read_parquet(p, columns=["source_image", "patch_id", "x", "y", "w", "h"])
        d = d[d.source_image == img_name]
        for r in d.itertuples(index=False):
            out.append((str(r.patch_id), max(int(r.x), 0), max(int(r.y), 0),
                        min(int(r.x) + int(r.w), W), min(int(r.y) + int(r.h), H), None))
    elif gran == "lines":
        p = det / fid / "lines.parquet"
        if not p.exists():
            return out
        d = pd.read_parquet(p, columns=["source_image", "line_id", "x", "y", "w", "h"])
        d = d[d.source_image == img_name]
        for r in d.itertuples(index=False):
            x0, y0 = max(int(r.x), 0), max(int(r.y), 0)
            x1, y1 = min(int(r.x) + int(r.w), W), min(int(r.y) + int(r.h), H)
            h, w = y1 - y0, x1 - x0
            if h < 4 or w < 4:
                continue
            # normalise line height to the crop, then slide windows at 50% overlap
            wpx = max(int(round(w * (crop / float(h)))), crop)
            stride = crop // 2
            starts = list(range(0, max(wpx - crop, 0) + 1, stride)) or [0]
            if wpx > crop and starts[-1] != wpx - crop:
                starts.append(wpx - crop)
            for kk, s in enumerate(starts):
                out.append((f"{r.line_id}#w{kk:03d}", x0, y0, x1, y1,
                            (s, s + crop, wpx)))
    return out


def render_unit(rgb, spec, crop: int):
    """Pixel crop for one unit; lines are height-normalised then windowed."""
    _, x0, y0, x1, y1, win = spec
    sub = rgb[y0:y1, x0:x1]
    if sub.size == 0 or min(sub.shape[:2]) < 2:
        return None
    if win is None:
        return sub
    s, e, wpx = win
    strip = cv2.resize(sub, (wpx, crop), interpolation=cv2.INTER_AREA)
    return strip[:, s:e]


@torch.no_grad()
def tokens_for_fragment(model, device, fid, gran, det, gl, layers, crop, rendering,
                        batch=None, pcas=None):
    """Tokens for one fragment.

    `pcas` maps layer -> (mean, W). When given, each batch is PCA-reduced and
    cast to float16 as it comes off the GPU instead of being accumulated at full
    width. That is a 16x cut in peak memory (1024 float32 -> 128 float16), and
    it is what makes large fragments survive at crop=448: accumulating four
    layers of raw activations for a fragment with hundreds of images reached
    250 GB and was OOM-killed. The arithmetic is row-wise, so reducing per batch
    is numerically identical to reducing the concatenation afterwards.

    The fit stage passes pcas=None because it needs the raw tokens to fit on.
    """
    grid = crop // PATCH
    if batch is None:                      # 448 needs ~3x the activation memory
        batch = 48 if crop <= 256 else 16
    acc = {L: [] for L in layers}
    inks, uids, imgs = [], [], []
    for path in fragment_images(fid):
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        H, W = rgb.shape[:2]
        specs = unit_boxes(fid, gran, det, gl, path.name, W, H, crop)
        bx, bmeta = [], []

        def flush():
            if not bx:
                return
            t = torch.from_numpy(np.stack(bx)).to(device)
            if device.startswith("cuda"):
                t = t.to(torch.bfloat16)
            hs = model(pixel_values=t, output_hidden_states=True).hidden_states
            if not torch.isfinite(hs[-1]).all():
                raise FloatingPointError("non-finite activations; check dtype")
            for L in layers:
                pat = hs[L + 1][:, PREFIX:].float().cpu().numpy()
                for j, (uid, ic) in enumerate(bmeta):
                    keep = ic >= MIN_INK_STORE
                    if keep.any():
                        v = pat[j][keep]
                        if pcas is not None:
                            m, W = pcas[L]
                            v = (v - m) @ W
                            v = v / np.maximum(
                                np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
                            v = v.astype(np.float16)
                        acc[L].append(v)
                del pat
            for uid, ic in bmeta:
                keep = ic >= MIN_INK_STORE
                if keep.any():
                    inks.append(ic[keep])
                    uids.extend([uid] * int(keep.sum()))
                    imgs.extend([path.name] * int(keep.sum()))
            bx.clear(); bmeta.clear()

        for spec in specs:
            sub = render_unit(rgb, spec, crop)
            if sub is None:
                continue
            xt, ink = crop_to_tensor(sub, rendering, crop)
            if xt is None:
                continue
            bx.append(xt)
            bmeta.append((spec[0], token_ink_counts(ink, grid)))
            if len(bx) >= batch:
                flush()
        flush()
    if not inks:
        return None
    return ({L: np.concatenate(acc[L], 0) for L in layers},
            np.concatenate(inks), uids, imgs)


def outdir(args):
    return OUTROOT / args.tag


def stage_fit(args):
    from agg import PCAWhiten
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    model = build_model(device)
    rng = np.random.default_rng(SEED)
    sel = pd.read_csv(DER / "selection_split.csv")
    fit_ids = sorted(sel[sel.split == "train_fit"].fragment_id)
    rng.shuffle(fit_ids)
    fit_ids = fit_ids[: args.pca_fragments]
    gl = pd.read_parquet(DER / "glyphs_filtered.parquet",
                         columns=["fragment_id", "source_image", "component_id",
                                  "x", "y", "w", "h"])
    det = Path(os.environ.get("GX_DETECTIONS_ROOT",
                          str(RUN_ROOT / "detections"))) / "kraken"
    d = outdir(args)
    d.mkdir(parents=True, exist_ok=True)

    for gran in args.grans:
        for L in args.layers:
            p = d / f"pca_{gran}_L{L}.npz"
            if p.exists() and not args.overwrite:
                print(f"[fit] {gran} L{L}: exists, skipped", flush=True)
                continue
            bag, n = [], 0
            for i, fid in enumerate(fit_ids, 1):
                try:
                    r = tokens_for_fragment(model, device, fid, gran, det, gl, (L,),
                                            args.crop, args.rendering)
                except Exception as e:
                    print(f"  !! {fid}: {type(e).__name__}: {e}", flush=True)
                    continue
                if r is None:
                    continue
                T = r[0][L]
                take = min(T.shape[0], 2000)
                bag.append(T[rng.choice(T.shape[0], take, replace=False)])
                n += take
                if n >= PCA_FIT_TOKENS:
                    break
                if i % 25 == 0:
                    print(f"  {gran} L{L}: {i} frags, {n:,} tokens", flush=True)
            if not bag:
                print(f"  !! {gran} L{L}: no tokens, skipped", flush=True)
                continue
            X = np.concatenate(bag, 0)
            pw = PCAWhiten(dim=PCA_DIM).fit(X, fit_fold="train_fit")
            np.savez(p, mean=pw.mean_, W=pw.W_, n_tokens=X.shape[0],
                     crop=args.crop, rendering=args.rendering)
            print(f"[fit] {gran} L{L}: PCA {X.shape[1]}->{PCA_DIM} on "
                  f"{X.shape[0]:,} tokens -> {p.name}", flush=True)


def stage_extract(args):
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    t0 = time.perf_counter()
    model = build_model(device)
    startup = time.perf_counter() - t0
    print(f"[extract] startup {startup:.1f}s device={device} host={os.uname().nodename} "
          f"crop={args.crop} rendering={args.rendering} layers={args.layers}", flush=True)

    # GX_UNIVERSE lets a second corpus be extracted with this same code path.
    # Unset, it is the published universe, so existing results are unchanged.
    uni = pd.read_parquet(os.environ.get("GX_UNIVERSE",
                                         str(DER / "eval_universe.parquet")))
    fids = sorted(uni[uni.role != "excluded"].fragment_id)
    mine = [f for i, f in enumerate(fids) if i % args.nshards == args.shard]
    if args.limit:
        mine = mine[: args.limit]
    tag = f"shard{args.shard:03d}of{args.nshards:03d}"
    gl = pd.read_parquet(DER / "glyphs_filtered.parquet",
                         columns=["fragment_id", "source_image", "component_id",
                                  "x", "y", "w", "h"])
    det = Path(os.environ.get("GX_DETECTIONS_ROOT",
                          str(RUN_ROOT / "detections"))) / "kraken"
    d = outdir(args)

    for gran in args.grans:
        gd = d / gran
        gd.mkdir(parents=True, exist_ok=True)
        if not args.overwrite and (gd / f"{tag}_index.parquet").exists() and \
                all((gd / f"L{L}_{tag}.npy").exists() for L in args.layers):
            print(f"[extract] {gran} {tag}: already done", flush=True)
            continue
        pcas = {}
        for L in args.layers:
            z = np.load(d / f"pca_{gran}_L{L}.npz")
            pcas[L] = (z["mean"], z["W"])
        acc = {L: [] for L in args.layers}
        rows, errs = [], []
        t1 = time.perf_counter()
        for i, fid in enumerate(mine, 1):
            try:
                r = tokens_for_fragment(model, device, fid, gran, det, gl,
                                        args.layers, args.crop, args.rendering,
                                        pcas=pcas)
            except Exception as e:
                errs.append({"fragment_id": fid, "error": f"{type(e).__name__}: {e}",
                             "traceback": traceback.format_exc()[-800:]})
                continue
            if r is None:
                continue
            toks, inks, uids, imgs = r
            # already PCA-reduced and float16 inside tokens_for_fragment; doing
            # it here as well was what held four layers of raw activations for a
            # whole fragment in memory at once
            for L in args.layers:
                acc[L].append(toks[L])
            rows.append(pd.DataFrame({"fragment_id": fid, "unit_id": uids,
                                      "source_image": imgs,
                                      "ink_count": inks.astype(np.int16)}))
            if i % 10 == 0:
                nt = sum(a.shape[0] for a in acc[args.layers[0]])
                print(f"  [{gran} {i}/{len(mine)}] {nt:,} tokens, "
                      f"{(time.perf_counter()-t1)/60:.1f} min", flush=True)
        for L in args.layers:
            arr = (np.concatenate(acc[L], 0) if acc[L]
                   else np.zeros((0, PCA_DIM), np.float16))
            np.save(gd / f"L{L}_{tag}.npy", arr)
            acc[L] = None
        ix = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(
            columns=["fragment_id", "unit_id", "source_image", "ink_count"])
        ix.to_parquet(gd / f"{tag}_index.parquet", index=False)
        if errs:
            pd.DataFrame(errs).to_csv(gd / f"_errors_{tag}.csv", index=False)
        compute = time.perf_counter() - t1
        (d / f"_manifest_{gran}_{tag}.json").write_text(json.dumps({
            "granularity": gran, "shard": args.shard, "nshards": args.nshards,
            "crop": args.crop, "rendering": args.rendering,
            "layers": list(args.layers), "pca_dim": PCA_DIM,
            "n_tokens": int(len(ix)),
            "n_fragments": int(ix.fragment_id.nunique()) if len(ix) else 0,
            "compute_s": round(compute, 1), "errors": len(errs), "seed": SEED},
            indent=2))
        print(f"[extract] {gran} {tag}: {len(ix):,} tokens, {compute/60:.1f} min, "
              f"{len(errs)} errors", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=("fit", "extract"))
    ap.add_argument("--tag", required=True, help="output subdirectory under embeddings_tokens2/")
    ap.add_argument("--crop", type=int, default=256)
    ap.add_argument("--rendering", default="raw", choices=("raw", "grey", "binarised"))
    ap.add_argument("--grans", nargs="+", default=["patches"])
    ap.add_argument("--layers", nargs="+", type=int, default=[18])
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=32)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--pca-fragments", type=int, default=PCA_FIT_FRAGMENTS)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    if args.crop % PATCH:
        raise SystemExit(f"--crop must be a multiple of {PATCH}")
    (stage_fit if args.stage == "fit" else stage_extract)(args)


if __name__ == "__main__":
    main()
