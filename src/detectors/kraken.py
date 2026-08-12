"""kraken — single-pass detector emitting four granularities.

One blla segmentation per image; everything it computes is persisted. The pilot
ran the same model and threw the regions away, which is why curatorial furniture
(shelfmark labels, scale bars) ended up in the unit set.

Per image:
  1. blla.segment on the RAW image (no binarisation - kraken deprecates its
     binariser for the baseline segmenter and it degrades faint material).
  2. regions     every region blla returns, with polygon and area.
  3. lines       every baseline, with its region FK and an in_text_region flag
                 set by testing whether the baseline midpoint falls inside a
                 region. Rejects are KEPT: they are the evidence that the
                 furniture filter is doing what we think.
  4. components  per-line Sauvola (window = 0.3 x that line's height, k = 0.2)
                 inside the line polygon only, then connected components.
                 Each inherits its parent line's in_text_region.
  5. patches     square windows at 3 x the FRAGMENT's median line height,
                 50% overlap, swept over the union bbox of text regions.
                 Retained when the centre lies in a text region and the window
                 intersects >= 1 line. No validity cascade - n_lines_intersected
                 and ink_ratio are recorded and filtering is a downstream query.
  6. capture     intensity and border/centre statistics per image, because the
                 pilot showed capture conditions dominate detector behaviour.

Patch size is a fragment-level quantity, so images are processed in two passes:
geometry first, then patches once the fragment median line height is known. The
second pass works off downscaled ink and region masks retained from the first,
so no image is decoded or Sauvola-thresholded twice.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
from skimage.filters import threshold_sauvola

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common import SEED, load_gray, load_rgb  # noqa: E402

NAME = "kraken"
DEVICE = "gpu"

DEFAULT_PARAMS = {
    "seg_model": "bundled:blla.mlmodel",   # no Hebrew segmenter exists in the repo
    "text_direction": "horizontal-rl",
    "binarise_before_segmentation": False,
    # components
    "sauvola_window_frac_of_line_height": 0.3,
    "sauvola_k": 0.2,
    "sauvola_window_min": 3,
    "sauvola_window_max": 151,
    "connectivity": 8,
    "min_area_px": 2,
    "max_components_per_image": 20000,
    "polygon_pad_px": 2,
    # patches
    "patch_lines": 3,               # window spans ~3 text lines
    "patch_overlap_frac": 0.5,
    "patch_min_px": 32,
    "max_patches_per_image": 50000,
    # capture conditions
    "border_frac": 0.05,            # outer 5% frame
    "centre_frac": 0.50,            # central 50%
    "dark_mount_ratio": 0.80,       # border < 0.8 x centre => dark mount
    # working resolution for masks (full-res geometry is still emitted)
    "mask_max_side": 2000,
}


def _resolve_model_path(spec: str) -> Path:
    if spec.startswith("bundled:"):
        import kraken
        return Path(kraken.__file__).parent / spec.split(":", 1)[1]
    return Path(spec)


def build_context(params: dict) -> dict:
    import torch
    from kraken.lib import vgsl

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        device = "cuda:0"
    else:
        device = "cpu"
    path = _resolve_model_path(params["seg_model"])
    model = vgsl.TorchVGSLModel.load_model(str(path))
    model.eval()
    return {"model": model, "device": device, "model_path": str(path)}


# ---------------------------------------------------------------- geometry


def _odd(n: int) -> int:
    n = int(n)
    return n if n % 2 == 1 else n + 1


def _poly_int(poly) -> np.ndarray | None:
    pts = np.asarray(poly, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[0] < 3 or pts.shape[1] != 2:
        return None
    return np.round(pts).astype(np.int32)


def _line_mask(boundary, w_img: int, h_img: int, pad: int):
    pts = _poly_int(boundary)
    if pts is None:
        return None
    x0 = max(int(pts[:, 0].min()) - pad, 0)
    y0 = max(int(pts[:, 1].min()) - pad, 0)
    x1 = min(int(pts[:, 0].max()) + pad + 1, w_img)
    y1 = min(int(pts[:, 1].max()) + pad + 1, h_img)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return None
    mask = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
    cv2.fillPoly(mask, [pts - np.array([[x0, y0]], dtype=np.int32)], 1)
    if not mask.any():
        return None
    return mask, x0, y0


def _measured_line_height(mask: np.ndarray) -> float:
    """Median vertical extent over the columns the polygon actually covers.
    Robust to slanted lines in a way the bounding-box height is not."""
    col = mask.sum(axis=0)
    nz = col[col > 0]
    return float(np.median(nz)) if nz.size else float(mask.shape[0])


def capture_conditions(gray: np.ndarray, params: dict) -> dict:
    """Intensity and border/centre statistics. `dark_mount` is the pilot's
    diagnosis made into a covariate: Genizah plates shot on a dark conservation
    mount have a border materially darker than the centre, and that single fact
    predicted which detectors worked."""
    h, w = gray.shape
    bf, cf = params["border_frac"], params["centre_frac"]
    by, bx = max(int(h * bf), 1), max(int(w * bf), 1)
    inner = np.zeros(gray.shape, dtype=bool)
    inner[by:h - by, bx:w - bx] = True
    border = gray[~inner]
    cy0, cy1 = int(h * (1 - cf) / 2), int(h * (1 + cf) / 2)
    cx0, cx1 = int(w * (1 - cf) / 2), int(w * (1 + cf) / 2)
    centre = gray[cy0:cy1, cx0:cx1]
    bm = float(border.mean()) if border.size else float("nan")
    cm = float(centre.mean()) if centre.size else float("nan")
    ratio = (bm / cm) if cm else float("nan")
    p05, p50, p95 = (float(v) for v in np.percentile(gray, [5, 50, 95]))
    return {
        "image_w": int(w), "image_h": int(h),
        "megapixels": float(w * h) / 1e6,
        "mean_intensity": float(gray.mean()), "std_intensity": float(gray.std()),
        "p05": p05, "p50": p50, "p95": p95,
        "border_mean": bm, "centre_mean": cm, "border_centre_ratio": ratio,
        "dark_mount": bool(ratio < params["dark_mount_ratio"]) if ratio == ratio else None,
    }


# ---------------------------------------------------------------- per image


def _segment_image(fragment_id: str, img_path: Path, params: dict, ctx: dict):
    """Pass 1: regions, lines, components, capture stats, plus downscaled masks
    retained for the patch pass."""
    from kraken import blla

    gray = load_gray(img_path)
    h_img, w_img = gray.shape
    stem = img_path.stem

    seg = blla.segment(load_rgb(img_path), text_direction=params["text_direction"],
                       model=ctx["model"], device=ctx["device"], raise_on_error=False)

    raw_regions = seg.regions if isinstance(seg.regions, dict) else {"unknown": list(seg.regions or [])}
    lines = list(seg.lines)

    # ---- downscale factor for masks -------------------------------------
    ds = max(1, math.ceil(max(h_img, w_img) / params["mask_max_side"]))
    dh, dw = max(1, h_img // ds), max(1, w_img // ds)

    # ---- regions ---------------------------------------------------------
    region_rows, region_polys = [], []
    region_mask = np.zeros((dh, dw), dtype=np.uint8)
    n_reg = 0
    for rtype, rlist in raw_regions.items():
        for rg in rlist or []:
            pts = _poly_int(getattr(rg, "boundary", None))
            if pts is None:
                continue
            area = float(abs(cv2.contourArea(pts.reshape(-1, 1, 2))))
            rid = str(getattr(rg, "id", None) or f"R{n_reg:05d}")
            region_rows.append({
                "fragment_id": fragment_id, "source_image": img_path.name,
                "region_id": rid, "region_type": str(rtype),
                "polygon_json": json.dumps(pts.tolist()),
                "area_px": area, "area_frac": area / float(w_img * h_img),
            })
            region_polys.append((rid, pts))
            cv2.fillPoly(region_mask, [np.round(pts / ds).astype(np.int32)], 1)
            n_reg += 1

    has_regions = n_reg > 0
    text_region_frac = float(region_mask.mean()) if has_regions else 0.0

    # ---- lines -----------------------------------------------------------
    line_rows, line_geom = [], []
    for ro, ln in enumerate(lines):
        poly = _poly_int(getattr(ln, "boundary", None))
        bl = np.asarray(getattr(ln, "baseline", None) or [], dtype=float)
        if poly is None or bl.ndim != 2 or len(bl) == 0:
            continue
        x0, y0 = int(poly[:, 0].min()), int(poly[:, 1].min())
        x1, y1 = int(poly[:, 0].max()), int(poly[:, 1].max())
        mid = bl[len(bl) // 2]

        # containment on the downscaled region raster: O(1) and accurate to +-ds px
        region_id, in_tr = None, None
        if has_regions:
            mx = int(np.clip(mid[0] / ds, 0, dw - 1))
            my = int(np.clip(mid[1] / ds, 0, dh - 1))
            in_tr = bool(region_mask[my, mx])
            if in_tr:
                for rid, pts in region_polys:
                    if cv2.pointPolygonTest(pts.reshape(-1, 1, 2),
                                            (float(mid[0]), float(mid[1])), False) >= 0:
                        region_id = rid
                        break

        lid = str(getattr(ln, "id", None) or f"L{ro:05d}")
        line_rows.append({
            "fragment_id": fragment_id, "source_image": img_path.name,
            "line_id": lid,
            "baseline_json": json.dumps(np.round(bl).astype(int).tolist()),
            "polygon_json": json.dumps(poly.tolist()),
            "x": x0, "y": y0, "w": x1 - x0, "h": y1 - y0,
            "height_px": float("nan"),          # filled below from the raster
            "reading_order": int(ro),
            "region_id": region_id, "in_text_region": in_tr,
        })
        line_geom.append((lid, poly, ro, in_tr))

    # ---- components + ink mask ------------------------------------------
    comp_rows = []
    ink_ds = np.zeros((dh, dw), dtype=np.uint8)
    cap = params["max_components_per_image"]
    cap_bound, n_unit = False, 0

    for (lid, poly, ro, in_tr), lrow in zip(line_geom, line_rows):
        got = _line_mask(poly, w_img, h_img, params["polygon_pad_px"])
        if got is None:
            continue
        mask, mx0, my0 = got
        crop = gray[my0:my0 + mask.shape[0], mx0:mx0 + mask.shape[1]]
        if crop.shape != mask.shape:
            continue
        lh = _measured_line_height(mask)
        lrow["height_px"] = float(lh)

        win = _odd(max(params["sauvola_window_min"],
                       round(params["sauvola_window_frac_of_line_height"] * lh)))
        win = min(win, params["sauvola_window_max"],
                  _odd(min(crop.shape) - 1) if min(crop.shape) > 3 else 3)
        win = max(win, 3)
        try:
            thr = threshold_sauvola(crop, window_size=win, k=params["sauvola_k"])
        except Exception:
            continue
        ink = ((crop < thr) & (mask > 0)).astype(np.uint8)
        if not ink.any():
            continue

        # accumulate the downscaled ink raster used for patch ink_ratio
        sub = ink_ds[my0 // ds: my0 // ds + max(1, ink.shape[0] // ds),
                     mx0 // ds: mx0 // ds + max(1, ink.shape[1] // ds)]
        if sub.size:
            small = cv2.resize(ink, (sub.shape[1], sub.shape[0]),
                               interpolation=cv2.INTER_AREA)
            np.maximum(sub, (small > 0).astype(np.uint8), out=sub)

        n_lab, _, stats, _ = cv2.connectedComponentsWithStats(
            ink, connectivity=params["connectivity"])
        st = stats[1:]
        if st.size == 0:
            continue
        st = st[st[:, cv2.CC_STAT_AREA] >= params["min_area_px"]]
        for s in st:
            if n_unit >= cap:
                cap_bound = True
                break
            x = int(s[cv2.CC_STAT_LEFT]) + mx0
            y = int(s[cv2.CC_STAT_TOP]) + my0
            w = int(s[cv2.CC_STAT_WIDTH])
            h = int(s[cv2.CC_STAT_HEIGHT])
            a = int(s[cv2.CC_STAT_AREA])
            comp_rows.append({
                "fragment_id": fragment_id, "source_image": img_path.name,
                "component_id": f"{stem}#c{n_unit:06d}",
                "x": x, "y": y, "w": w, "h": h, "area_px": a,
                "aspect": float(w) / float(h) if h else 0.0,
                "ink_ratio": float(a) / float(w * h) if w * h else 0.0,
                "line_id": lid, "line_height_px": float(lh),
                "reading_order": int(ro), "in_text_region": in_tr,
            })
            n_unit += 1
        if cap_bound:
            break

    cap_row = {"fragment_id": fragment_id, "source_image": img_path.name,
               **capture_conditions(gray, params),
               "text_region_frac": text_region_frac}

    state = {
        "ds": ds, "dh": dh, "dw": dw, "w_img": w_img, "h_img": h_img,
        "region_mask": region_mask if has_regions else None,
        "ink_ds": ink_ds,
        "line_boxes": np.asarray([[r["x"], r["y"], r["x"] + r["w"], r["y"] + r["h"]]
                                  for r in line_rows], dtype=np.int64)
        if line_rows else np.zeros((0, 4), dtype=np.int64),
        "line_in_tr": np.asarray([bool(r["in_text_region"]) if r["in_text_region"] is not None
                                  else True for r in line_rows], dtype=bool)
        if line_rows else np.zeros((0,), dtype=bool),
        "has_regions": has_regions,
        "stem": stem, "name": img_path.name,
    }
    return {
        "regions": region_rows, "lines": line_rows, "components": comp_rows,
        "capture": cap_row, "state": state, "cap_bound": cap_bound,
        "n_lines_raw": len(lines),
    }


# ---------------------------------------------------------------- patches


def _patches_for_image(fragment_id: str, st: dict, patch_px: int, params: dict):
    """Pass 2. Sweeps the union bbox of text regions; falls back to the union of
    line boxes when blla returned no regions, in which case in_text_region stays
    null rather than being invented."""
    ds, dh, dw = st["ds"], st["dh"], st["dw"]
    W, H = st["w_img"], st["h_img"]
    boxes = st["line_boxes"]
    if boxes.shape[0] == 0:
        return [], False

    if st["has_regions"]:
        ys, xs = np.nonzero(st["region_mask"])
        if ys.size == 0:
            return [], False
        bx0, by0 = int(xs.min() * ds), int(ys.min() * ds)
        bx1, by1 = int((xs.max() + 1) * ds), int((ys.max() + 1) * ds)
    else:
        bx0, by0 = int(boxes[:, 0].min()), int(boxes[:, 1].min())
        bx1, by1 = int(boxes[:, 2].max()), int(boxes[:, 3].max())
    bx0, by0 = max(bx0, 0), max(by0, 0)
    bx1, by1 = min(bx1, W), min(by1, H)

    p = int(max(patch_px, params["patch_min_px"]))
    p = min(p, max(1, min(bx1 - bx0, by1 - by0)))
    if p < params["patch_min_px"] or bx1 - bx0 < p or by1 - by0 < p:
        return [], False
    stride = max(1, int(round(p * (1.0 - params["patch_overlap_frac"]))))

    xs_g = list(range(bx0, bx1 - p + 1, stride)) or [bx0]
    ys_g = list(range(by0, by1 - p + 1, stride)) or [by0]
    if xs_g[-1] != bx1 - p:
        xs_g.append(bx1 - p)
    if ys_g[-1] != by1 - p:
        ys_g.append(by1 - p)

    # integral image over the downscaled ink raster -> O(1) ink_ratio per window
    integ = cv2.integral(st["ink_ds"])

    rows, n, cap_bound = [], 0, False
    cap = params["max_patches_per_image"]
    lb = boxes
    for y in ys_g:
        for x in xs_g:
            if n >= cap:
                cap_bound = True
                break
            cx, cy = x + p // 2, y + p // 2
            in_tr = None
            if st["has_regions"]:
                mx = int(np.clip(cx / ds, 0, dw - 1))
                my = int(np.clip(cy / ds, 0, dh - 1))
                if not st["region_mask"][my, mx]:
                    continue          # centre outside every text region
                in_tr = True
            # lines intersected (bbox overlap; documented approximation)
            hit = ((lb[:, 0] < x + p) & (lb[:, 2] > x) &
                   (lb[:, 1] < y + p) & (lb[:, 3] > y))
            n_hit = int(hit.sum())
            if n_hit == 0:
                continue
            a = int(np.clip(x // ds, 0, dw)); b = int(np.clip(y // ds, 0, dh))
            c = int(np.clip((x + p) // ds, 0, dw)); d = int(np.clip((y + p) // ds, 0, dh))
            area = max((c - a) * (d - b), 1)
            ink = float(integ[d, c] - integ[b, c] - integ[d, a] + integ[b, a]) / area
            rows.append({
                "fragment_id": fragment_id, "source_image": st["name"],
                "patch_id": f"{st['stem']}#p{n:06d}",
                "x": int(x), "y": int(y), "w": int(p), "h": int(p),
                "n_lines_intersected": n_hit, "ink_ratio": ink,
                "in_text_region": in_tr,
            })
            n += 1
        if cap_bound:
            break
    return rows, cap_bound


# ---------------------------------------------------------------- fragment


def detect_fragment(fragment_id: str, paths: list[Path], params: dict, ctx: dict):
    """Returns (tables, info, diagnostics). Never raises for a single image."""
    tables = {"regions": [], "lines": [], "components": [], "patches": [], "capture": []}
    diagnostics, states = [], []
    iw = ih = None
    best_px = -1

    for pth in paths:
        try:
            out = _segment_image(fragment_id, pth, params, ctx)
        except Exception as e:
            diagnostics.append(("detect_image", pth.name, f"{type(e).__name__}: {e}"))
            continue
        tables["regions"].extend(out["regions"])
        tables["lines"].extend(out["lines"])
        tables["components"].extend(out["components"])
        tables["capture"].append(out["capture"])
        states.append(out["state"])
        if out["cap_bound"]:
            diagnostics.append(("cap", pth.name, "max_components_per_image cap bound"))
        if not out["state"]["has_regions"]:
            diagnostics.append((
                "no_regions", pth.name,
                f"blla returned no regions; in_text_region is null for all "
                f"{len(out['lines'])} lines on this image"))
        w, h = out["state"]["w_img"], out["state"]["h_img"]
        if w * h > best_px:
            best_px, iw, ih = w * h, w, h

    # fragment-level median line height, from retained lines where we have them
    heights = [r["height_px"] for r in tables["lines"]
               if r["height_px"] == r["height_px"] and r["in_text_region"] is not False]
    if not heights:
        heights = [r["height_px"] for r in tables["lines"] if r["height_px"] == r["height_px"]]
    median_lh = float(np.median(heights)) if heights else float("nan")

    if heights:
        patch_px = int(round(params["patch_lines"] * median_lh))
        for st in states:
            try:
                rows, capb = _patches_for_image(fragment_id, st, patch_px, params)
            except Exception as e:
                diagnostics.append(("patches", st["name"], f"{type(e).__name__}: {e}"))
                continue
            tables["patches"].extend(rows)
            if capb:
                diagnostics.append(("cap", st["name"], "max_patches_per_image cap bound"))

    n_lines = len(tables["lines"])
    in_tr = [r["in_text_region"] for r in tables["lines"]]
    n_lines_tr = sum(1 for v in in_tr if v is True) if any(v is not None for v in in_tr) else None
    c_tr = [r["in_text_region"] for r in tables["components"]]
    n_comp_tr = sum(1 for v in c_tr if v is True) if any(v is not None for v in c_tr) else None

    info = {
        "n_images": len(paths),
        "n_regions": len(tables["regions"]),
        "n_lines": n_lines,
        "n_lines_in_text_region": n_lines_tr,
        "n_components": len(tables["components"]),
        "n_components_in_text_region": n_comp_tr,
        "n_patches": len(tables["patches"]),
        "median_line_height_px": median_lh,
        "image_w": iw, "image_h": ih,
    }
    return tables, info, diagnostics
