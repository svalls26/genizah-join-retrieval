#!/usr/bin/env python
"""Driver for the single-pass kraken detector.

    python detect_kraken.py --sample pilot_sample.csv --shard 0 --nshards 33

Writes, all under --out-root (default: the repo, which lives on RDS):

    detections/kraken/<fragment_id>/{regions,lines,components,patches}.parquet
    detections/kraken/_summary.parquet   _manifest.json   _errors.csv
    capture_conditions.parquet

Resumable (a fragment whose four parquets all exist is skipped), sharded, and
never raises on a per-fragment failure: the traceback goes to _errors.csv and the
fragment gets a summary row carrying the error string.

Startup time (imports + model load) is timed and reported separately from
per-fragment compute, because on this cluster the environment lives on RDS and a
cold node spent ~11 minutes I/O-blocked before doing any work.

NOTHING here writes an image. Detection persists geometry only.

The legacy detect.py is left untouched for global_cc, which is retained as a null
baseline.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    REPO_ROOT, SEED, fragment_images, write_atomic_parquet, write_manifest,
)
from detectors import kraken as kraken_det  # noqa: E402
from schema import coerce  # noqa: E402

FRAG_TABLES = ("regions", "lines", "components", "patches")


def fragment_dir(out_root: Path, fragment_id: str) -> Path:
    return Path(out_root) / "detections" / "kraken" / fragment_id


def detector_root(out_root: Path) -> Path:
    d = Path(out_root) / "detections" / "kraken"
    d.mkdir(parents=True, exist_ok=True)
    return d


def fragment_complete(out_root: Path, fragment_id: str) -> bool:
    d = fragment_dir(out_root, fragment_id)
    return all((d / f"{t}.parquet").exists() for t in FRAG_TABLES)


def run_fragment(fragment_id: str, params: dict, ctx: dict, out_root: Path,
                 startup_s: float):
    t0 = time.perf_counter()
    err, diagnostics = "", []
    tables = {t: [] for t in FRAG_TABLES}
    tables["capture"] = []
    info = {}
    try:
        paths = fragment_images(fragment_id)
        if not paths:
            raise FileNotFoundError(f"no readable images under images/{fragment_id}")
        tables, info, diagnostics = kraken_det.detect_fragment(
            fragment_id, paths, params, ctx)
    except Exception as e:
        err = f"{type(e).__name__}: {e}"
        diagnostics.append(("fragment", "", err))
        diagnostics.append(("traceback", "", traceback.format_exc()[-2000:]))
    compute_s = time.perf_counter() - t0

    d = fragment_dir(out_root, fragment_id)
    d.mkdir(parents=True, exist_ok=True)
    for t in FRAG_TABLES:
        write_atomic_parquet(coerce(tables.get(t, []), t), d / f"{t}.parquet")

    summary = {
        "fragment_id": fragment_id,
        "n_images": info.get("n_images", 0),
        "n_regions": info.get("n_regions", 0),
        "n_lines": info.get("n_lines", 0),
        "n_lines_in_text_region": info.get("n_lines_in_text_region"),
        "n_components": info.get("n_components", 0),
        "n_components_in_text_region": info.get("n_components_in_text_region"),
        "n_patches": info.get("n_patches", 0),
        "median_line_height_px": info.get("median_line_height_px"),
        "image_w": info.get("image_w"), "image_h": info.get("image_h"),
        "startup_s": round(startup_s, 3),
        "compute_s": round(compute_s, 3),
        "elapsed_s": round(compute_s, 3),
        "error": err,
    }
    err_rows = [{"fragment_id": fragment_id, "source_image": img,
                 "stage": stage, "error": str(msg)[:2000]}
                for stage, img, msg in diagnostics]
    return summary, tables.get("capture", []), err_rows


def finalize(out_root: Path):
    d = detector_root(out_root)
    parts = sorted(d.glob("_summary.shard*.parquet"))
    if parts:
        m = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
        m = m.drop_duplicates("fragment_id", keep="last").sort_values("fragment_id")
        write_atomic_parquet(coerce(m.to_dict("records"), "summary"), d / "_summary.parquet")
        print(f"  _summary.parquet <- {len(parts)} shard file(s), {len(m)} fragments")

    cparts = sorted(d.glob("_capture.shard*.parquet"))
    if cparts:
        c = pd.concat([pd.read_parquet(p) for p in cparts], ignore_index=True)
        c = c.drop_duplicates(["fragment_id", "source_image"], keep="last")
        c = c.sort_values(["fragment_id", "source_image"])
        write_atomic_parquet(coerce(c.to_dict("records"), "capture"),
                             Path(out_root) / "capture_conditions.parquet")
        print(f"  capture_conditions.parquet <- {len(c)} image rows")

    eparts = sorted(d.glob("_errors.shard*.csv"))
    cols = ["fragment_id", "source_image", "stage", "error"]
    if eparts:
        e = pd.concat([pd.read_csv(p) for p in eparts], ignore_index=True)
        e.to_csv(d / "_errors.csv", index=False)
        print(f"  _errors.csv <- {len(e)} row(s)")
    else:
        pd.DataFrame(columns=cols).to_csv(d / "_errors.csv", index=False)
        print("  _errors.csv <- 0 rows")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=Path, default=REPO_ROOT / "pilot_sample.csv")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None, help="smoke mode: at most N fragments")
    ap.add_argument("--out-root", type=Path, default=REPO_ROOT)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--finalize", action="store_true")
    ap.add_argument("--param", action="append", default=[])
    args = ap.parse_args()

    if args.finalize:
        finalize(args.out_root)
        return

    params = dict(kraken_det.DEFAULT_PARAMS)
    for kv in args.param:
        k, v = kv.split("=", 1)
        if k not in params:
            raise SystemExit(f"unknown param {k!r}")
        try:
            params[k] = json.loads(v)
        except json.JSONDecodeError:
            params[k] = v

    sample = pd.read_csv(args.sample).sort_values("fragment_id").reset_index(drop=True)
    frags = sample["fragment_id"].tolist()
    mine = [f for i, f in enumerate(frags) if i % args.nshards == args.shard]
    if args.limit:
        mine = mine[: args.limit]
    todo = [f for f in mine
            if args.overwrite or not fragment_complete(args.out_root, f)]

    run_id = (os.environ.get("SLURM_ARRAY_JOB_ID") or os.environ.get("SLURM_JOB_ID")
              or f"p{os.getpid()}")
    tag = f"{run_id}.{args.shard:03d}of{args.nshards:03d}"
    if args.limit:
        tag = f"smoke.{tag}"

    print(f"[kraken] shard {args.shard}/{args.nshards}: {len(mine)} assigned, "
          f"{len(mine)-len(todo)} already done, {len(todo)} to run", flush=True)

    t_start = time.perf_counter()
    ctx = kraken_det.build_context(params) if todo else {}
    startup_s = time.perf_counter() - t_start
    print(f"[kraken] startup {startup_s:.1f}s (device={ctx.get('device')}) "
          f"host={os.uname().nodename}", flush=True)

    d = detector_root(args.out_root)
    write_manifest(args.out_root, "kraken", {
        **params, "_sample": str(args.sample), "_shard": args.shard,
        "_nshards": args.nshards, "_limit": args.limit, "_seed": SEED,
        "_resolved_device": ctx.get("device"), "_seg_model_path": ctx.get("model_path"),
        "_startup_s": round(startup_s, 3),
    })

    summaries, captures, errors = [], [], []
    for i, fid in enumerate(todo, 1):
        s, cap, errs = run_fragment(fid, params, ctx, args.out_root, startup_s)
        summaries.append(s)
        captures.extend(cap)
        errors.extend(errs)
        print(f"  [{i}/{len(todo)}] {fid} reg={s['n_regions']} "
              f"lines={s['n_lines']}({s['n_lines_in_text_region']} in-region) "
              f"comp={s['n_components']} patch={s['n_patches']} "
              f"{s['compute_s']}s {s['error']}", flush=True)

    if summaries:
        write_atomic_parquet(coerce(summaries, "summary"), d / f"_summary.shard{tag}.parquet")
    if captures:
        write_atomic_parquet(coerce(captures, "capture"), d / f"_capture.shard{tag}.parquet")
    if errors:
        pd.DataFrame(errors).to_csv(d / f"_errors.shard{tag}.csv", index=False)

    tot = sum(s["compute_s"] for s in summaries)
    n_img = sum(s["n_images"] for s in summaries)
    print(f"[kraken] shard done: {len(summaries)} fragments, {n_img} images, "
          f"{len(errors)} log rows, startup {startup_s:.1f}s, "
          f"compute {tot:.1f}s ({tot/max(n_img,1):.2f}s/image)", flush=True)

    if args.nshards == 1:
        finalize(args.out_root)


if __name__ == "__main__":
    main()
