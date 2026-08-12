#!/usr/bin/env python
"""Stage 2 results on dataset_def, sharded into jobs of at most one hour.

WHY SHARDED. A single job reading the whole 97 GB token store needed a 2-5 h
walltime, and on a partition with ~490 pending jobs anything that long falls out
of backfill range -- the 5 h version was scheduled three days out. Work that
fits in an hour slots into gaps constantly. So the same computation runs as:

    plan   one job    fragment -> shard assignment, and fit the NATIVE codebooks
    desc   array      descriptors for this task's shards, all configs at once
    score  one job    merge, whiten on train only, score val

Each stage is bounded well under an hour and the array width sets the rest.

WHY THE PLAN STAGE EXISTS. A fragment can appear in more than one store (it may
have been re-extracted), and scoring must count it once. Deciding that inside
each array task would give different answers depending on which shards a task
happened to hold. So the assignment is computed ONCE, deterministically, and
written to plan.parquet; every task then emits only the fragments assigned to
it. Without this the merge would silently double-count.

THE CODEBOOK AND WHITENER are fitted on the training fold alone. Nothing is
ever fitted on val or test.

Writes only into $GENIZAH_RUN_ROOT/descriptors/.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent
MC = Path(os.environ.get("GENIZAH_RUN_ROOT", str(REPO.parent / "runs")))
DEF = Path(os.environ.get("GENIZAH_DATASET_ROOT", str(REPO.parent / "dataset")))
OUT = MC / "descriptors"
sys.path.insert(0, str(REPO))

from agg import VLAD, l2_normalise, power_normalise      # noqa: E402
from agg.core import PCAWhiten                           # noqa: E402
from common import SEED                                  # noqa: E402

T_FG, KS, PCA_DIM = 10, (16, 32, 64, 100), 384
FIT_TOKENS = 2_000_000

# The stage-2 token store, named by the --tag given to extract_tokens2.py.
# A list, because a corpus harvested in several passes yields one store per
# pass; shard_list() walks them in a fixed order so sharding stays stable.
TOKEN_TAG = os.environ.get("GENIZAH_TOKEN_TAG", "proposed")
STORES = [(TOKEN_TAG, MC / "embeddings_tokens" / TOKEN_TAG / "patches")]


def shard_list():
    """Every (store, index path), in a fixed order so sharding is stable."""
    out = []
    for sname, sdir in STORES:
        if sdir.is_dir():
            for ip in sorted(sdir.glob("*_index.parquet")):
                npy = ip.parent / ("L18_%s.npy" % ip.name.replace("_index.parquet", ""))
                if npy.exists():
                    out.append((sname, ip, npy))
    return out


def folds():
    G = pd.read_csv(DEF / "groups.csv", dtype=str).fillna("")
    SP = pd.read_csv(DEF / "splits.csv", dtype=str).fillna("")
    fo = dict(zip(SP.group_id, SP.fold))
    gmap = dict(zip(G.fragment_id, G.group_id))
    return gmap, {f: fo.get(g, "") for f, g in gmap.items()}


# ------------------------------------------------------------------- plan
def stage_plan():
    OUT.mkdir(parents=True, exist_ok=True)
    want = set(pd.read_csv(DEF / "fragments.csv", dtype=str).fragment_id)
    gmap, ff = folds()
    train = {f for f in want if ff.get(f) == "train"}
    sh = shard_list()
    print("shards: %d" % len(sh))

    owner, rows = {}, []
    for si, (sname, ip, _) in enumerate(sh):
        try:
            fid = pd.read_parquet(ip, columns=["fragment_id"]).fragment_id.astype(str)
        except Exception as e:
            print("  skip %s: %s" % (ip.name, e))
            continue
        for f in pd.unique(fid):
            if f in want and f not in owner:
                owner[f] = si
                rows.append((f, si, sname, ip.name))
        print("  %-13s %-32s cum fragments %d" % (sname, ip.name, len(owner)), flush=True)
    P = pd.DataFrame(rows, columns=["fragment_id", "shard", "store", "index"])
    P.to_parquet(OUT / "plan.parquet", index=False)
    print("\nassigned %d fragments over %d shards" % (len(P), P.shard.nunique()))

    # ---- native codebooks, fitted on TRAIN-fold tokens only --------------
    rng = np.random.default_rng(SEED)
    per = max(1, FIT_TOKENS // max(1, len(sh)))
    pool, got = [], 0
    for si, (sname, ip, npy) in enumerate(sh):
        if got >= FIT_TOKENS:
            break
        mine = set(P[P.shard == si].fragment_id) & train
        if not mine:
            continue
        ix = pd.read_parquet(ip, columns=["fragment_id", "ink_count"])
        fid = ix.fragment_id.astype(str).to_numpy()
        keep = np.isin(fid, list(mine)) & (ix.ink_count.to_numpy() >= T_FG)
        idx = np.flatnonzero(keep)
        if not len(idx):
            continue
        take = min(len(idx), per)
        pick = np.sort(rng.choice(idx, take, replace=False))
        A = np.load(npy, mmap_mode="r")
        pool.append(np.asarray(A[pick], np.float32))
        got += take
        del A
        print("  fit pool %-13s +%7d  (%d)" % (sname, take, got), flush=True)
    T = np.concatenate(pool)
    print("native codebook fitting pool: %s train-fold tokens" % format(len(T), ","))
    for k in KS:
        bk = VLAD(k=k, seed=SEED).fit(T, fit_fold="def_train")
        np.save(OUT / ("cb_native_k%d.npy" % k), bk.centroids)
        print("  fitted native k=%d" % k, flush=True)
    print("plan stage done")


def load_books():
    books, mp_books = {}, {}
    for regime in ("native",):
        for k in KS:
            p = OUT / ("cb_native_k%d.npy" % k)
            if not p.exists():
                continue
            bk = VLAD(k=k, seed=SEED)
            bk.centroids = np.load(p)
            lab = "%s k=%d token-level" % (regime, k)
            books[lab] = bk
            if k == 16:
                mp_books["%s k=%d mean-pooled" % (regime, k)] = bk
    return books, mp_books


# -------------------------------------------------------------------- desc
def stage_desc(shard, nshards):
    P = pd.read_parquet(OUT / "plan.parquet")
    sh = shard_list()
    mine = [i for i in range(len(sh)) if i % nshards == shard]
    books, mp_books = load_books()
    print("task %d/%d: %d shards, %d token-level + %d mean-pooled configs"
          % (shard, nshards, len(mine), len(books), len(mp_books)), flush=True)

    acc = {lab: ([], []) for lab in list(books) + list(mp_books)}
    for si in mine:
        sname, ip, npy = sh[si]
        own = set(P[P.shard == si].fragment_id)
        if not own:
            continue
        ix = pd.read_parquet(ip, columns=["fragment_id", "unit_id", "ink_count"])
        fid = ix.fragment_id.astype(str).to_numpy()
        keep = np.isin(fid, list(own)) & (ix.ink_count.to_numpy() >= T_FG)
        idx = np.flatnonzero(keep)
        if not len(idx):
            continue
        A = np.load(npy, mmap_mode="r")
        Tk = np.asarray(A[idx], np.float32)
        del A
        f_, u_ = fid[idx], ix.unit_id.to_numpy()[idx]
        o = np.argsort(f_, kind="stable")
        f_, u_, Tk = f_[o], u_[o], Tk[o]
        bd = np.flatnonzero(np.r_[True, f_[1:] != f_[:-1], True])
        for a, b in zip(bd[:-1], bd[1:]):
            sub = Tk[a:b]
            if not len(sub):
                continue
            f = f_[a]
            for lab, bk in books.items():
                acc[lab][0].append(f)
                acc[lab][1].append(power_normalise(bk.transform(sub), 0.5))
            if mp_books:
                uu = u_[a:b]
                ou = np.argsort(uu, kind="stable")
                uu, ss = uu[ou], sub[ou]
                ub = np.flatnonzero(np.r_[True, uu[1:] != uu[:-1], True])
                mp = l2_normalise(np.stack([ss[i:j].mean(0)
                                            for i, j in zip(ub[:-1], ub[1:])]))
                for lab, bk in mp_books.items():
                    acc[lab][0].append(f)
                    acc[lab][1].append(power_normalise(bk.transform(mp), 0.5))
        print("  %-13s %-32s %8d tokens, %4d fragments"
              % (sname, ip.name, len(Tk), len(bd) - 1), flush=True)

    d = OUT / "parts"
    d.mkdir(exist_ok=True)
    for lab, (ids, X) in acc.items():
        if not X:
            continue
        tag = lab.replace(" ", "_").replace("=", "")
        np.save(d / ("%s__%03d_ids.npy" % (tag, shard)), np.array(ids))
        np.save(d / ("%s__%03d_X.npy" % (tag, shard)), np.stack(X).astype(np.float32))
    print("wrote %d config parts for task %d" % (len(acc), shard))


# ------------------------------------------------------------------- score
def stage_score(eval_fold="val"):
    """Score one fold. Default val.

    TEST IS SCORED ON EXPLICIT REQUEST ONLY (--fold test), never as a side
    effect. The discipline: every selection decision -- k, regime, aggregation,
    m -- is made on val; test is scored once, at the frozen configuration, and
    the number reported is the number obtained. Running test repeatedly while
    the configuration is still moving converts it into a second validation fold
    and forfeits the "untouched test" claim the thesis makes. The gallery is
    still the FULL corpus regardless of which fold supplies the queries --
    holding the gallery fixed is what keeps folds comparable.
    """
    F = pd.read_csv(DEF / "fragments.csv", dtype=str).fillna("")
    gmap, ff = folds()
    want = set(F.fragment_id)
    train = {f for f in want if ff.get(f) == "train"}
    val = {f for f in want if ff.get(f) == eval_fold}
    members = defaultdict(set)
    for f in want:
        if gmap.get(f):
            members[gmap[f]].add(f)
    inst = {r.fragment_id: ("" if not isinstance(r.institution, str)
                            else r.institution.split(" (")[0].strip())
            for r in F.itertuples(index=False)}

    d = OUT / "parts"
    tags = sorted({p.name.split("__")[0] for p in d.glob("*_ids.npy")})
    print("configurations found: %d" % len(tags))
    results, spectra = [], {}
    for tag in tags:
        ids = np.concatenate([np.load(p, allow_pickle=True)
                              for p in sorted(d.glob("%s__*_ids.npy" % tag))])
        X = np.concatenate([np.load(p) for p in sorted(d.glob("%s__*_X.npy" % tag))])
        _, u = np.unique(ids, return_index=True)
        ids, X = ids[np.sort(u)], X[np.sort(u)]
        fit_rows = np.isin(ids, list(train))
        pw = PCAWhiten(dim=PCA_DIM).fit(
            X[fit_rows], fit_fold="def_train" if regime == "native" else "train_fit")
        if getattr(pw, "eigenvalues_", None) is not None:
            spectra[tag] = [float(v) for v in pw.eigenvalues_]
        Z = l2_normalise(pw.transform(X).astype(np.float32))
        pos = {f: (members[gmap[f]] - {f}) for f in ids if gmap.get(f)}
        mask = np.isin(ids, np.array(sorted(val)))
        vi, vX = ids[mask], Z[mask]
        ipos = {f: i for i, f in enumerate(vi.tolist())}

        def run(qs, stratum):
            aps, h1, r100 = [], [], []
            for f in qs:
                p = pos.get(f)
                if not p:
                    continue
                sim = vX @ vX[ipos[f]]
                sim[ipos[f]] = -np.inf
                rel = np.isin(vi[np.argsort(-sim)], list(p))
                n = rel.sum()
                if n == 0:
                    continue
                c = np.cumsum(rel)
                aps.append(float(((c / np.arange(1, len(rel) + 1)) * rel).sum() / n))
                h1.append(float(rel[0]))
                r100.append(float(rel[:100].sum() / n))
            if not aps:
                return
            a = np.array(aps)
            rng = np.random.default_rng(SEED)
            bs = a[rng.integers(0, len(a), size=(1000, len(a)))].mean(axis=1)
            lo, hi = np.percentile(bs, [2.5, 97.5])
            results.append(dict(config=tag, stratum=stratum, n=len(aps),
                                map=float(a.mean()), lo=float(lo), hi=float(hi),
                                hit1=float(np.mean(h1)), r100=float(np.mean(r100))))
            print("  %-38s %-18s n=%5d mAP %.4f [%.4f,%.4f] hit@1 %.4f"
                  % (tag, stratum, len(aps), a.mean(), lo, hi, np.mean(h1)), flush=True)

        def xinst(f):
            a = inst.get(f, "")
            return any(inst.get(p, "") and a and inst.get(p) != a
                       for p in pos.get(f, ()))

        run(list(vi), "all")
        run([f for f in vi if xinst(f)], "cross-institution")
        run([f for f in vi if not xinst(f)], "same-institution")
        del X, Z

    suffix = "" if eval_fold == "val" else "_" + eval_fold
    pd.DataFrame(results).to_csv(OUT / ("stage2_def_results%s.csv" % suffix),
                                 index=False)
    json.dump(spectra, open(OUT / ("stage2_def_whiten_spectrum%s.json" % suffix), "w"))
    print("\nwrote stage2_def_results%s.csv (%d rows)" % (suffix, len(results)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["plan", "desc", "score"])
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--fold", default="val", choices=["val", "test", "benchmark"])
    a = ap.parse_args()
    {"plan": lambda: stage_plan(),
     "desc": lambda: stage_desc(a.shard, a.nshards),
     "score": lambda: stage_score(a.fold)}[a.stage]()
