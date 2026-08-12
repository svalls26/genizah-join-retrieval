# Retrieving candidate joins in the Cairo Genizah

Code for the retrieval system described in Chapter 5 of the thesis: given a
manuscript fragment, rank every other fragment in the corpus by visual
similarity of the hand, so that a scholar can review candidate *joins* —
fragments belonging to the same original work.

The system is designed to retrieve **across holding institutions**. Fragments
are photographed by different libraries under different conditions, and a
descriptor that encodes those conditions will retrieve the library rather than
the hand. Every stage discards photographic context for that reason.

This repository contains the **proposed final system only**. Baselines,
ablations and the alternative unit granularities reported in the thesis are not
included (see [Scope](#scope)).

## Pipeline

Three stages, each runnable independently and each writing to its own store.

| stage | entry point | what it does |
|---|---|---|
| 1 — writing-unit extraction | `src/detect_kraken.py` | kraken baseline segmentation, per-line Sauvola ink localisation, furniture filtering, patch placement |
| 2 — token extraction | `src/extract_tokens2.py` | frozen DINOv3 ViT-L/16, layer 18, foreground token selection |
| 3 — descriptor and ranking | `src/s2_pipeline.py` | token PCA, VLAD encoding, PCA-whitening, cosine ranking |

### Stage 1 — writing-unit extraction

Text lines are located with kraken's neural baseline layout analysis, with text
direction `horizontal-rl` (Hebrew reads right to left; the default produces an
incorrect reading order). Ink is localised inside each line polygon by Sauvola
thresholding with a window of 0.3x that line's own measured height. Curatorial
furniture — mounts, labels, scale bars — is discarded by testing each baseline
against the detected text regions.

The writing is then decomposed into square patches at 50% overlap, kept only
when centred inside a text region and falling on ink. Patch side is **3x the
fragment's own median line height**, not a fixed size, because script scale
varies too widely across the collection for one size to serve; each patch is
then resized to 256x256.

**Segmentation model.** kraken's bundled default baseline model, `blla.mlmodel`,
used unmodified and with no fine-tuning — there is no Hebrew segmenter in the
kraken distribution. It is resolved at runtime from the installed package, so
the model is whatever ships with the pinned kraken version.

### Stage 2 — token extraction

Each patch is encoded by a frozen **DINOv3 ViT-L/16** and leaves as a 16x16 grid
of tokens. Features are read from **layer 18**, not the final block: layer 23 is
measurably the most position-contaminated, and layer 18 scores best among the
layers evaluated.

Only **foreground tokens** are retained — those whose 16x16 pixel region holds
at least ten ink pixels under the stage-1 masks. Blank tokens describe parchment
and capture conditions rather than the hand.

Since joins are asserted between classmarks, the retained tokens of all a
classmark's images (recto, verso, any further leaves) are pooled into one set.
Tokens are never averaged per image; averaging would collapse the distribution
the encoding models.

> **bfloat16 is mandatory.** DINOv3 overflows float16 in block 1 and returns
> all-NaN. The finiteness guard in the code is deliberate and must not be
> removed.

### Stage 3 — descriptor and ranking

Pooled tokens are reduced to 128 dimensions by PCA and encoded with **VLAD**
against a 16-centroid cosine k-means codebook, giving 2,048 dimensions. This is
power-normalised (alpha = 0.5), L2-normalised, and PCA-whitened to a final
**384-dimensional** descriptor. The corpus is ranked by cosine similarity.

The codebook and the two projections are the **only fitted components**, and all
are fitted on the training fold alone, so no centroid is placed to suit a
fragment on which retrieval is later scored. `agg/` enforces this: every fitted
object takes `fit_fold` as a required argument and asserts it.

VLAD, PCA-whitening and cosine k-means are implemented in `src/agg/` on **numpy
alone** — there is no scikit-learn dependency.

## Setup

Three environments, because the stages have incompatible requirements (stage 2
needs a CUDA build of PyTorch; stage 3 needs no PyTorch at all). Python 3.11.

```bash
python -m venv .venv-stage1 && .venv-stage1/bin/pip install -r requirements/stage1-segmentation.txt
python -m venv .venv-stage2 && .venv-stage2/bin/pip install -r requirements/stage2-features.txt
python -m venv .venv-stage3 && .venv-stage3/bin/pip install -r requirements/stage3-descriptor.txt
```

### Model weights

DINOv3 weights are **not distributed with this repository**. They are released
by Meta under the [DINOv3 Licence][dinov3-licence], which gates access and is
not an open source licence. Obtain
`facebook/dinov3-vitl16-pretrain-lvd1689m` yourself, accept the terms, and point
the code at your local copy:

```bash
export DINOV3_MODEL_DIR=/path/to/dinov3-vitl16
```

kraken's `blla.mlmodel` needs no separate download — it ships inside the kraken
package.

[dinov3-licence]: https://ai.meta.com/resources/models-and-libraries/dinov3-license/

### Paths

No absolute paths are baked into the code. All roots are environment variables
with repository-relative defaults:

| variable | default | holds |
|---|---|---|
| `GENIZAH_DATA_ROOT` | `./data` | corpus root |
| `GX_IMAGES_ROOT` | `$GENIZAH_DATA_ROOT/images` | source images |
| `GENIZAH_MODELS_ROOT` | `./models` | model weights |
| `DINOV3_MODEL_DIR` | `$GENIZAH_MODELS_ROOT/dinov3-vitl16` | DINOv3 checkpoint |
| `GENIZAH_DATASET_ROOT` | `./dataset` | `fragments.csv`, `groups.csv`, `splits.csv` |
| `GENIZAH_RUN_ROOT` | `./runs` | all stage outputs |
| `GX_DETECTIONS_ROOT` | `$GENIZAH_RUN_ROOT/detections` | stage-1 output read by stage 2 |
| `GENIZAH_TOKEN_TAG` | `proposed` | which stage-2 store stage 3 reads |

Nothing is written inside the source tree. Stage 1 writes
`$GENIZAH_RUN_ROOT/detections/kraken/`, stage 2 writes
`$GENIZAH_RUN_ROOT/embeddings_tokens/$GENIZAH_TOKEN_TAG/patches/`, and stage 3
writes `$GENIZAH_RUN_ROOT/descriptors/`. The `--tag` passed to
`extract_tokens2.py` must match `GENIZAH_TOKEN_TAG`; both default to
`proposed`.

## Running

Locally, per stage:

```bash
cd src
python detect_kraken.py   --shard 0 --nshards 1 --out-root ../runs
python extract_tokens2.py --stage fit     --tag proposed --crop 256 --rendering raw --grans patches --layers 18
python extract_tokens2.py --stage extract  --tag proposed --crop 256 --rendering raw --grans patches --layers 18 --shard 0 --nshards 1
python s2_pipeline.py --stage plan
python s2_pipeline.py --stage desc  --shard 0 --nshards 1
python s2_pipeline.py --stage score --fold test
```

On SLURM, templates are in `slurm/`. Set `--account`, point
`GENIZAH_PYTHON_STAGE{1,2,3}` at the three interpreters, and submit:

```bash
sbatch --array=0-15 --export=ALL,NSHARDS=16 slurm/stage1_detect.sbatch
sbatch --array=0-63 --export=ALL,STAGE=extract,NSHARDS=64 slurm/stage2_tokens.sbatch
sbatch --export=ALL,STAGE=score,FOLD=test slurm/stage3_descriptor.sbatch
```

Stage 1 and stage 2 are **resumable**: a fragment whose outputs already exist is
skipped, so requeueing a partly failed array is safe.

## Scope

Included: the proposed final system, end to end.

Not included, because they are not part of it:

- the three baselines (whole plate, blind grid, mean pooling);
- the alternative writing units (line windows, connected components);
- the exploratory detectors of the pilot study (`global_cc`, `kraken_cc`,
  `patch_line`) and the legacy single-table detector interface;
- the ablation sweeps (resolution x layer, greyscale, vocabulary count,
  foreground threshold, reranking, descriptor- and score-level fusion);
- dataset construction — the curated join dataset is assembled from the
  Princeton Geniza Project and Friedberg Genizah Project records plus two codex
  reconstructions, and is released separately.

## Reproducibility note

The final projection is an eigendecomposition (`np.linalg.eigh`) whose spectrum
is near-degenerate at the 384-dimension cut. Results are therefore sensitive to
the **LAPACK build** numpy links against: in our runs one configuration failed a
1e-6 reproduction check purely from a basis rotation between two nodes, with no
change to any input. Differences appeared only in ordering below rank 100 and
left every reported metric intact, but anyone reproducing these numbers exactly
should record their BLAS/LAPACK backend alongside the numpy version.

`SEED = 42` throughout (`src/common.py`), with cuDNN determinism enabled in
stage 1.

## Licence

**TODO — no licence chosen yet.** Until a `LICENSE` file is added this code is
"all rights reserved" by default, which will prevent others from using it. Note
that the DINOv3 weights carry Meta's own licence independently of whatever is
chosen here; that licence governs the weights, not this code.

## Citation

If this code is used, please cite the thesis. Method components carry their own
citations: kraken (Kiessling 2019), DINOv3 (Simeoni et al. 2025), VLAD (Jegou et
al. 2012), Sauvola thresholding (Sauvola and Pietikainen 2000).
