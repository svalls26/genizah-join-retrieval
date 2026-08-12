"""Aggregation, normalisation and reranking primitives."""
from __future__ import annotations

import numpy as np

# The Genizah fitting fold, plus the one external dataset that has its own
# designated training split. Anything else is refused.
REQUIRED_FIT_FOLD = "train_fit"
# "def_train" is dataset_def's own train fold (splits.csv). It is added here
# rather than passing "train_fit" from that corpus, so the guard keeps telling
# the truth about WHICH fitting split an object was fitted on. The guard's
# purpose -- never fit on the slice being scored -- is unchanged: def_train is
# disjoint from dataset_def val and test.
ALLOWED_FIT_FOLDS = frozenset({"train_fit", "historical_wi_train", "def_train"})
EIGENVALUE_SHRINKAGE = 1e-3


def _assert_fit_fold(fit_fold: str):
    """Fitting must happen on a designated fitting split and nothing else."""
    if fit_fold not in ALLOWED_FIT_FOLDS:
        raise ValueError(
            f"fit_fold must be one of {sorted(ALLOWED_FIT_FOLDS)}, got "
            f"{fit_fold!r}. Codebooks and whiteners are fitted on the designated "
            "fitting split only; fitting on the slice a configuration is scored "
            "on inflates every metric downstream.")


# ---------------------------------------------------------------- normalise


def l2_normalise(X: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    X = np.asarray(X, dtype=np.float32)
    if X.ndim == 1:
        return X / max(float(np.linalg.norm(X)), eps)
    return X / np.maximum(np.linalg.norm(X, axis=-1, keepdims=True), eps)


def power_normalise(X: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    """Signed power normalisation, then global L2. Standard for VLAD: it damps
    the bursty dimensions that a few repeated visual words otherwise dominate."""
    X = np.asarray(X, dtype=np.float32)
    return l2_normalise(np.sign(X) * np.abs(X) ** alpha)


# ---------------------------------------------------------------- pooling


def mean_pool(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=np.float32)
    return X.mean(axis=0) if X.ndim == 2 and X.shape[0] else np.zeros(
        X.shape[-1] if X.ndim == 2 else 0, np.float32)


def gem_pool(X: np.ndarray, p: float = 4.6, eps: float = 1e-6) -> np.ndarray:
    """Generalised-mean pooling. p -> 1 is mean, p -> inf is max. Operates on
    non-negative magnitudes so fractional powers stay real."""
    X = np.asarray(X, dtype=np.float32)
    if X.ndim != 2 or X.shape[0] == 0:
        return np.zeros(X.shape[-1] if X.ndim == 2 else 0, np.float32)
    Xc = np.clip(X, eps, None)
    return (np.mean(Xc ** p, axis=0)) ** (1.0 / p)


class GeM:
    def __init__(self, p: float = 4.6):
        self.p = p

    def __call__(self, X):
        return gem_pool(X, self.p)


# ---------------------------------------------------------------- VLAD


def _cosine_kmeans(X: np.ndarray, k: int, seed: int, iters: int = 50):
    """Spherical k-means: inputs L2-normalised, assignment by cosine, centroids
    re-normalised each step. Equivalent to k-means on the unit sphere."""
    rng = np.random.default_rng(seed)
    X = l2_normalise(X)
    n = X.shape[0]
    if n <= k:
        C = np.zeros((k, X.shape[1]), np.float32)
        C[:n] = X
        if n < k:
            C[n:] = l2_normalise(rng.standard_normal((k - n, X.shape[1])))
        return l2_normalise(C)
    C = l2_normalise(X[rng.choice(n, size=k, replace=False)])
    prev = None
    for _ in range(iters):
        a = np.argmax(X @ C.T, axis=1)
        if prev is not None and np.array_equal(a, prev):
            break
        prev = a
        for j in range(k):
            m = a == j
            if m.any():
                C[j] = X[m].sum(axis=0)
            else:
                C[j] = X[rng.integers(0, n)]
        C = l2_normalise(C)
    return C


class VLAD:
    """VLAD with hard assignment, k=100 by default.

    Descriptor is the concatenation over centroids of the summed residual of the
    tokens assigned to that centroid, then intra-normalised per centroid block,
    then flattened. Inputs are L2-normalised first so assignment is cosine.
    """

    def __init__(self, k: int = 100, seed: int = 42, intra_normalise: bool = True):
        self.k = k
        self.seed = seed
        self.intra_normalise = intra_normalise
        self.centroids = None

    def fit(self, tokens: np.ndarray, fit_fold: str, max_tokens: int = 200_000):
        _assert_fit_fold(fit_fold)
        X = np.asarray(tokens, dtype=np.float32)
        if X.shape[0] > max_tokens:
            rng = np.random.default_rng(self.seed)
            X = X[rng.choice(X.shape[0], max_tokens, replace=False)]
        self.centroids = _cosine_kmeans(X, self.k, self.seed)
        return self

    def transform(self, tokens: np.ndarray) -> np.ndarray:
        if self.centroids is None:
            raise RuntimeError("VLAD.fit must be called before transform")
        X = l2_normalise(np.asarray(tokens, dtype=np.float32))
        D = self.centroids.shape[1]
        V = np.zeros((self.k, D), np.float32)
        if X.shape[0] == 0:
            return V.ravel()
        a = np.argmax(X @ self.centroids.T, axis=1)
        for j in np.unique(a):
            m = a == j
            V[j] = (X[m] - self.centroids[j]).sum(axis=0)
        if self.intra_normalise:
            V = V / np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-12)
        return V.ravel()


class MVLAD:
    """m-VLAD: m independent codebooks (different k-means seeds), their VLAD
    descriptors concatenated. Whitening is applied jointly to the concatenation
    by the caller, which is what makes the ensemble more than m copies."""

    def __init__(self, m: int = 5, k: int = 100, seed: int = 42):
        self.m = m
        self.k = k
        self.seed = seed
        self.vlads = [VLAD(k=k, seed=seed + 1000 * i) for i in range(m)]

    def fit(self, tokens, fit_fold: str, max_tokens: int = 200_000):
        _assert_fit_fold(fit_fold)
        for v in self.vlads:
            v.fit(tokens, fit_fold=fit_fold, max_tokens=max_tokens)
        return self

    def transform(self, tokens) -> np.ndarray:
        return np.concatenate([v.transform(tokens) for v in self.vlads])


# ---------------------------------------------------------------- PCA-whiten


class PCAWhiten:
    """PCA-whitening to `dim`, with eigenvalue shrinkage, followed by RE-L2.

    The re-normalisation after whitening is not cosmetic: whitening rescales
    every axis to unit variance and destroys the unit norm the similarity metric
    assumes. Skipping it costs up to ~10 mAP, and it is the step most often
    omitted.
    """

    def __init__(self, dim: int = 512, shrinkage: float = EIGENVALUE_SHRINKAGE):
        self.dim = dim
        self.shrinkage = shrinkage
        self.mean_ = None
        self.W_ = None

    def fit(self, X: np.ndarray, fit_fold: str):
        _assert_fit_fold(fit_fold)
        X = np.asarray(X, dtype=np.float32)
        self.mean_ = X.mean(axis=0, keepdims=True)
        Xc = X - self.mean_
        n_samp, n_feat = Xc.shape
        n = max(n_samp - 1, 1)
        if n_feat > n_samp:
            # VLAD descriptors are k*D = 102,400 wide; forming the covariance
            # would allocate 42 GB and segfault. With fewer samples than
            # features the economy SVD gives the same components in O(n^2 D).
            _, S, Vt = np.linalg.svd(Xc, full_matrices=False)
            w = (S ** 2) / n
            V = Vt.T
        else:
            cov = (Xc.T @ Xc) / n
            w, V = np.linalg.eigh(cov)
            order = np.argsort(w)[::-1]
            w, V = w[order], V[:, order]
        d = min(self.dim, V.shape[1])
        w, V = w[:d], V[:, :d]
        # Retained so the whitening spectrum can be reported. Previously these
        # were computed and discarded, so any caller asking for the eigenvalue
        # curve silently got nothing.
        self.eigenvalues_ = np.asarray(w, dtype=np.float64)
        self.W_ = (V / np.sqrt(np.maximum(w, 0.0) + self.shrinkage)[None, :]).astype(np.float32)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.W_ is None:
            raise RuntimeError("PCAWhiten.fit must be called before transform")
        X = np.asarray(X, dtype=np.float32)
        return l2_normalise((X - self.mean_) @ self.W_)   # RE-L2, always


# ---------------------------------------------------------------- Chamfer


def chamfer_distance(A: np.ndarray, B: np.ndarray, symmetric: bool = True) -> float:
    """Set-to-set: mean over A of the best cosine match in B (and vice versa).
    Returned as a DISTANCE (1 - similarity) so lower is closer."""
    A, B = l2_normalise(np.asarray(A, np.float32)), l2_normalise(np.asarray(B, np.float32))
    if A.size == 0 or B.size == 0:
        return 1.0
    S = A @ B.T
    d = 1.0 - float(S.max(axis=1).mean())
    if symmetric:
        d = 0.5 * (d + 1.0 - float(S.max(axis=0).mean()))
    return d


class Chamfer:
    def __init__(self, symmetric: bool = True):
        self.symmetric = symmetric

    def __call__(self, A, B):
        return chamfer_distance(A, B, self.symmetric)


# ---------------------------------------------------------------- reranking


def krnn_rerank(sim: np.ndarray, k: int = 2) -> np.ndarray:
    """k-reciprocal nearest-neighbour reranking.

    A candidate is boosted when the query is also among ITS top-k. Operates on a
    full similarity matrix and returns a reranked matrix.
    """
    S = np.asarray(sim, dtype=np.float32).copy()
    n = S.shape[0]
    Sd = S - np.eye(n, dtype=np.float32) * 1e6
    topk = np.argsort(-Sd, axis=1)[:, :k]
    inset = np.zeros((n, n), dtype=bool)
    rows = np.repeat(np.arange(n), k)
    inset[rows, topk.ravel()] = True
    recip = inset & inset.T
    return S + recip.astype(np.float32) * np.abs(S).max()


def sgr_rerank(sim: np.ndarray, k: int = 2, gamma: float = 0.1,
               iters: int = 1) -> np.ndarray:
    """Similarity-graph reranking: propagate similarity along a sparse kNN graph,
    S <- S + gamma * (A @ S) with A the row-normalised top-k adjacency."""
    S = np.asarray(sim, dtype=np.float32).copy()
    n = S.shape[0]
    Sd = S - np.eye(n, dtype=np.float32) * 1e6
    idx = np.argsort(-Sd, axis=1)[:, :k]
    A = np.zeros((n, n), dtype=np.float32)
    rows = np.repeat(np.arange(n), k)
    A[rows, idx.ravel()] = 1.0
    A /= np.maximum(A.sum(axis=1, keepdims=True), 1e-12)
    out = S
    for _ in range(iters):
        out = out + gamma * (A @ out)
    return out
