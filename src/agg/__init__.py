"""A4 — aggregation, normalisation and reranking.

Every fitted object (VLAD codebook, m-VLAD codebooks, PCA-whitener) takes
`fit_fold` as a REQUIRED argument and asserts it is the fitting fold. There is no
default. Fitting a codebook or a whitener on the same fragments a configuration
is later scored on is the single easiest way to manufacture a result that does
not survive contact with the test fold, and a keyword with a sensible-looking
default is exactly how that happens silently.
"""
from .core import (  # noqa: F401
    Chamfer, GeM, MVLAD, PCAWhiten, VLAD, chamfer_distance, gem_pool, krnn_rerank,
    l2_normalise, mean_pool, power_normalise, sgr_rerank,
)

__all__ = [
    "mean_pool", "gem_pool", "GeM", "VLAD", "MVLAD", "PCAWhiten",
    "power_normalise", "l2_normalise", "chamfer_distance", "Chamfer",
    "krnn_rerank", "sgr_rerank",
]
