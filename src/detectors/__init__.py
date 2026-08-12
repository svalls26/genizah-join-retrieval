"""Detector plugins.

Only the detector used by the proposed final system is included here.

  kraken (multi-table)
      exposes detect_fragment() and is driven by detect_kraken.py, which writes
      regions / lines / components / patches per fragment. Patch size depends on
      the FRAGMENT's median line height, so it cannot be a per-image interface.

`detectors.kraken` does not shadow the installed `kraken` package: absolute
imports inside it resolve to site-packages.

The exploratory detectors of the pilot study (global_cc, kraken_cc, patch_line)
and the legacy single-table REGISTRY interface are not part of the proposed
system and are omitted from this repository.
"""
from . import kraken  # noqa: F401

__all__ = ["kraken"]
