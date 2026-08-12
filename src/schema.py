"""Table schemas for the single-pass kraken detector.

Four granularities per image, all persisted, all joinable:

    regions     one row per blla text region
    lines       one row per baseline, with region_id FK and in_text_region flag
    components  one row per connected component, with line_id FK
    patches     one row per sliding window, derived from line geometry

`in_text_region` is deliberately NULLABLE with three states:
    True   baseline midpoint fell inside a detected text region
    False  it did not - the line is probably curatorial furniture
    null   blla returned no regions for this image, so the question is
           unanswered. Never silently coerced to True or False; a downstream
           filter that ignores the difference will be visibly wrong rather than
           quietly wrong.
"""
from __future__ import annotations

import pandas as pd

REGION_COLUMNS = [
    "fragment_id", "source_image", "region_id", "region_type",
    "polygon_json", "area_px", "area_frac",
]
REGION_DTYPES = {
    "fragment_id": "string", "source_image": "string", "region_id": "string",
    "region_type": "string", "polygon_json": "string",
    "area_px": "float64", "area_frac": "float32",
}

LINE_COLUMNS = [
    "fragment_id", "source_image", "line_id", "baseline_json", "polygon_json",
    "x", "y", "w", "h", "height_px", "reading_order", "region_id", "in_text_region",
]
LINE_DTYPES = {
    "fragment_id": "string", "source_image": "string", "line_id": "string",
    "baseline_json": "string", "polygon_json": "string",
    "x": "int32", "y": "int32", "w": "int32", "h": "int32",
    "height_px": "float32", "reading_order": "Int32",
    "region_id": "string", "in_text_region": "boolean",
}

COMPONENT_COLUMNS = [
    "fragment_id", "source_image", "component_id", "x", "y", "w", "h",
    "area_px", "aspect", "ink_ratio", "line_id", "line_height_px",
    "reading_order", "in_text_region",
]
COMPONENT_DTYPES = {
    "fragment_id": "string", "source_image": "string", "component_id": "string",
    "x": "int32", "y": "int32", "w": "int32", "h": "int32",
    "area_px": "int64", "aspect": "float32", "ink_ratio": "float32",
    "line_id": "string", "line_height_px": "float32",
    "reading_order": "Int32", "in_text_region": "boolean",
}

PATCH_COLUMNS = [
    "fragment_id", "source_image", "patch_id", "x", "y", "w", "h",
    "n_lines_intersected", "ink_ratio", "in_text_region",
]
PATCH_DTYPES = {
    "fragment_id": "string", "source_image": "string", "patch_id": "string",
    "x": "int32", "y": "int32", "w": "int32", "h": "int32",
    "n_lines_intersected": "int32", "ink_ratio": "float32",
    "in_text_region": "boolean",
}

CAPTURE_COLUMNS = [
    "fragment_id", "source_image", "image_w", "image_h", "megapixels",
    "mean_intensity", "std_intensity", "p05", "p50", "p95",
    "border_mean", "centre_mean", "border_centre_ratio", "dark_mount",
    "text_region_frac",
]
CAPTURE_DTYPES = {
    "fragment_id": "string", "source_image": "string",
    "image_w": "int32", "image_h": "int32", "megapixels": "float32",
    "mean_intensity": "float32", "std_intensity": "float32",
    "p05": "float32", "p50": "float32", "p95": "float32",
    "border_mean": "float32", "centre_mean": "float32",
    "border_centre_ratio": "float32", "dark_mount": "boolean",
    "text_region_frac": "float32",
}

KRAKEN_SUMMARY_COLUMNS = [
    "fragment_id", "n_images", "n_regions", "n_lines", "n_lines_in_text_region",
    "n_components", "n_components_in_text_region", "n_patches",
    "median_line_height_px", "image_w", "image_h",
    "startup_s", "compute_s", "elapsed_s", "error",
]
KRAKEN_SUMMARY_DTYPES = {
    "fragment_id": "string", "n_images": "int32", "n_regions": "int64",
    "n_lines": "int64", "n_lines_in_text_region": "Int64",
    "n_components": "int64", "n_components_in_text_region": "Int64",
    "n_patches": "int64", "median_line_height_px": "float32",
    "image_w": "Int64", "image_h": "Int64",
    "startup_s": "float64", "compute_s": "float64", "elapsed_s": "float64",
    "error": "string",
}

TABLES = {
    "regions": (REGION_COLUMNS, REGION_DTYPES),
    "lines": (LINE_COLUMNS, LINE_DTYPES),
    "components": (COMPONENT_COLUMNS, COMPONENT_DTYPES),
    "patches": (PATCH_COLUMNS, PATCH_DTYPES),
    "capture": (CAPTURE_COLUMNS, CAPTURE_DTYPES),
    "summary": (KRAKEN_SUMMARY_COLUMNS, KRAKEN_SUMMARY_DTYPES),
}


def coerce(rows, table: str) -> pd.DataFrame:
    """Build a schema-exact frame from a list of dicts (possibly empty)."""
    cols, dtypes = TABLES[table]
    if not rows:
        return pd.DataFrame({c: pd.Series(dtype=dtypes[c]) for c in cols})
    df = pd.DataFrame(rows)
    for c in cols:
        if c not in df.columns:
            df[c] = None
    return df[cols].astype(dtypes)
