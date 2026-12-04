"""
rfsp_utils.py
-------------
Shared Random Forest Spatial Features (RFsp; Hengl et al., 2018) helper.
Replaces raw orthogonal (lat, lon) coordinates with continuous Euclidean/geographic
distances (km) to 5 regional Bangladesh anchor nodes, eliminating rectangular
axis-aligned tree-splitting artifacts in gridded 1 km / 30 m spatial products.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

RFSP_ANCHORS: dict[str, tuple[float, float]] = {
    "dist_nw_km": (25.63, 88.63),   # Dinajpur / Northwest dry zone
    "dist_ne_km": (24.90, 91.87),   # Sylhet / Northeast wet basin
    "dist_sw_km": (22.82, 89.55),   # Khulna / Southwest coastal delta
    "dist_se_km": (21.43, 92.00),   # Cox's Bazar / Southeast coast & hills
    "dist_dhk_km": (23.81, 90.41),  # Dhaka / Central alluvial basin
}

RFSP_COLS: list[str] = list(RFSP_ANCHORS.keys())


def add_rfsp_anchors(df: pd.DataFrame) -> pd.DataFrame:
    """Add 5 continuous regional anchor distances (km) from lat/lon columns."""
    lat_arr = df["lat"].to_numpy(dtype=np.float64)
    lon_arr = df["lon"].to_numpy(dtype=np.float64)
    for col, (alat, alon) in RFSP_ANCHORS.items():
        df[col] = np.sqrt(((lat_arr - alat) * 111.0) ** 2 + ((lon_arr - alon) * 102.0) ** 2)
    return df
