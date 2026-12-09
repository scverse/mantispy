"""CellProfiler's per-object tables."""

from __future__ import annotations

import pandas as pd

#: The columns that key a CellProfiler object.
KEYS = ("ImageNumber", "ObjectNumber")


def prefix_columns(frame: pd.DataFrame, obj: str) -> pd.DataFrame:
    """Prefix an object's columns with its name, leaving the join keys and metadata alone."""
    keep = (f"{obj}_", "Metadata_")
    return frame.rename(columns={c: c if c in KEYS or c.startswith(keep) else f"{obj}_{c}" for c in frame.columns})
