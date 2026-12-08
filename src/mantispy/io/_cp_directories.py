"""Read several CellProfiler exports, such as the one directory per site a pooled screen writes, into one profile."""

from __future__ import annotations

import importlib.util
import tempfile
from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd
from anndata import AnnData

from mantispy._core._objects import Omissions, candidate_roots, categorical_annotation, replaced_means
from mantispy._core._reduce import get_matrix
from mantispy._core.frames import as_frame
from mantispy._core.logging import get_logger
from mantispy._core.provenance import record_params
from mantispy.io._cellprofiler import _kind, _profile, _read_tables


def _rolled_objects(var: pd.DataFrame) -> set[str]:
    """The objects rolled up into the root in `var`."""
    return set(var.loc[var["aggregation"].notna(), "object"]) if "aggregation" in var else set()


def _counted_without_table(part: AnnData, rolled: set[str]) -> set[str]:
    """The `rolled` objects `part` holds no roll-up of although its image table does not count 0 of them."""
    images = part.uns["mantispy"]["image_table"]
    return {
        name
        for name in rolled - _rolled_objects(as_frame(part.var))
        if f"Count_{name}" not in images or (images[f"Count_{name}"] != 0).any()
    }


def _owner(column: str, objects: set[str]) -> str | None:
    """The object of `objects` an ``obs`` column belongs to, the longest name first (``Foci_NonCellEdge`` before ``Foci``)."""
    return max((name for name in objects if column.startswith(f"{name}_")), key=len, default=None)


def _counted(column: str, rolled: set[str], absent: set[str]) -> bool:
    """Whether `column` belongs to a rolled-up object whose table was exported, so that lacking it means none of them."""
    owner = _owner(column, rolled)
    return owner is not None and owner not in absent


def _labels(paths: Sequence[Path]) -> list[str]:
    """A name for each of `paths`, its own name or, where two share it, as many of its last parts as tell them apart."""
    for depth in range(1, max(len(path.parts) for path in paths) + 1):
        labels = ["/".join(path.parts[-depth:]) for path in paths]
        if len(set(labels)) == len(labels):
            return labels
    return [str(path) for path in paths]


def _conform(
    adata: AnnData, var: pd.DataFrame, dtypes: Mapping[str, Any], rolled: set[str], absent: set[str]
) -> AnnData:
    """`adata` with the features of `var` and the ``obs`` columns of `dtypes`, in their order.

    A roll-up count it lacks is 0, as is an integer ``obs`` column of a rolled-up object, such as the number of distinct barcodes; any other is missing.
    Everything of the objects in `absent` is missing, as their table was not exported.
    """
    columns = adata.var_names.get_indexer(var.index)
    counts = (var["aggregation"] == "count").to_numpy() if "aggregation" in var else np.zeros(len(var), dtype=bool)
    counts = counts & ~var["object"].isin(absent).to_numpy()
    X = np.where(counts, 0.0, np.nan)[None, :].repeat(adata.n_obs, axis=0)
    X[:, columns >= 0] = get_matrix(adata)[:, columns[columns >= 0]]
    obs = as_frame(adata.obs)
    added = {
        column: pd.Series(
            0 if pd.api.types.is_integer_dtype(dtype) and _counted(column, rolled, absent) else None,
            index=obs.index,
            dtype=dtype,
        )
        for column, dtype in dtypes.items()
        if column not in obs
    }
    obs = pd.concat([obs, pd.DataFrame(added, index=obs.index)], axis=1)[list(dtypes)]
    nullable = {column: dtype for column, dtype in dtypes.items() if isinstance(dtype, pd.Int64Dtype | pd.BooleanDtype)}
    obs = obs.astype(nullable)
    return AnnData(X=X, obs=obs, var=var, uns=adata.uns)


def read_directories(
    paths: Sequence[Path],
    *,
    read: Mapping[str, Any],
    profile: Mapping[str, Any],
    params: Mapping[str, Any],
    skip_non_exports: bool,
    out: str | Path | None,
    images_only: bool = True,
) -> AnnData:
    """The profile of several exports, as :func:`~mantispy.io.read_cellprofiler` documents it.

    Each export is read and rolled up on its own, and either kept or, with `out`, written to a part file and dropped.
    Exports of image measurements only give one row per image when `images_only` allows it and no export has a root.
    The parts are then given the same features and ``obs`` columns and stacked once.
    """
    log = get_logger()
    root = profile["root"]
    target = Path(out) if out is not None else None
    if target is not None and target.suffix not in (".h5ad", ".zarr"):
        raise ValueError(f"out= must end in .h5ad or .zarr, got {target.name!r}")
    if target is not None and importlib.util.find_spec("dask") is None:
        raise ImportError("read_cellprofiler(out=...) needs dask; install it with pip install 'mantispy[lazy]'")
    if repeated := sorted({str(path) for path in paths if paths.count(path) > 1}):
        raise ValueError(f"{repeated} are listed more than once")
    if len(paths) > 1 and any(Path(file).is_absolute() for file in (read["files"] or {}).values()):
        raise ValueError("files= names a table inside each export; give names relative to the export, not a path")
    kinds: dict[Path, str] = {}
    others = []
    for path in paths:
        try:
            kinds[path] = _kind(path)
        except FileNotFoundError:
            others.append(str(path))
    if others and not skip_non_exports:
        raise FileNotFoundError(
            f"{len(others)} of {len(paths)} paths are not CellProfiler exports: {others}; "
            "pass skip_non_exports=True to skip them"
        )
    if others:
        log.info("skipped %d paths that are not CellProfiler exports: %s", len(others), others)
    if not kinds:
        raise FileNotFoundError(f"none of the {len(paths)} paths is a CellProfiler export")

    several = len(kinds) > 1
    labels = dict(zip(kinds, _labels(list(kinds)), strict=True))
    seen: dict[str, Path] = {}
    images: list[pd.DataFrame] = []
    parts: list[AnnData] = []
    image_only: list[AnnData] = []
    without_root: list[str] = []
    sources: list[str] = []
    candidates: set[str] = set()
    # What every export leaves out, logged once for the read rather than once per export.
    omissions = Omissions(root)
    # Rows the platemap does not name, counted over the read and logged once.
    unmatched: list[int] = [0, 0]
    files: list[Path] = []
    with (
        tempfile.TemporaryDirectory(dir=target.parent, prefix=f".{target.name}.")
        if target is not None
        else nullcontext(None)
    ) as scratch:
        for path, kind in kinds.items():
            label = labels[path]
            tables = _read_tables(path, kind, run=label if several else None, root=root, omissions=omissions, **read)
            image_table = next(iter(tables.values())).uns["mantispy"]["image_table"]
            for image_id in image_table.index:
                if (other := seen.setdefault(image_id, path)) != path:
                    raise ValueError(
                        f"{other} and {path} both hold the image {image_id!r}; read them separately, or give them "
                        "plate, well and site metadata that tell them apart"
                    )
            images.append(image_table)
            if list(tables) == ["Image"]:
                image_only.append(_profile(tables, unmatched=unmatched, **profile))
            elif root not in tables:
                without_root.append(label)
                candidates |= set(candidate_roots(tables))
            else:
                part = _profile(tables, omissions=omissions, unmatched=unmatched, **profile)
                if several and not profile["index_columns"]:
                    part.obs_names = [f"{label}:{name}" for name in part.obs_names]
                if scratch is not None:
                    files.append(Path(scratch) / f"{len(files)}.h5ad")
                    part.write_h5ad(files[-1])
                    # Only the annotation is kept; the matrix is on disk.
                    part = AnnData(obs=as_frame(part.obs), var=as_frame(part.var), uns=part.uns)
                parts.append(part)
                sources.append(label)
        omissions.log()
        if unmatched[0]:
            log.warning(
                "%d of %d rows have no row in the platemap, so they lack its columns", unmatched[0], unmatched[1]
            )
        if not parts and not image_only:
            raise ValueError(
                f"there is no {root!r} table in any of the {len(kinds)} exports; pass root= one of {sorted(candidates)}"
            )
        if not parts and not images_only:
            raise ValueError(
                f"there is no {root!r} table in any of the {len(kinds)} exports, of which {len(image_only)} hold image "
                "measurements only; leave root= out to read one row per image"
            )
        profile["exclude"].check()
        if profile["score"] is not None and parts and not omissions.scored:
            raise KeyError(
                f"score {profile['score']!r} is not a column of the objects rolled into {root} in any export"
            )
        if without_root and (parts or image_only):
            log.warning("found no %s in %s; their images are in uns['mantispy']['image_table']", root, without_root)
        if parts and image_only:
            log.info(
                "%d exports measure images only; their images are in uns['mantispy']['image_table']", len(image_only)
            )
        if not parts:
            parts = image_only
            if scratch is not None:
                files = [Path(scratch) / f"{position}.h5ad" for position in range(len(parts))]
                for part, file in zip(parts, files, strict=True):
                    part.write_h5ad(file)
        if (repeated := pd.Index(np.concatenate([part.obs_names for part in parts])).duplicated()).any():
            raise ValueError(f"{repeated.sum()} observations share an index; pass index_columns that identify them")

        variables = [as_frame(part.var) for part in parts]
        var = pd.concat(variables)
        var = var.loc[~var.index.duplicated()]
        rolled = _rolled_objects(var)
        absent = [_counted_without_table(part, rolled) for part in parts]
        if any(absent):
            gaps = "; ".join(
                f"{name} in {[source for source, names in zip(sources, absent, strict=True) if name in names]}"
                for name in sorted(set().union(*absent))
            )
            message = f"the image table counts objects whose table is not in the export: {gaps}"
            if profile["strict"]:
                raise ValueError(f"{message}; pass strict=False to give them NaN")
            log.warning("%s; their roll-ups are NaN there", message)
        # An export without a child keeps CellProfiler's own means of it, which the roll-up replaces in the others.
        var = var.loc[~replaced_means(var, profile["func"] or ())]
        var = categorical_annotation(var.copy(), variables)
        dtypes: dict[str, Any] = {}
        for part in parts:
            for column, dtype in as_frame(part.obs).dtypes.items():
                dtypes.setdefault(str(column), dtype)
        # A column some export lacks and cannot count as 0 holds missing values, which a plain integer or bool cannot.
        for column, dtype in dtypes.items():
            lacking = [gap for part, gap in zip(parts, absent, strict=True) if column not in part.obs]
            if lacking and pd.api.types.is_bool_dtype(dtype):
                dtypes[column] = pd.BooleanDtype()
            elif pd.api.types.is_integer_dtype(dtype) and any(not _counted(column, rolled, gap) for gap in lacking):
                dtypes[column] = pd.Int64Dtype()
        shell = AnnData(uns={"mantispy": {**parts[0].uns["mantispy"], "image_table": pd.concat(images)}})
        recorded = {**params, "root": root if parts is not image_only else None}
        record_params(shell, "read_cellprofiler", {"path": [str(path) for path in kinds], **recorded})
        if target is None:
            result = ad.concat(
                [_conform(part, var, dtypes, rolled, gap) for part, gap in zip(parts, absent, strict=True)],
                join="inner",
                merge="same",
            )
            result.uns = shell.uns
            return result
        for part, file, gap in zip(parts, files, absent, strict=True):
            if list(part.var_names) != list(var.index) or list(part.obs.columns) != list(dtypes) or any(absent):
                _conform(ad.read_h5ad(file), var, dtypes, rolled, gap).write_h5ad(file)
        return _write(files, target, var, dict(shell.uns))


def _write(files: Sequence[Path], out: Path, var: pd.DataFrame, uns: dict[str, Any]) -> AnnData:
    """Concatenate the part files into `out` once, write `var` and `uns` into it, and read it back lazily.

    ``concat_on_disk`` writes no ``uns``, and the parts share their features, so `var` is written once instead of being merged.
    """
    from anndata.experimental import concat_on_disk
    from anndata.io import write_elem

    from mantispy.io._profiles import read

    concat_on_disk([str(file) for file in files], out, join="inner")
    if out.suffix == ".zarr":
        import zarr

        group: Any = zarr.open_group(out, mode="a")
        context: Any = nullcontext(group)
    else:
        import h5py

        context = h5py.File(out, "a")
    with context as store:
        for key, value in (("var", var), ("uns", uns)):
            if key in store:
                del store[key]
            write_elem(store, key, value)
    return read(out, lazy=True)
