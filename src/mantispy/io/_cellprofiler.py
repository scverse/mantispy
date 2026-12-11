"""Read a CellProfiler export into one table per object, or into one profile."""

from __future__ import annotations

import re
import sqlite3
from collections.abc import Collection, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from anndata import AnnData

from mantispy._core._links import Findings, check, is_key, prepare
from mantispy._core._objects import (
    KEYS,
    ChannelFilter,
    Omissions,
    carriers,
    combine,
    prefix_columns,
    prefixed,
    profile_obs,
    statistics,
)
from mantispy._core._reduce import get_matrix
from mantispy._core.features import CHANNEL_BEARING_GROUPS, IDENTITY_GROUPS, parse_feature_names
from mantispy._core.frames import as_frame
from mantispy._core.logging import get_logger
from mantispy._core.plate import normalize_wells
from mantispy._core.provenance import record_params
from mantispy._core.schema import ValidationReport, make_image_id
from mantispy.io._cp_export import SQLITE_SUFFIXES, RawExport, export_prefix, extract_csv, extract_sqlite
from mantispy.io._export import _detect_layout, export_plate_dirs, is_export_plate_dir, read_cellprofiler_spatialdata
from mantispy.io._profiles import Unmatched, _index, from_dataframe, replace_sentinels

#: The columns that say where each image was loaded from; they belong to the image table, not to the objects.
FILE_PREFIXES = ("FileName_", "PathName_", "URL_")


def _is_file_column(column: str) -> bool:
    """Whether `column` locates an image file, as CellProfiler names it or as LoadData read it back as metadata."""
    return column.removeprefix("Metadata_Image_").startswith(FILE_PREFIXES)


#: Identity columns the Metadata module writes even when it extracted no value for them.
_IDENTITY = ("Metadata_Plate", "Metadata_Well", "Metadata_Site")


#: What follows the feature word of a channel-bearing group: ``Cycle01_DAPI_ConA`` of ``Cells_Correlation_K_Cycle01_DAPI_ConA``.
_CHANNEL_TAIL_RE = re.compile(rf"(?:^|_)(?:{'|'.join(sorted(CHANNEL_BEARING_GROUPS))})_[^_]+_(.+)$")


def infer_channels(image: pd.DataFrame, features: Sequence[str] = ()) -> list[str]:
    """Channel names, taken from the features and otherwise from the ``FileName_<channel>`` columns of `image`.

    A pipeline can load ``OrigDNA``, correct it with ``IllumDNA`` and measure the corrected image as ``DNA``, which the features name.

    Returns:
        The channels with an intensity feature, and the ``FileName_`` names another channel-bearing feature carries.
        Without an intensity feature, the ``FileName_`` names with ``Orig`` and ``Illum`` stripped unless a feature carries the name whole, outlines left out.
        An empty list when neither is present, so the parser infers them.
    """
    measured = {
        name.split("_Intensity_MeanIntensity_", 1)[1] for name in features if "_Intensity_MeanIntensity_" in name
    }
    names = {
        column.removeprefix("Image_").removeprefix("FileName_")
        for column in image.columns
        if column.removeprefix("Image_").startswith("FileName_")
    }
    if measured:
        # A pipeline can measure a channel by colocalization only; its image's file name then says where its name ends.
        tails = [f"_{match[1]}_" for feature in features if (match := _CHANNEL_TAIL_RE.search(feature))]
        return sorted(measured | {name for name in names - measured if any(f"_{name}_" in tail for tail in tails)})
    whole = {name for name in names if any(f"_{name}_" in f"{feature}_" for feature in features)}
    stripped = {name.removeprefix("Orig").removeprefix("Illum") for name in names - whole}
    return sorted(whole | {name for name in stripped if not name.endswith("Outlines")})


def _imported_image_columns(image: pd.DataFrame) -> pd.DataFrame:
    """`image` with the ``Image_`` columns of an earlier export that LoadData read back as metadata under their own names.

    The Advanced tutorial loads the ``Image.csv`` of an earlier run, so its ``Image_Metadata_BROAD_ID`` and ``Image_FileName_OrigER`` come back as ``Metadata_Image_Metadata_BROAD_ID`` and ``Metadata_Image_FileName_OrigER``.
    A copy of a column the image table already holds with the same values is dropped, and one with other values is kept as it is.
    """
    renames: dict[str, str] = {}
    copies: list[str] = []
    for column in (c for c in image.columns if c.startswith("Metadata_Image_")):
        name = column.removeprefix("Metadata_Image_")
        if name not in image.columns and name not in renames.values():
            renames[column] = name
        elif name in image.columns and image[name].astype(str).equals(image[column].astype(str)):
            copies.append(column)
    return image.drop(columns=copies).rename(columns=renames)


def _image_metadata(image: pd.DataFrame) -> pd.DataFrame:
    """``ImageNumber`` and the image metadata, ``Image_Metadata_`` read as ``Metadata_``."""
    renames = {
        c: "Metadata_" + c.removeprefix("Image_Metadata_") for c in image.columns if c.startswith("Image_Metadata_")
    }
    renames |= {c: c for c in image.columns if c.startswith("Metadata_") and not _is_file_column(c)}
    return image[["ImageNumber", *renames]].rename(columns=renames)


def _image_ids(metadata: pd.DataFrame, run: str | None) -> np.ndarray:
    """``Metadata_ImageID`` of each image, with `run` in it when no plate, well or site tells the runs of several exports apart."""
    ids = make_image_id(metadata.rename(columns={"ImageNumber": "Metadata_ImageNumber"}))
    if run is not None and not any(column in metadata for column in _IDENTITY):
        ids = np.array([f"{run}|{image_id}" for image_id in ids], dtype=object)
    return ids


#: Image columns that record how CellProfiler ran rather than what it measured, and which a spreadsheet export writes and a database export does not, or the other way round.
_IMAGE_BOOKKEEPING = (
    "Channel_",
    "ExecutionTime_",
    "Frame_",
    "Group_",
    "ImageSet_",
    "MD5Digest_",
    "ModuleError_",
    "Series_",
)


def _image_table(image: pd.DataFrame, metadata: pd.DataFrame, ids: np.ndarray) -> pd.DataFrame:
    """Every numeric measurement of each image, its object counts and file locations, keyed by ``Metadata_ImageID`` and carrying plate/well/site.

    The per-image means, medians and deviations of an object's measurements are left out, as the object's table holds them.
    A column of whole numbers is an integer column, as a spreadsheet and a database export of the same run give different types.
    The plate and well columns let :func:`~mantispy.pp.image_qc` threshold per plate instead of pooling every plate together.
    Every image is a row, including those in which no object was found.
    """
    per_object = tuple(
        f"{statistic}_{column.removeprefix('Count_')}_"
        for column in image.columns
        if column.startswith("Count_")
        for statistic in ("Mean", "Median", "StDev")
    )
    measured = [
        c
        for c in image.columns
        if _is_file_column(c)
        or (
            c != "ImageNumber"
            and pd.api.types.is_numeric_dtype(image[c])
            and not c.startswith(("Metadata_", *_IMAGE_BOOKKEEPING, *per_object))
        )
    ]
    table = image[measured].copy()
    whole = [
        c
        for c in measured
        if pd.api.types.is_float_dtype(table[c]) and table[c].notna().all() and (table[c] % 1 == 0).all()
    ]
    table[whole] = table[whole].astype("int64")
    # A location ExportToDatabase left empty reads as None, which h5ad cannot write in an object column.
    files = [c for c in measured if _is_file_column(c)]
    table[files] = table[files].astype("str")
    for column in _IDENTITY:
        if column in metadata:
            values = metadata[column].to_numpy()
            table[column] = normalize_wells(pd.Series(values)).to_numpy() if column == "Metadata_Well" else values
    table.index = pd.Index(ids.astype(str), name="Metadata_ImageID")
    return table


def _table(
    frame: pd.DataFrame,
    obj: str,
    metadata: pd.DataFrame,
    ids: pd.Series,
    *,
    measured: bool,
    channels: list[str] | None,
    sentinels: float | Collection[float] | None,
) -> AnnData:
    """One object table as an object-resolution AnnData, its links, centroid and other non-features in ``obs``."""
    frame = frame.rename(
        columns={
            c: f"Metadata_{c.removeprefix(f'{obj}_Parent_')}ObjectNumber"
            for c in frame.columns
            if c.startswith(f"{obj}_Parent_")
        }
    )
    # ExportToSpreadsheet can also copy the image metadata into the object tables, and merging both copies would suffix them _x/_y.
    if shared := [c for c in metadata.columns if c != "ImageNumber" and c in frame.columns]:
        get_logger().debug("%s are on both the %s and Image tables; keeping the Image value", shared, obj)
        frame = frame.drop(columns=shared)
    frame = frame.merge(metadata, on="ImageNumber", how="left", validate="m:1")
    added = {"Metadata_ImageID": frame["ImageNumber"].map(ids).to_numpy(), "Metadata_ObjectType": obj}
    # CellProfiler 4 writes centroids under AreaShape, older versions under Location.
    for axis in ("X", "Y"):
        for source in (f"{obj}_Location_Center_{axis}", f"{obj}_AreaShape_Center_{axis}"):
            if source in frame.columns:
                added[f"Metadata_Center_{axis}"] = frame[source].to_numpy()
                break
    # Added in one concat: inserting one column at a time into a wide table trips pandas' fragmentation warning.
    frame = pd.concat([frame, pd.DataFrame(added, index=frame.index)], axis=1)
    frame = frame.rename(columns={key: f"Metadata_{key}" for key in KEYS})
    numeric = frame.select_dtypes("number").columns
    identity = [c for c in numeric if c.startswith(tuple(f"{obj}_{group}_" for group in IDENTITY_GROUPS))]
    # A table of locations only, as an imported mask gives, keeps them in obs and has no feature.
    kept = identity if measured else [c for c in numeric if not c.startswith("Metadata_")]
    return from_dataframe(
        frame,
        metadata_columns=kept,
        channels=channels,
        sentinels=sentinels,
        keep_non_features=True,
        objects=(obj,),
        resolution="object",
    )


def _prepare_image(raw: RawExport) -> tuple[pd.DataFrame, list[str]]:
    """The image table with the columns LoadData read back under their own names, and the identity columns empty in every image, which it leaves out."""
    log = get_logger()
    if raw.renamed_image_number:
        log.info("kept the imported Metadata_ImageNumber as Metadata_ImportedImageNumber")
    image = _imported_image_columns(raw.image)
    if empty := [column for column in _IDENTITY if column in image and image[column].isna().all()]:
        log.info("%s are empty in every image and were left out", empty)
        image = image.drop(columns=empty)
    return image, empty


def _measured(
    prefixed: Mapping[str, Sequence[str]], image: pd.DataFrame, channels: Sequence[str] | None
) -> tuple[dict[str, bool], list[str] | None]:
    """Whether each table holds a measurement of its own, from its numeric columns prefixed with its name; and the channel vocabulary."""
    columns = [c for names in prefixed.values() for c in names]
    vocabulary = list(channels) if channels is not None else (infer_channels(image, columns) or None)
    measured = {
        name: bool(parse_feature_names(list(names), channels=vocabulary)["is_feature"].any())
        for name, names in prefixed.items()
    }
    return measured, vocabulary


def _finish(
    raw: RawExport,
    *,
    relations: Mapping[str, Mapping[str, str]] | None = None,
    channels: Sequence[str] | None = None,
    sentinels: float | Collection[float] | None = None,
    root: str | None = None,
    findings: Findings | None = None,
    run: str | None = None,
    source: str | None = None,
) -> dict[str, AnnData]:
    """Turn the tables of an export into one stamped AnnData per object, `source` naming its path in `findings`.

    The links are checked first, and the findings added to `findings`; a table with a link nothing classifies is left out.
    Without `findings`, an error raises here and the warnings are logged here; with it, an error returns no table.

    Raises:
        ValueError: The export measured objects in 3D, or without `findings`, the links have an error.
    """
    log = get_logger()
    image, empty = _prepare_image(raw)
    for name, frame in raw.objects.items():
        if "Location_Center_Z" in frame and (frame["Location_Center_Z"].fillna(0) != 0).any():
            raise ValueError(f"{name} was measured in 3D (Location_Center_Z is not 0); mantispy reads 2D exports only")

    # ExportToSpreadsheet can copy each image's file names and metadata into the object tables; the image table holds them.
    objects = {
        name: frame.drop(
            columns=[c for c in frame.columns if (c.startswith(FILE_PREFIXES) and c in image.columns) or c in empty]
        )
        for name, frame in raw.objects.items()
    }
    tables, relabels, unexported = prepare(objects, raw.pipeline)
    if empty_tables := sorted(set(raw.objects) - set(tables)):
        log.debug("left out %s, which hold no object", empty_tables)

    prefixed = {name: prefix_columns(frame, name) for name, frame in tables.items()}
    measured, vocabulary = _measured(
        {name: list(frame.select_dtypes("number").columns) for name, frame in prefixed.items()}, image, channels
    )
    report = check(
        tables,
        image,
        measured=measured,
        pipeline=raw.pipeline,
        relations=relations,
        relabels=relabels,
        unexported=unexported,
        relationships=raw.relationships,
        root=root,
    )
    gathered = findings or Findings(root)
    gathered.add(report, source, run)
    if findings is None:
        gathered.finish()
    if gathered.failed or report.graph is None:
        return {}
    links = report.graph.links
    # A copy that only carries a link adds nothing a profile can use, so it is not returned.
    hidden = set(carriers(links, measured))

    metadata = _image_metadata(image)
    ids = _image_ids(metadata, run)
    image_table = _image_table(image, metadata, ids)
    by_number = pd.Series(ids, index=metadata["ImageNumber"].to_numpy())
    result = {}
    for name, frame in prefixed.items():
        if name in hidden or name not in links:
            continue
        adata = _table(
            frame, name, metadata, by_number, measured=measured[name], channels=vocabulary, sentinels=sentinels
        )
        adata.uns["mantispy"]["links"] = dict(links[name])
        # One table shared by every object, not a copy each.
        adata.uns["mantispy"]["image_table"] = image_table
        result[name] = adata
    return result


def _check_path(path: Path) -> None:
    """Refuse a `path` that does not exist, or that is one table of an export rather than the export.

    Raises:
        FileNotFoundError: `path` does not exist, or is a ``.csv`` or ``.txt`` file.
    """
    if not path.exists():
        raise FileNotFoundError(f"{path} does not exist")
    if path.is_file() and path.suffix in (".csv", ".txt"):
        raise FileNotFoundError(f"{path} is one table of an export; pass the directory that holds it, {path.parent}")


def _kind(path: Path) -> str:
    """``"csv"`` or ``"sqlite"``: which export `path` holds.

    Raises:
        ValueError: `path` is an ExportForSpatialData export or a Cell Painting Gallery source, which read_cellprofiler reads only alone.
        FileNotFoundError: `path` is no export, does not exist, or is one table of an export.
    """
    _check_path(path)
    if export_prefix(path) is not None:
        return "csv"
    if _is_database(path) or (path.is_dir() and len(_databases(path)) == 1):
        return "sqlite"
    if path.is_dir() and (layout := _detect_layout(path)) is not None:
        alone = "on its own, without out=," if layout == "spatialdata" else "on its own,"
        raise ValueError(f"{path} is {_LAYOUTS[layout]}, which read_cellprofiler reads {alone} not in a list")
    found = sorted(p.name for p in path.iterdir())[:10] if path.is_dir() else []
    raise FileNotFoundError(
        f"{path} is not a CellProfiler export: no <prefix>Image.csv or Image.txt, and no SQLite database"
        + (f"; it holds {found}" if found else "")
    )


def _is_database(path: Path) -> bool:
    """Whether `path` is an SQLite database an ExportToDatabase run wrote: one with a ``Per_Image`` table."""
    if not path.is_file():
        return False
    with path.open("rb") as handle:
        if handle.read(16) != b"SQLite format 3\x00":
            return False
    connection = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)
    try:
        query = "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name GLOB '*Per_Image'"
        return connection.execute(query).fetchone() is not None
    except sqlite3.DatabaseError:
        return False
    finally:
        connection.close()


def _databases(directory: Path) -> list[Path]:
    """The ExportToDatabase databases in `directory`."""
    return sorted(p for p in directory.iterdir() if p.suffix in SQLITE_SUFFIXES and _is_database(p))


def _database(path: Path) -> Path:
    """`path`, or the one ExportToDatabase database in the directory `path`.

    Raises:
        FileNotFoundError: The directory holds no such database, or several.
    """
    if not path.is_dir():
        return path
    if export_prefix(path) is not None:
        raise FileNotFoundError(
            f"{path} is an ExportToSpreadsheet export; read it with mt.io.read_cellprofiler_csv or mt.io.read_cellprofiler"
        )
    if len(found := _databases(path)) != 1:
        raise FileNotFoundError(
            f"{path} holds {len(found)} ExportToDatabase databases ({[p.name for p in found]}); pass the one to read"
        )
    return found[0]


def read_cellprofiler_csv(
    path: str | Path,
    *,
    files: Mapping[str, str | Path] | None = None,
    relations: Mapping[str, Mapping[str, str]] | None = None,
) -> dict[str, AnnData]:
    """Read a directory an ``ExportToSpreadsheet`` run wrote into one table per object.

    The objects are those the ``Image`` table counts (``Count_<Object>``), so the relationship and experiment tables are not read as objects.
    A file holding every object in one table, which ExportToSpreadsheet writes with two header rows, is split into its objects.
    Tab-delimited ``.txt`` exports read like ``.csv`` ones.

    Each table is one row per object, stamped at object resolution, with the object's measurements in ``X`` and, in ``obs``, ``Metadata_ImageID``, ``Metadata_ObjectNumber``, the centroid as ``Metadata_Center_X``/``Metadata_Center_Y``, the number of each parent object as ``Metadata_<Parent>ObjectNumber`` and every column that is no measurement, such as the child counts and RelateObjects' ``Distance_`` to the parent.
    No row is left out: an object without a parent keeps a parent number of 0.
    ``uns["mantispy"]["links"]`` says what each link means, ``"compartment"``, ``"subset"``, ``"aggregate"`` or ``"carrier"``, as the module that made the object decides it: the pipeline text the export stores is read for it.
    An object FilterObjects relabels has no ``Parent_`` column, so it is linked by number to the objects the filter kept, as their compartment.
    Without the pipeline, only RelateObjects' columns and the cell, cytoplasm and nucleus compartments with equal counts are read by name.
    A table with a link nothing explains is left out, with one warning naming the `relations` that reads it.
    The links are checked first, as :func:`validate_links` checks them, and an error raises before any table is built.
    ``uns["mantispy"]["image_table"]``, one table the object tables share, holds each image's own numeric measurements, such as its quality, thresholds and object counts, and its file locations. Per-image statistics of object measurements are left out, as the object tables hold the objects themselves.
    A copy that only carries a link, such as the objects ResizeObjects writes or the children RelateObjects saves, is not returned; the link to it stays in ``obs`` and ``links`` of the tables that have one.
    An export of image measurements only, as a quality-control pipeline writes, or of images in which no object was found, gives one ``"Image"`` table of one row per image.

    Args:
        path: The export directory.
        files: Object tables under custom file names in `path`, by object name, for example ``{"Spots": "spots.csv"}``.
        relations: What a link means, by child and then by parent, for example ``{"Nucleoli": {"Nuclei": "aggregate"}}``.
            Needed for links the pipeline does not explain, and overrides it.

    Returns:
        One AnnData per object, keyed by the object's name.

    Raises:
        FileNotFoundError: `path` holds no ``Image.csv`` or ``Image.txt``, or a file of `files` does not exist.
        ValueError: A table repeats a column with different values, the export was measured in 3D, or the links have an error as :func:`validate_links` finds them.

    Examples:
        >>> import mantispy as mt
        >>> objects = mt.io.read_cellprofiler_csv("analysis/")  # doctest: +SKIP
        >>> objects["Nucleoli"].uns["mantispy"]["links"]  # doctest: +SKIP
        {'Nuclei': 'aggregate'}
    """
    return _read_tables(Path(path), "csv", files=files, relations=relations)


def read_cellprofiler_sqlite(
    path: str | Path, *, relations: Mapping[str, Mapping[str, str]] | None = None
) -> dict[str, AnnData]:
    """Read an SQLite database an ``ExportToDatabase`` run wrote into one table per object.

    The run may have written one table per object, or one ``Per_Object`` table that lines up every object by its number, which is split into the objects; a ``Per_Object`` view is not read, because it joins the objects on their number and loses those without a partner.
    A table-name prefix is found from the ``Per_Image`` table.
    Column names ExportToDatabase shortened to fit its limit are restored where exactly one full name shortens to them.
    The tables are then the same as :func:`read_cellprofiler_csv` gives for the same run.

    Args:
        path: The database, or a directory holding one.
        relations: What a link means, by child and then by parent, as for :func:`read_cellprofiler_csv`.

    Returns:
        One AnnData per object, keyed by the object's name.

    Raises:
        FileNotFoundError: The database holds no ``Per_Image`` table.
        ValueError: The export was measured in 3D, or the links have an error as :func:`validate_links` finds them.
    """
    return _read_tables(Path(path), "sqlite", relations=relations)


def _read_tables(
    path: Path,
    kind: str,
    *,
    files: Mapping[str, str | Path] | None = None,
    relations: Mapping[str, Mapping[str, str]] | None = None,
    channels: Sequence[str] | None = None,
    sentinels: float | Collection[float] | None = None,
    root: str | None = None,
    findings: Findings | None = None,
    run: str | None = None,
) -> dict[str, AnnData]:
    _check_path(path)
    if files and kind != "csv":
        raise ValueError(f"files= names the tables of a spreadsheet export, and {path} is an SQLite database")
    raw = extract_csv(path, files) if kind == "csv" else extract_sqlite(_database(path))
    if not any(len(frame) for frame in raw.objects.values()):
        return {"Image": _image_only(raw, channels, sentinels, run)}
    return _finish(
        raw,
        relations=relations,
        channels=channels,
        sentinels=sentinels,
        root=root,
        findings=findings,
        run=run,
        source=str(path),
    )


def _check_export(
    path: Path,
    kind: str,
    *,
    files: Mapping[str, str | Path] | None = None,
    relations: Mapping[str, Mapping[str, str]] | None = None,
    root: str | None = None,
) -> ValidationReport:
    """The findings of one export, read from its key columns alone."""
    raw = extract_csv(path, files, is_key) if kind == "csv" else extract_sqlite(_database(path), is_key)
    tables, relabels, unexported = prepare(raw.objects, raw.pipeline)
    headers = {name: raw.headers[name] for name in tables}
    measured, _ = _measured(
        {name: prefixed(columns, name) for name, columns in headers.items()},
        pd.DataFrame(columns=raw.headers.get("Image", [])),
        None,
    )
    return check(
        tables,
        raw.image,
        measured=measured,
        pipeline=raw.pipeline,
        relations=relations,
        columns=headers,
        relabels=relabels,
        unexported=unexported,
        relationships=raw.relationships,
        root=root,
    )


def _image_only(
    raw: RawExport,
    channels: Sequence[str] | None,
    sentinels: float | Collection[float] | None,
    run: str | None = None,
) -> AnnData:
    """An export of image measurements only, as one row per image stamped as ``tl.aggregate(by="Metadata_ImageID")`` stamps it."""
    image, _ = _prepare_image(raw)
    metadata = _image_metadata(image)
    ids = _image_ids(metadata, run)
    dropped = [
        c
        for c in image.columns
        if _is_file_column(c) or c.startswith(_IMAGE_BOOKKEEPING) or (c in metadata and c != "ImageNumber")
    ]
    frame = prefix_columns(image.drop(columns=dropped), "Image")
    identity = metadata.drop(columns="ImageNumber").assign(Metadata_ImageID=ids)
    frame = pd.concat([frame, identity], axis=1).rename(columns={"ImageNumber": "Metadata_ImageNumber"})
    numeric = [c for c in frame.select_dtypes("number").columns if not c.startswith("Metadata_")]
    vocabulary = list(channels) if channels is not None else (infer_channels(image, numeric) or None)
    features = parse_feature_names(numeric, channels=vocabulary)["is_feature"]
    adata = from_dataframe(
        frame,
        # Without a feature every column is metadata, and the table is read as metadata alone.
        metadata_columns=list(frame.columns) if not features.any() else (),
        channels=vocabulary,
        sentinels=sentinels,
        objects=("Image",),
        resolution="aggregate",
        grouped_by=["Metadata_ImageID"],
    )
    adata.obs_names = as_frame(adata.obs)["Metadata_ImageID"].astype(str).to_list()
    adata.uns["mantispy"]["links"] = {}
    adata.uns["mantispy"]["image_table"] = _image_table(image, metadata, ids)
    return adata


def _warn_featureless(root: str | None, kind: str | None) -> None:
    """Warn that a profile holds no feature, and say where the objects are."""
    if root is None:
        get_logger().warning("the export holds image metadata and no measurement; the metadata is in obs")
    else:
        get_logger().warning(
            "the %s profile holds no feature, as no object joined to it was measured; "
            "mt.io.read_cellprofiler_%s returns every object with its locations in obs",
            root,
            kind or "csv (or _sqlite)",
        )


def _profile(
    tables: dict[str, AnnData],
    *,
    root: str,
    func: Sequence[str] | None,
    platemap: str | Path | pd.DataFrame | None,
    index_columns: Sequence[str] | None,
    score: str | None = None,
    exclude: ChannelFilter,
    omissions: Omissions | None = None,
    unmatched: Unmatched | None = None,
) -> AnnData:
    """One export's tables as one profile: the image-only table without bookkeeping, or every root with its objects joined and rolled up."""
    if list(tables) == ["Image"]:
        adata = exclude.apply(tables["Image"])
        adata.obs = profile_obs(as_frame(adata.obs))
    else:
        adata = combine(tables, root, func=func, omissions=omissions, score=score, exclude=exclude)
    return _index(adata, platemap=platemap, index_columns=index_columns, unmatched=unmatched)


_LAYOUTS = {"spatialdata": "an ExportForSpatialData export", "gallery": "a Cell Painting Gallery source"}


def _gallery_plate(source: Path) -> tuple[str, str]:
    """The one batch and plate of a gallery source, from its ``workspace/analysis`` tree."""
    found = sorted((p.parent.name, p.name) for p in (source / "workspace/analysis").glob("*/*") if p.is_dir())
    if len(found) != 1:
        plates = [f"{batch}/{plate}" for batch, plate in found][:10]
        raise ValueError(
            f"{source} holds the analysis of {len(found)} plates ({plates}); pass the site directories of one, "
            "under workspace/analysis/<batch>/<plate>/analysis, as a list"
        )
    return found[0]


def _gallery_sites(source: Path) -> list[Path]:
    """The per-site ExportToSpreadsheet directories of the one plate of a gallery source.

    Raises:
        FileNotFoundError: The plate has no analysis directory, or none of its sites holds an ``Image.csv``.
    """
    batch, plate = _gallery_plate(source)
    analysis = source / "workspace/analysis" / batch / plate / "analysis"
    if not analysis.is_dir() or not (sites := sorted(p for p in analysis.iterdir() if p.is_dir())):
        raise FileNotFoundError(f"{source} holds no analysis of plate {plate} under {analysis}")
    if not any(export_prefix(site) is not None for site in sites):
        raise FileNotFoundError(
            f"the analysis directories of plate {plate} in {source} hold no Image.csv, so they are not whole "
            "ExportToSpreadsheet exports; read the cells from the images and outlines with "
            "mt.io.read_cellprofiler_gallery"
        )
    return sites


# The default of read_cellprofiler's func=, which an ExportForSpatialData export, already joined, does not take.
_DEFAULT_FUNC = ("count", "mean")


def _spatial_profile(
    path: Path,
    *,
    root: str,
    func: Sequence[str] | None,
    channels: Sequence[str] | None,
    sentinels: float | Collection[float] | None,
    unsupported: Mapping[str, Any],
) -> AnnData:
    """The cell table of an ExportForSpatialData export, as the profile, its feature names parsed where the export left them bare.

    Raises:
        ValueError: An option of `unsupported` is set, which this route cannot honour.
    """
    if given := [name for name, value in unsupported.items() if value]:
        raise ValueError(
            f"{path} is {_LAYOUTS['spatialdata']}, whose Cells table is already joined; {given} do not apply"
        )
    if root != "Cells":
        raise ValueError(
            f"{path} is {_LAYOUTS['spatialdata']}, which holds one table, of Cells; root={root!r} has none"
        )
    if func is not None:
        raise ValueError(
            f"{path} is {_LAYOUTS['spatialdata']}, whose Cells table is already joined; func= needs one table per object"
        )
    if not is_export_plate_dir(path) and len(plates := export_plate_dirs(path)) > 1:
        raise ValueError(f"{path} holds several plates; pass one plate folder, one of {[p.name for p in plates]}")
    sdata = read_cellprofiler_spatialdata(path)
    if "cells" not in sdata.tables:
        raise FileNotFoundError(f"no table for {root!r} in {path}: it holds no labelled cells")
    adata = sdata.tables["cells"].copy()
    adata.uns.pop("spatialdata_attrs", None)
    var = as_frame(adata.var)
    if "feature_group" not in var or var["feature_group"].isna().all():
        # The export sets the object off with __ (Cells__AreaShape_Area), where CellProfiler writes one _.
        names = [name.replace("__", "_", 1) for name in adata.var_names]
        parsed = parse_feature_names(names, channels=channels, convention="cellprofiler").set_axis(adata.var_names)
        annotation = [column for column in parsed.columns if column not in ("is_feature", "feature_kind")]
        adata.var = var.drop(columns=annotation, errors="ignore").join(parsed[annotation])
    if sentinels is not None:
        X = np.asarray(get_matrix(adata))
        adata.X = replace_sentinels(X if X.dtype.kind == "f" else X.astype(np.float64), sentinels)
    return adata


def read_cellprofiler(
    path: str | Path | Sequence[str | Path],
    *,
    root: str | None = None,
    func: str | Sequence[str] | None = _DEFAULT_FUNC,
    platemap: str | Path | pd.DataFrame | None = None,
    index_columns: Sequence[str] | None = None,
    channels: Sequence[str] | None = None,
    exclude_channels: str | Sequence[str] = (),
    sentinels: float | Collection[float] | None = None,
    relations: Mapping[str, Mapping[str, str]] | None = None,
    files: Mapping[str, str | Path] | None = None,
    strict: bool = False,
    score: str | None = None,
    skip_non_exports: bool = False,
    out: str | Path | None = None,
) -> AnnData:
    """Read a CellProfiler export, or several, into one profile, one row per `root` object.

    `path` is a directory an ``ExportToSpreadsheet`` run wrote or an SQLite database an ``ExportToDatabase`` run wrote; :func:`read_cellprofiler_csv` and :func:`read_cellprofiler_sqlite` describe how each is read.
    It can also be a Cell Painting Gallery source of one plate, whose per-site ``ExportToSpreadsheet`` directories under ``workspace/analysis`` are read as a list of exports, without loading an image.
    Or it can be one plate of an ``ExportForSpatialData`` run, which needs the ``images`` extra: the profile is then the cell table :func:`read_cellprofiler_spatialdata` reads, already joined, so `root` is ``"Cells"`` and `func` is not taken.
    The compartments of `root` (the objects one to one with it, such as the cytoplasm and nucleus of a cell) and its ancestors are joined onto it.
    Objects of which a root has several, such as the nucleoli of a nucleus, are rolled into it by :func:`~mantispy.tl.aggregate_objects` with `func`, and left out with one warning naming them when `func` is None.
    Every other object, and one with a link nothing explains unless it is `root`, is left out with one warning naming it.

    Several exports, such as the one directory per site a pooled screen writes, are read one at a time and stacked.
    A column one export lacks is missing there, or 0 for the roll-up count of an object it found none of.
    An export that found no object adds its images to the image table and no row.
    Without plate, well or site metadata the directory name enters ``Metadata_ImageID``; two exports holding the same image raise.

    Args:
        path: The export directory or database, or a list of them.
        root: The object one row of the profile is, ``"Cells"`` when left out.
            Left out, an export of image measurements only gives one row per image.
            :func:`validate_links` reads ``root=None`` as no root instead, and checks each link on its own.
        func: The statistics to roll the objects a root has several of into it with, from ``"count"``, ``"mean"``, ``"median"`` and ``"std"``.
            None leaves those objects out.
        platemap: A table, or a path to one, with a ``Metadata_Well`` column and optionally ``Metadata_Plate``, left-joined onto ``obs``.
        index_columns: ``obs`` columns joined with ``:`` into the observation index.
            Without them the index is the row number, after the directory name and ``:`` when `path` is a list.
        channels: Channel vocabulary passed to the feature-name parser.
            Read from the image table's ``FileName_`` columns and the intensity features when omitted.
        exclude_channels: Channels whose features are left out before any roll-up, by name or case-sensitive glob over the whole name, for example ``["Cycle*", "Barcodes_*", "Masked*", "CellOutlineImage", "WellEdgeDistance"]`` for the sequencing and helper images of PERISCOPE.
            A feature of two channels is left out when either matches; a feature without a channel in ``var`` stays, such as a count, a shape, or a measurement of an image the parser does not know as a channel.
        sentinels: Values in the feature matrix that stand for missing, replaced with NaN before any statistic is taken.
        relations: What a link means, by child and then by parent, as for :func:`read_cellprofiler_csv`.
        files: Object tables under custom file names in each export, by object name, for a spreadsheet export.
        strict: Raise instead of warning when rows link to no root or a root has no compartment, an object is not linked to `root`, the rows of an object differ from the image table's counts or a parent's count of its children from them, or an export lacks a table.
            A compartment row without a root is otherwise left out, and a root without a compartment gets NaN for its features.
        score: With `func`, a numeric ``obs`` column of a child, such as ``"Foci_Barcode_MatchedTo_Score"``, averaged over the children that made the unanimous call, as :func:`~mantispy.tl.aggregate_objects` does.
        skip_non_exports: Skip the paths of a list that are not CellProfiler exports, with one log line naming them, instead of raising.
        out: An ``.h5ad`` or ``.zarr`` path to write the profile to, one export at a time, for a screen that does not fit in memory.
            The profile is then read back from it lazily, as :func:`~mantispy.io.read` with ``lazy=True`` reads it.
            Needs dask, from ``mantispy[lazy]``.

    Returns:
        An object-resolution :class:`~anndata.AnnData` with `root`'s centroid as ``Metadata_Center_X``/``Metadata_Center_Y``, the number of each joined object as ``Metadata_<Object>ObjectNumber``, the image table under ``uns["mantispy"]["image_table"]`` and this call's parameters.
        CellProfiler's other columns that are no measurement, such as locations, child counts and parent links, stay in the per-object tables.

    Raises:
        FileNotFoundError: A path does not exist, is one table of an export, or is not a CellProfiler export and `skip_non_exports` is not set.
        ImportError: `out` needs dask, or an ``ExportForSpatialData`` export needs spatialdata, and it is not installed.
        ValueError: An option does not apply to `path`, there is no table for `root`, the links have an error as :func:`validate_links` finds them (one error lists all of them), `func` names an unknown statistic, a pattern of `exclude_channels` matches no channel, or two exports hold the same image.

    Examples:
        >>> import mantispy as mt
        >>> cells = mt.io.read_cellprofiler("analysis/", platemap="platemap.csv")  # doctest: +SKIP
        >>> cells = mt.io.read_cellprofiler("analysis/", func=None)  # doctest: +SKIP
        >>> sites = sorted(Path("analysis").glob("CP257A-Well1-*"))  # doctest: +SKIP
        >>> cells = mt.io.read_cellprofiler(sites, skip_non_exports=True, out="well1.h5ad")  # doctest: +SKIP
    """
    from mantispy.io._cp_directories import read_directories

    stats = statistics(func) if func is not None else None
    if score is not None and stats is None:
        raise ValueError("score= summarises the children rolled up with func=; pass func= as well")
    exclude = ChannelFilter(exclude_channels)
    name = root or "Cells"
    params = {
        "root": name,
        "func": stats,
        "channels": channels,
        "strict": strict,
        "score": score,
        "exclude_channels": exclude.patterns,
    }
    read: dict[str, Any] = {"files": files, "relations": relations, "channels": channels, "sentinels": sentinels}
    profile: dict[str, Any] = {
        "root": name,
        "func": stats,
        "score": score,
        "exclude": exclude,
        "platemap": platemap,
        "index_columns": index_columns,
    }
    found = Findings(name, strict=strict, rolled=stats is not None)
    if isinstance(path, str | Path) and Path(path).is_dir():
        layout = _detect_layout(Path(path))
        if layout == "gallery":
            path = _gallery_sites(Path(path))
        elif layout == "spatialdata" and out is None:
            unsupported = {"strict": strict, "relations": relations, "files": files}
            stats = params["func"] = None if func is _DEFAULT_FUNC else stats
            spatial = _spatial_profile(
                Path(path), root=name, func=stats, channels=channels, sentinels=sentinels, unsupported=unsupported
            )
            adata = exclude.apply(spatial)
            exclude.check()
            adata = _index(adata, platemap=platemap, index_columns=index_columns)
            record_params(adata, "read_cellprofiler", {"path": str(path), **params})
            return adata
    if isinstance(path, str | Path) and out is None:
        path = Path(path)
        kind = _kind(path)
        tables = _read_tables(path, kind, root=name, findings=found, **read)
        found.finish()
        image_only = list(tables) == ["Image"]
        if image_only and root is not None:
            raise ValueError(
                f"there is no {root!r} table: {path} holds image measurements only; leave root= out to read one row "
                "per image"
            )
        adata = _profile(tables, **profile)
        exclude.check()
        if not adata.n_vars:
            _warn_featureless(None if image_only else name, kind)
        record_params(adata, "read_cellprofiler", {"path": str(path), **params, "root": None if image_only else name})
        return adata
    paths = [Path(path)] if isinstance(path, str | Path) else [Path(p) for p in path]
    adata = read_directories(
        paths,
        read=read,
        profile=profile,
        params=params,
        findings=found,
        skip_non_exports=skip_non_exports,
        out=out,
        images_only=root is None,
    )
    if not adata.n_vars:
        _warn_featureless(name if adata.uns["mantispy"]["resolution"] == "object" else None, None)
    return adata
