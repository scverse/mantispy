"""Read the tables of a CellProfiler export, as ExportToSpreadsheet or ExportToDatabase wrote them, into one form.

Both modules write an image table and one table per object, but they name, split and type them differently.
Each reader here returns a :class:`RawExport` that holds the tables as ExportToSpreadsheet names them: an object's columns without its name, ``ImageNumber`` and ``ObjectNumber`` as the keys.
"""

from __future__ import annotations

import csv
import functools
import itertools
import math
import re
import sqlite3
from collections.abc import Callable, Mapping
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype

from mantispy._core.logging import get_logger

#: The suffixes of an SQLite database ExportToDatabase writes.
SQLITE_SUFFIXES = (".db", ".sqlite", ".sqlite3")
#: CellProfiler's integer columns, which a table split from a wider one, or a database, holds as floats.
_INTEGER_COLUMNS = re.compile(
    r"(Number_Object_Number|Parent_.+|Children_.+|AreaShape_BoundingBox(Minimum|Maximum)_[XY]|Location_Center_Z)$"
)
#: The delimiter ExportToSpreadsheet writes behind each file suffix.
_DELIMITERS = {".csv": ",", ".txt": "\t"}
#: The encoding of a spreadsheet export; Excel's "CSV UTF-8" starts the file with a byte-order mark.
_ENCODING = "utf-8-sig"
#: ExportToDatabase's default column-name limit, used when the pipeline does not say.
_MAX_NAME = 64
#: Words of CellProfiler's measurement names, for restoring the names ExportToDatabase shortened.
_WORDS = frozenset(
    """Correlation Costes Manders Overlap RWC K Slope Intensity Integrated Mean Median Std Max Min Lower Upper
    Quartile Edge Mass Displacement MAD Location Center CenterMassIntensity MaxIntensity Granularity Texture
    AngularSecondMoment Contrast DifferenceEntropy DifferenceVariance Entropy InfoMeas1 InfoMeas2
    InverseDifferenceMoment SumAverage SumEntropy SumVariance Variance RadialDistribution FracAtD MeanFrac RadialCV
    ZernikeMagnitude ZernikePhase AreaShape Neighbors Children Parent Count Number Object Threshold Orig Image
    Width Height FirstClosestObjectNumber SecondClosestObjectNumber FirstClosestDistance SecondClosestDistance
    AngleBetweenNeighbors PercentTouching NumberOfNeighbors Expanded Adjacent IntegratedIntensityEdge
    MeanIntensityEdge StdIntensityEdge MinIntensityEdge MaxIntensityEdge MassDisplacement LowerQuartileIntensity
    UpperQuartileIntensity MedianIntensity MADIntensity MeanIntensity StdIntensity MinIntensity MaxIntensity
    IntegratedIntensity""".split()
)


@dataclass
class RawExport:
    """The tables of one export, named as ExportToSpreadsheet names them.

    Attributes:
        image: The image table: ``ImageNumber``, the ``Count_<Object>`` columns, image metadata and measurements.
        objects: One table per object, keyed by the object's name, with ``ImageNumber`` and ``ObjectNumber`` and the object's columns without its name.
        pipeline: The pipeline text the export stores, or ``None``.
        renamed_image_number: Whether an imported ``Metadata_ImageNumber`` was renamed.
        headers: Every column name of each object table, and of an ExportToSpreadsheet image table under ``"Image"``.
        relationships: The kinds of relationship CellProfiler's relationship table records, as ``(module, relationship, first object, second object)``, the module by name or, in a database, by number.
    """

    image: pd.DataFrame
    objects: dict[str, pd.DataFrame]
    pipeline: str | None
    renamed_image_number: bool
    headers: dict[str, list[str]] = field(default_factory=dict)
    relationships: list[tuple[str, str, str, str]] = field(default_factory=list)


def export_prefix(path: Path) -> str | None:
    """The file-name prefix an ``ExportToSpreadsheet`` run used, or ``None`` if `path` is not such a directory.

    Args:
        path: The directory to look in, which such a run writes ``<prefix>Image.csv`` or, with tab delimiters, ``<prefix>Image.txt`` into.

    Returns:
        The shortest prefix a ``*Image.csv`` or ``*Image.txt`` in `path` carries, which is ``""`` for a run configured without one, and ``None`` when `path` is not a directory or holds no such file.
    """
    if not path.is_dir():
        return None
    files = [file for suffix in _DELIMITERS for file in path.glob(f"*Image{suffix}")]
    prefixes = sorted((file.name.removesuffix(f"Image{file.suffix}") for file in files), key=len)
    return prefixes[0] if prefixes else None


def _imported_image_number(frame: pd.DataFrame) -> tuple[pd.DataFrame, bool]:
    """Rename an imported ``Metadata_ImageNumber``, which would read as CellProfiler's own ``ImageNumber``."""
    if "ImageNumber" in frame and "Metadata_ImageNumber" in frame:
        return frame.rename(columns={"Metadata_ImageNumber": "Metadata_ImportedImageNumber"}), True
    return frame, False


def _header(path: Path) -> list[str]:
    with path.open(newline="", encoding=_ENCODING) as handle:
        return next(csv.reader(handle, delimiter=_DELIMITERS[path.suffix]), [])


def _read_table(path: Path, keep: Callable[[str], bool] | None = None) -> pd.DataFrame:
    """One table of an export, with a repeated header kept once, or only the columns `keep` accepts.

    Asked to add image metadata, ExportToSpreadsheet copies it into each object table and writes a ``Metadata_`` column twice when the table already carried it.
    pandas would read the second copy as ``Metadata_Well.1``, so the copies are compared and one is kept.

    Raises:
        ValueError: Two columns of the same name hold different values.
    """
    if keep is not None:
        return pd.read_csv(path, sep=_DELIMITERS[path.suffix], encoding=_ENCODING, usecols=keep)
    header = _header(path)
    frame = pd.read_csv(path, sep=_DELIMITERS[path.suffix], encoding=_ENCODING)
    if len(header) == frame.shape[1]:
        frame.columns = pd.Index(header)
    for name in frame.columns[frame.columns.duplicated()].unique():
        copies = frame.loc[:, frame.columns == name]
        if not all(copies.iloc[:, 0].equals(copies.iloc[:, i]) for i in range(1, copies.shape[1])):
            raise ValueError(f"{path.name} has {copies.shape[1]} columns named {name!r} holding different values")
    return frame.loc[:, ~frame.columns.duplicated()]


def _object_names(image: pd.DataFrame) -> list[str]:
    """The objects the image table counts, which are the objects the pipeline identified."""
    return [column.removeprefix("Count_") for column in image.columns if column.startswith("Count_")]


def _split_combined(
    path: Path, delimiter: str, keep: Callable[[str], bool] | None = None
) -> tuple[dict[str, pd.DataFrame], dict[str, list[str]]]:
    """The object tables of a file ExportToSpreadsheet wrote with every object in one table, and every column name of each.

    The first header row names the object of each column and the second the column; the rows line up the objects by their object number.
    With `keep`, only the columns it accepts are read.
    """
    with path.open(newline="", encoding=_ENCODING) as handle:
        reader = csv.reader(handle, delimiter=delimiter)
        groups, names = next(reader), next(reader)
    read = [i for i, name in enumerate(names) if keep is None or keep(name) or groups[i] == "Image"]
    try:
        body = pd.read_csv(path, sep=delimiter, header=None, skiprows=2, encoding=_ENCODING, usecols=read)
    except pd.errors.EmptyDataError:
        body = pd.DataFrame(columns=read)
    image_number = body[groups.index("Image")]
    tables, headers = {}, {}
    for obj in dict.fromkeys(group for group in groups if group != "Image"):
        headers[obj] = [name for group, name in zip(groups, names, strict=True) if group == obj]
        positions = [i for i, group in enumerate(groups) if group == obj and i in body.columns]
        frame = body[positions].set_axis([names[i] for i in positions], axis=1)
        frame = frame.loc[frame["Number_Object_Number"].notna()]
        frame = pd.concat([image_number.loc[frame.index].rename("ImageNumber"), frame], axis=1)
        if "ObjectNumber" not in frame:
            frame = _with_object_number(frame)
        tables[obj] = _integers(frame.reset_index(drop=True))
    return tables, headers


def _with_object_number(frame: pd.DataFrame) -> pd.DataFrame:
    """The table with ``ObjectNumber`` after ``ImageNumber``, copied from ``Number_Object_Number``."""
    number = frame["Number_Object_Number"].rename("ObjectNumber")
    return pd.concat([frame[["ImageNumber"]], number, frame.drop(columns="ImageNumber")], axis=1)


def _integers(frame: pd.DataFrame) -> pd.DataFrame:
    """Cast CellProfiler's integer columns back from the floats a split table or a database holds them as."""
    columns = [c for c in frame.columns if c in ("ImageNumber", "ObjectNumber") or _INTEGER_COLUMNS.match(c)]
    whole = [c for c in columns if frame[c].notna().all()]
    return frame.astype(dict.fromkeys(whole, "int64"))


def _pipeline_from_csv(directory: Path, prefix: str, suffix: str) -> str | None:
    path = directory / f"{prefix}Experiment{suffix}"
    if not path.is_file():
        return None
    frame = pd.read_csv(path, sep=_DELIMITERS[suffix], encoding=_ENCODING)
    values = frame.set_index("Key")["Value"] if "Key" in frame else pd.Series(dtype=object)
    text = values.get("Pipeline_Pipeline")
    return str(text) if isinstance(text, str) else None


def _relationships_from_csv(directory: Path, prefix: str, suffix: str) -> list[tuple[str, str, str, str]]:
    path = directory / f"{prefix}Object relationships{suffix}"
    if not path.is_file():
        return []
    columns = ["Module", "Relationship", "First Object Name", "Second Object Name"]
    frame = pd.read_csv(path, sep=_DELIMITERS[suffix], encoding=_ENCODING, usecols=columns, dtype=str)
    return list(frame.drop_duplicates().itertuples(index=False, name=None))


def extract_csv(
    directory: Path, files: Mapping[str, str | Path] | None = None, keep: Callable[[str], bool] | None = None
) -> RawExport:
    """The tables of a directory an ExportToSpreadsheet run wrote.

    Args:
        directory: The directory.
        files: Object tables under custom file names, by object name, relative to `directory`.
        keep: Read only the columns it accepts.

    Raises:
        FileNotFoundError: `directory` holds no ``Image.csv`` or ``Image.txt``, or a file of `files` does not exist.
        ValueError: A table repeats a column with different values.
    """
    prefix = export_prefix(directory)
    if prefix is None:
        raise FileNotFoundError(f"{directory} holds no ExportToSpreadsheet Image.csv or Image.txt")
    suffix = ".csv" if (directory / f"{prefix}Image.csv").is_file() else ".txt"
    image_path = directory / f"{prefix}Image{suffix}"
    image, renamed = _imported_image_number(_read_table(image_path, keep))
    headers = {"Image": _header(image_path)}
    names = _object_names(image)
    paths = {name: directory / f"{prefix}{name}{suffix}" for name in names}
    given = {name: directory / path for name, path in (files or {}).items()}
    if missing := [str(path) for path in given.values() if not path.is_file()]:
        raise FileNotFoundError(f"files= names tables that do not exist: {missing}")
    paths |= given

    objects: dict[str, pd.DataFrame] = {}
    for path in dict.fromkeys(path for path in paths.values() if path.is_file()):
        with path.open(newline="", encoding=_ENCODING) as handle:
            first = next(csv.reader(handle, delimiter=_DELIMITERS[path.suffix]), [""])[0]
        if first == "Image":
            split, split_headers = _split_combined(path, _DELIMITERS[path.suffix], keep)
            objects |= split
            headers |= split_headers
    for name, path in paths.items():
        if name not in objects and path.is_file():
            objects[name], headers[name] = _read_table(path, keep), _header(path)
    for name in list(objects):
        objects[name], hit = _imported_image_number(objects[name])
        renamed |= hit
    pipeline, relationships = (
        _pipeline_from_csv(directory, prefix, suffix),
        _relationships_from_csv(directory, prefix, suffix),
    )
    return RawExport(image, objects, pipeline, renamed, headers, relationships)


# --- ExportToDatabase -------------------------------------------------------


def _shorten(name: str, limit: int) -> str:
    """The name ExportToDatabase writes for a column, as CellProfiler's ``ColumnNameMapping`` shortens it.

    Lower-case vowels go first, then other lower-case letters, then upper-case letters, each from the end of the name, until it fits.
    """
    name = re.sub(r"[^0-9a-zA-Z_$]", "_", name)
    if len(name) <= limit:
        return name
    for start in [position for position in (name.find("_"), 0) if position != -1]:
        to_remove = len(name) - limit
        if to_remove <= 0:
            continue
        removed = 0
        for letters in ("aeiou", "bcdfghjklmnpqrstvwxyz", "ABCDEFGHIJKLMNOPQRSTUVWXYZ"):
            for i in range(len(name) - 1, start - 1, -1):
                if name[i] in letters:
                    name = name[:i] + name[i + 1 :]
                    removed += 1
                    if removed == to_remove:
                        break
            if removed == to_remove:
                break
    return name


def _is_subsequence(short: str, word: str) -> bool:
    letters = iter(word)
    return all(letter in letters for letter in short)


def _expansions(token: str, start: int, last_vowel: int, vocabulary: frozenset[str]) -> list[str]:
    """The words of `vocabulary` a token at `start` of a shortened name can have been, the token itself among them.

    When the name still holds a lower-case vowel after its first ``_``, ExportToDatabase removed only vowels, and only after the last one it kept at `last_vowel`; so a token before it is whole, and one after it differs from its word by vowels alone.
    """
    words = {w for w in vocabulary if len(w) > len(token) and w[0] == token[:1] and _is_subsequence(token, w)}
    if last_vowel >= 0:
        kept = max(0, last_vowel + 1 - start)
        words = {w for w in words if w[:kept] == token[:kept] and re.sub("[aeiou]", "", w[kept:]) == token[kept:]}
    return sorted({token} | words)


@functools.lru_cache(maxsize=65536)
def _restore(name: str, limit: int, vocabulary: frozenset[str]) -> str | None:
    """The full name a shortened column had, or ``None`` when no single candidate shortens to it."""
    first = name.find("_")
    vowels = [i for i, letter in enumerate(name) if letter in "aeiou" and i > first >= 0]
    last_vowel = vowels[-1] if vowels else -1
    options, start = [], 0
    for token in name.split("_"):
        options.append(_expansions(token, start, last_vowel, vocabulary))
        start += len(token) + 1
    if math.prod(len(option) for option in options) > 200_000:
        return None
    hits = {
        candidate
        for parts in itertools.product(*options)
        if _shorten(candidate := "_".join(parts), limit) == name
        and all(part in vocabulary or part.isdigit() for part in parts)
    }
    return hits.pop() if len(hits) == 1 else None


def _restored_names(columns: Mapping[str, list[str]], limit: int, extra: set[str]) -> dict[str, dict[str, str | None]]:
    """The full name of each column ExportToDatabase may have shortened to `limit` characters, by table, or ``None`` where no single one shortens to it.

    A name exactly `limit` long may have been shortened; its tokens are expanded with words from every name that was not, and the expansion is kept only when CellProfiler's own shortening gives the name back.
    """
    vocabulary = set(_WORDS) | {token for name in extra for token in name.split("_")}
    for names in columns.values():
        vocabulary |= {token for column in names if len(column) < limit for token in column.split("_")}
    words = frozenset(word for word in vocabulary if word and not word.isdigit())
    return {table: {c: _restore(c, limit, words) for c in names if len(c) == limit} for table, names in columns.items()}


def _typed(frame: pd.DataFrame, declared: dict[str, str]) -> pd.DataFrame:
    """The table with the dtypes its columns were declared with, as a CSV export would read them.

    A column holding only NULL reads as objects, so it gets its declared numeric type.
    Text metadata is parsed as numbers where every value is one, as pandas reads ``Metadata_Site`` from a CSV.
    """
    casts: dict[str, str] = {}
    for column, kind in declared.items():
        kind = kind.upper()
        if any(word in kind for word in ("FLOAT", "REAL", "DOUBLE", "INT")) and frame[column].dtype == object:
            casts[column] = "float64"
    frame = frame.astype(casts)
    for column in frame.columns:
        if (column.startswith("Metadata_") or "_Metadata_" in column) and not is_numeric_dtype(frame[column]):
            values = pd.Series([_text(value) for value in frame[column]], index=frame.index, dtype=object)
            with suppress(ValueError):
                frame[column] = pd.to_numeric(values)
    return frame


def _text(value: object) -> str | None:
    """A metadata value as the text a CSV export would hold, or ``None`` where it is missing.

    ExportToDatabase stores a metadata value extracted as an integer as its eight little-endian bytes in a text column.
    """
    if isinstance(value, bytes):
        return (
            str(int.from_bytes(value, "little", signed=True)) if len(value) == 8 else value.decode("utf-8", "replace")
        )
    return None if value is None or (isinstance(value, float) and np.isnan(value)) else str(value)


def _declared(connection: sqlite3.Connection, table: str) -> dict[str, str]:
    """The column names of a table of the database, with the type each was declared with."""
    return {row[1]: str(row[2]) for row in connection.execute(f'PRAGMA table_info("{table}")')}


def _read_sql(
    connection: sqlite3.Connection, table: str, full: Mapping[str, str | None], keep: Callable[[str], bool] | None
) -> pd.DataFrame:
    """A table of the database with the `full` names of its shortened columns, or only the columns `keep` accepts by those names."""
    declared = _declared(connection, table)
    names = {c: name for c, name in full.items() if name}
    columns = [c for c in declared if keep is None or keep(names.get(c, c))]
    selected = ", ".join(f'"{c}"' for c in columns) if keep is not None else "*"
    frame = pd.read_sql_query(f'SELECT {selected} FROM "{table}"', connection)
    return _typed(frame, {c: declared[c] for c in frame.columns}).rename(columns=names)


def _strip(frame: pd.DataFrame, name: str) -> pd.DataFrame:
    """The table with ``<name>_`` taken off its column names, which ExportToDatabase puts on every column but the keys."""
    return frame.rename(columns=lambda column: column.removeprefix(f"{name}_"))


def extract_sqlite(path: Path, keep: Callable[[str], bool] | None = None) -> RawExport:
    """The tables of an SQLite database an ExportToDatabase run wrote.

    The run may have written one table per object, one ``Per_Object`` table holding every object aligned by object number, or both with ``Per_Object`` as a view.
    The view inner-joins the objects on their number and loses the objects other objects have no partner for, so it is not read.
    With `keep`, only the columns whose name, without the object's, it accepts are read.

    Raises:
        FileNotFoundError: The database holds no ``Per_Image`` table.
    """
    connection = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)
    try:
        kinds = dict(connection.execute("SELECT name, type FROM sqlite_master WHERE type IN ('table', 'view')"))
        prefixes = sorted((name.removesuffix("Per_Image") for name in kinds if name.endswith("Per_Image")), key=len)
        if not prefixes:
            raise FileNotFoundError(f"{path} holds no ExportToDatabase Per_Image table; found {sorted(kinds)}")
        prefix = prefixes[0]
        pipeline = None
        for table in (f"{prefix}Per_Experiment", "Per_Experiment"):
            if table in kinds:
                row = connection.execute(f'SELECT Pipeline_Pipeline FROM "{table}"').fetchone()
                value = row[0] if row else None
                pipeline = value.decode("utf-8", "replace") if isinstance(value, bytes) else value
                break
        limit = _MAX_NAME
        if pipeline and (match := re.search(r"Maximum # of characters in a column name:(\d+)", pipeline)):
            limit = int(match.group(1))
        relationships: list[tuple[str, str, str, str]] = []
        for table in (f"{prefix}Per_RelationshipTypes", "Per_RelationshipTypes"):
            if table in kinds:
                query = f'SELECT module_number, relationship, object_name1, object_name2 FROM "{table}"'
                relationships = [(str(m), str(r), str(a), str(b)) for m, r, a, b in connection.execute(query)]
                break

        # The names are restored before `keep` sees them, so that a shortened key column is read too.
        image_columns = list(_declared(connection, f"{prefix}Per_Image"))
        names = _object_names(pd.DataFrame(columns=image_columns).rename(columns=lambda c: c.removeprefix("Image_")))
        single = kinds.get(f"{prefix}Per_Object") == "table"
        owners = (
            {"Object": names}
            if single
            else {name: [name] for name in names if kinds.get(f"{prefix}Per_{name}") == "table"}
        )
        declared = {key: list(_declared(connection, f"{prefix}Per_{key}")) for key in owners}
        channels = {
            re.sub(r"^Image_(FileName|PathName|URL)_", "", column)
            for column in image_columns
            if re.match(r"Image_(FileName|PathName|URL)_", column)
        }
        full = _restored_names({"Image": image_columns, **declared}, limit, set(names) | channels)
        frames = {
            key: _read_sql(connection, f"{prefix}Per_{key}", full[key], _bare(keep, objects))
            for key, objects in {"Image": ["Image"], **owners}.items()
        }
    finally:
        connection.close()

    if shortened := [c for key, frame in frames.items() for c in frame.columns if c in full[key] and not full[key][c]]:
        get_logger().warning(
            "kept %d column name(s) ExportToDatabase shortened, such as %s, as written: no single full name "
            "shortens to them",
            len(shortened),
            shortened[:3],
        )
    image, renamed = _imported_image_number(_strip(frames.pop("Image"), "Image"))
    if single:
        wide = frames.pop("Object")
        for name in names:
            own = [
                column
                for column in wide.columns
                if column.startswith(f"{name}_")
                and not any(len(other) > len(name) and column.startswith(f"{other}_") for other in names)
            ]
            if f"{name}_Number_Object_Number" in own:
                part = wide.loc[wide[f"{name}_Number_Object_Number"].notna(), ["ImageNumber", *own]]
                frames[name] = part.reset_index(drop=True)
    objects = {}
    for name, frame in frames.items():
        frame = _with_object_number(_strip(frame, name))
        objects[name], hit = _imported_image_number(_integers(frame))
        renamed |= hit
    restored = {key: [full[key].get(c) or c for c in columns] for key, columns in declared.items()}
    combined = restored.pop("Object", [])
    restored |= {name: [c for c in combined if c.startswith(f"{name}_")] for name in objects if name not in restored}
    headers = {name: [c.removeprefix(f"{name}_") for c in columns] for name, columns in restored.items()}
    return RawExport(image, objects, pipeline, renamed, headers, relationships)


def _bare(keep: Callable[[str], bool] | None, names: list[str]) -> Callable[[str], bool] | None:
    """`keep` applied to a column name without the object name ExportToDatabase puts before it."""
    if keep is None:
        return None
    return lambda column: keep(column) or any(keep(column.removeprefix(f"{name}_")) for name in names)
