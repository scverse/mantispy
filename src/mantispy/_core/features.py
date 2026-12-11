"""Parse CellProfiler and cp_measure column names into structured annotations.

This is the only module that parses feature names.
Its output populates ``adata.var``, and nothing downstream re-parses names.

Two grammars are handled.
CellProfiler's::

    [<Object>_]<Group>_<feature words>[_<channel>...][_<numeric params>][_<NofM>]

and cp_measure's::

    <Group>_<Feature>[_<params>][__<Channel>[__<Channel2>]]

cp_measure joins the group, feature and params with a single _ and sets the channel or channels off with __.
A colocalization feature names two channels, each after its own __.
A bare token such as Area is a feature with no group, and the object comes from the caller, never from the name.

parse_feature_names(convention=...) selects the grammar.
An explicit value wins, and None reads the names as cp_measure's when any of them contains __.

Columns that are not measurements (object numbers, parent/child links, neighbour object numbers, distances to the parent, locations, file names, metadata) get ``is_feature = False`` so callers can route them somewhere other than ``X``.
RelateObjects writes the per-parent mean of each child column as ``<Parent>_Mean_<Child>_<column>``, and that mean follows the child column's rule: the mean of a location or an object number is not a feature either.
"""

from __future__ import annotations

import functools
import re
from collections import defaultdict
from collections.abc import Iterable, Sequence
from importlib.resources import files
from typing import Any, Literal

import numpy as np
import pandas as pd

COLUMNS = [
    "object",
    "feature_group",
    "feature",
    "channel",
    "scale",
    "angle",
    "gray_levels",
    "radial_bin",
    "params",
    "is_feature",
    "feature_kind",
]

_TEXT_COLUMNS = ["object", "feature_group", "feature", "channel", "radial_bin", "params", "feature_kind"]
_FLOAT_COLUMNS = ["scale", "angle", "gray_levels"]

NON_FEATURE_GROUPS = frozenset(
    {
        "Number",
        "ObjectNumber",
        "ImageNumber",
        "TableNumber",
        "Location",
        "Parent",
        "Children",
        "Metadata",
        "Group",
        "Count",
        "FileName",
        "PathName",
        "URL",
        "Series",
        "Frame",
        "Scaling",
        "MD5Digest",
        "ExecutionTime",
        "ModuleError",
        "Width",
        "Height",
        "Threshold",
        # CallBarcodes' call and its match to the library identify the object; they are not morphology.
        "Barcode",
        # NamesAndTypes' channel index of each image.
        "Channel",
        # RelateObjects' distance from each child to its parent places the child; it does not measure it.
        "Distance",
    }
)

#: Feature groups that identify an object rather than measure it, kept in ``obs`` of its table even where numeric.
IDENTITY_GROUPS = ("Barcode",)

CHANNEL_BEARING_GROUPS = frozenset(
    {
        "Intensity",
        "Texture",
        "Granularity",
        "RadialDistribution",
        "Correlation",
        "Colocalization",
        "ImageQuality",
        "IntensityDistribution",
    }
)

#: Measurement groups that carry no channel in CellProfiler; Slope may carry channels in cp_measure.
PLAIN_FEATURE_GROUPS = frozenset(
    {"AreaShape", "SizeShape", "Neighbors", "AreaOccupied", "Zernike", "Skeleton", "ObjectSkeleton", "Slope", "Math"}
)

#: RelateObjects' per-parent mean of a child column: ``<Parent>_Mean_<Child>_<column>``.
_PER_PARENT_MEAN = "Mean"

#: ExportToSpreadsheet's per-image statistics of an object column: ``Image_Median_Cells_AreaShape_Area``.
_PER_IMAGE_STATISTICS = frozenset({"Mean", "Median", "StDev"})

_KNOWN_GROUPS = NON_FEATURE_GROUPS | CHANNEL_BEARING_GROUPS | PLAIN_FEATURE_GROUPS | {_PER_PARENT_MEAN}

#: Adapted from scverse/cell-painting-io (MIT).
CHANNEL_ALIASES: dict[str, str] = {
    "dna": "dna",
    "hoechst": "dna",
    "dapi": "dna",
    "nuclei": "dna",
    "rna": "rna",
    "agp": "agp",
    "actin": "agp",
    "er": "er",
    "mito": "mito",
    "mitochondria": "mito",
    "brightfield": "brightfield",
    "lowzbf": "brightfield_low",
    "bflow": "brightfield_low",
    "highzbf": "brightfield_high",
    "bfhigh": "brightfield_high",
}


def canonical_channel(channel: str | None, aliases: dict[str, str] | None = None) -> str | None:
    """Map a channel name onto its canonical stain, or return it unchanged.

    Multi-channel values such as ``"DNA|ER"`` are mapped component-wise.
    Unknown names pass through lower-cased, so an unfamiliar vocabulary still compares consistently with itself.
    """
    if channel is None or (isinstance(channel, float) and pd.isna(channel)):
        return None
    lookup = CHANNEL_ALIASES if aliases is None else aliases
    return "|".join(lookup.get(part.lower(), part.lower()) for part in str(channel).split("|"))


_BARE_NON_FEATURES = frozenset({"ImageNumber", "ObjectNumber", "TableNumber"})

#: CellProfiler 4 writes the centroid under ``AreaShape`` instead of ``Location``.
_POSITIONAL_AREASHAPE = frozenset({"Center", "BoundingBoxMinimum", "BoundingBoxMaximum"})

#: cp_measure names a Haralick texture statistic as the leading token, where CellProfiler writes ``Texture_<stat>``.
#: Mapping the stat onto the ``Texture`` group keeps its feature_group the same across the two conventions.
#: ``Correlation`` is also cp_measure's colocalization group, so it is mapped only when the rest of the name is the
#: numeric ``<scale>_<angle>_<gray levels>`` of a texture statistic (``Correlation_3_00_256``); a colocalization
#: feature always names its method (``Correlation_Pearson``, ``Correlation_Manders_1``) and stays its own group.
_CP_MEASURE_TEXTURE = frozenset(
    {
        "AngularSecondMoment", "Contrast", "DifferenceEntropy", "DifferenceVariance", "Entropy",
        "InfoMeas1", "InfoMeas2", "InverseDifferenceMoment", "SumAverage", "SumEntropy", "SumVariance", "Variance",
    }
)  # fmt: skip

#: cp_measure names a moment or centroid feature as the leading token, where CellProfiler writes ``AreaShape_<feat>``.
#: Centroid and bounding-box tokens land in :data:`_POSITIONAL_AREASHAPE` and are read as location, not features.
_CP_MEASURE_SHAPE = frozenset(
    {
        "BoundingBoxMaximum", "BoundingBoxMinimum", "Center", "CentralMoment", "HuMoment",
        "InertiaTensor", "InertiaTensorEigenvalues", "NormalizedMoment", "SpatialMoment",
    }
)  # fmt: skip

_RADIAL_BIN_RE = re.compile(r"^\d+of\d+$")
_NUMERIC_RE = re.compile(r"^-?\d+(\.\d+)?$")


def _is_numeric(token: str) -> bool:
    return bool(_NUMERIC_RE.match(token))


def _infer_channels(names: Sequence[str]) -> list[str]:
    """Guess the channel vocabulary from a list of column names.

    A token counts as a channel when it trails a channel-bearing group, is neither numeric nor a radial bin, and shows up with at least two distinct feature names in that group.
    """
    seen: dict[str, set[str]] = defaultdict(set)
    for name in names:
        tokens = str(name).split("_")
        for i, token in enumerate(tokens):
            if token in CHANNEL_BEARING_GROUPS and i + 2 < len(tokens):
                for candidate in tokens[i + 2 :]:
                    if not _is_numeric(candidate) and not _RADIAL_BIN_RE.match(candidate):
                        seen[candidate].add(tokens[i + 1])
    # A token is taken as a channel when it recurs across features, or is a known stain (DNA, ER, Mito, ...),
    # which stays recognisable even in a thin table where no channel reaches two features. Inference still
    # cannot see a channel whose own name holds an underscore (ERK1_ERK2); pass channels= for those.
    return sorted(token for token, features in seen.items() if len(features) >= 2 or token.lower() in CHANNEL_ALIASES)


def _channel_specs(channels: frozenset[str]) -> list[list[str]]:
    """The channel vocabulary split into token runs, longest first, built once per :func:`parse_feature_names`."""
    return sorted((channel.split("_") for channel in channels), key=len, reverse=True)


def _extract_channels(rest: list[str], specs: list[list[str]]) -> tuple[list[str], list[str]]:
    """Pull the channel names out of ``rest``, matching each vocabulary entry as a whole ``_``-joined run.

    A channel name may itself contain underscores (``ERK1_ERK2``, ``Mouse_IgG``), so it is matched against a
    run of tokens, not token by token. ``specs`` is the vocabulary pre-split longest first (see
    :func:`_channel_specs`), so a colocalization feature's two channels are each kept in the order they appear
    and a longer name wins over a shorter one it starts with.
    """
    found: list[str] = []
    remaining: list[str] = []
    index = 0
    while index < len(rest):
        for spec in specs:
            if rest[index : index + len(spec)] == spec:
                found.append("_".join(spec))
                index += len(spec)
                break
        else:
            remaining.append(rest[index])
            index += 1
    return found, remaining


def _locates_or_identifies(group: str, rest: list[str]) -> bool:
    """Whether a column of `group`, followed by the tokens `rest`, places or names an object rather than measuring it.

    MeasureObjectNeighbors writes the number of the closest object as ``Neighbors_FirstClosestObjectNumber_<distance>``,
    an identifier like any other object number.
    """
    return (
        group in NON_FEATURE_GROUPS
        or (group == "AreaShape" and bool(rest) and rest[0] in _POSITIONAL_AREASHAPE)
        or (bool(rest) and rest[0].endswith("ObjectNumber"))
    )


def _mean_of_non_feature(rest: list[str]) -> bool:
    """Whether a per-parent mean, ``<Child>_<column>`` split into `rest`, averages a column that is no feature of the child.

    The child's name may itself hold an underscore (``Foci_NonCellEdge``), so the column starts at the first known group after the name's first token.
    """
    start = next((i for i, token in enumerate(rest) if i > 0 and token in _KNOWN_GROUPS), None)
    return start is not None and _locates_or_identifies(rest[start], rest[start + 1 :])


def _object_specs(names: Sequence[str]) -> list[list[str]]:
    """The object names holding an underscore (``Foci_NonCellEdge``), split into token runs, longest first.

    Every CellProfiler object table carries ``Number_Object_Number``, so prefixed with its object it names the object whole.
    A prefix holding a feature group is a per-parent mean of that column (``Nuclei_Mean_Nucleoli``), not an object, and one led by a per-image statistic (``Image_Median_Cells``) is a statistic of the image.
    """
    suffix = "_Number_Object_Number"
    prefixes = {str(name).removesuffix(suffix) for name in names if str(name).endswith(suffix)}
    objects = [tokens for tokens in (prefix.split("_") for prefix in prefixes) if len(tokens) > 1]
    return sorted(
        (
            tokens
            for tokens in objects
            if not _KNOWN_GROUPS & set(tokens) and tokens[1 if tokens[0] == "Image" else 0] not in _PER_IMAGE_STATISTICS
        ),
        key=len,
        reverse=True,
    )


def _split_object(tokens: list[str], objects: Sequence[list[str]] = ()) -> tuple[str | None, str, list[str]]:
    """Split a token list into ``(object, feature_group, rest)``, matching the multi-token `objects` first."""
    for spec in objects:
        if len(tokens) > len(spec) and tokens[: len(spec)] == spec:
            return "_".join(spec), tokens[len(spec)], tokens[len(spec) + 1 :]
    if tokens[0] == "Image":
        return "Image", tokens[1], tokens[2:]
    # A leading Mean_ is ExportToSpreadsheet's per-image mean (Mean_Cells_AreaShape_Area), read like Median_ and StDev_.
    if tokens[0] in _KNOWN_GROUPS and tokens[0] != _PER_PARENT_MEAN:
        return None, tokens[0], tokens[1:]
    if tokens[1] in _KNOWN_GROUPS or len(tokens) >= 3:
        return tokens[0], tokens[1], tokens[2:]
    return None, tokens[0], tokens[1:]


def _read_suffixes(row: dict, rest: list[str], group: str) -> None:
    """Move the radial bin and the numeric suffix of ``rest`` into their own columns, leaving the feature name."""
    radial = [token for token in rest if _RADIAL_BIN_RE.match(token)]
    if radial:
        row["radial_bin"] = radial[0]
        rest = [token for token in rest if token not in radial]

    numeric = [token for token in rest if _is_numeric(token)]
    if numeric:
        # Keep the full numeric suffix: Zernike_2_0 and Zernike_2_2 must stay distinct.
        row["params"] = "_".join(numeric)
        rest = [token for token in rest if not _is_numeric(token)]
        if group.lower() == "texture":
            for key, value in zip(("scale", "angle", "gray_levels"), numeric, strict=False):
                row[key] = float(value)
        else:
            row["scale"] = float(numeric[0])

    row["feature"] = "_".join(rest) if rest else group
    row["is_feature"] = True


def _parse_cp_measure(name: str) -> dict:
    """Annotate one ``cp_measure`` name: ``<Group>_<Feature>[_<params>][__<Channel>[__<Channel2>]]``.

    A single ``_`` separates group, feature and numeric parameters, and ``__`` precedes each channel.
    The object is not in the name, so it is left for the caller.
    A bare name such as ``Area`` is a feature with no group.
    """
    row: dict = dict.fromkeys(COLUMNS)
    row["is_feature"] = False
    head, *channels = name.split("__")
    tokens = head.split("_")
    if name in _BARE_NON_FEATURES or not head:
        return row
    if channels:
        row["channel"] = "|".join(channels)
    if len(tokens) == 1:
        row["feature"] = head
        row["is_feature"] = True
        return row

    group, rest = tokens[0], tokens[1:]
    # cp_measure writes a texture or shape statistic as the leading token; put it back under the CellProfiler
    # group so its feature_group matches, instead of being read as an unknown group and kept as an embedding.
    if group in _CP_MEASURE_TEXTURE or (group == "Correlation" and rest and all(map(_is_numeric, rest))):
        group, rest = "Texture", [group, *rest]
    elif group in _CP_MEASURE_SHAPE:
        group, rest = "AreaShape", [group, *rest]
    row["feature_group"] = group
    if _locates_or_identifies(group, rest):
        return row
    _read_suffixes(row, rest, group)
    return row


def _parse_one(name: str, specs: list[list[str]], objects: list[list[str]]) -> dict:
    row: dict = dict.fromkeys(COLUMNS)
    row["is_feature"] = False

    tokens = str(name).split("_")
    if name in _BARE_NON_FEATURES or len(tokens) < 2:
        return row

    obj, group, rest = _split_object(tokens, objects)
    row["object"] = obj
    row["feature_group"] = group

    if _locates_or_identifies(group, rest) or (group == _PER_PARENT_MEAN and _mean_of_non_feature(rest)):
        return row
    if not rest:
        row["feature"] = group
        row["is_feature"] = True
        return row

    found_channels, rest = _extract_channels(rest, specs)
    if found_channels:
        row["channel"] = "|".join(found_channels)

    _read_suffixes(row, rest, group)
    return row


def measurement_kind(is_feature: Iterable[Any]) -> pd.Categorical:
    """``feature_kind`` for measured features: ``"measurement"`` where ``is_feature``, else null.

    The sole source of this rule, shared by the name parser and schema migration so a measured feature
    is tagged the same way regardless of which path built the object.
    """
    return pd.Categorical(["measurement" if flag else None for flag in is_feature])


def feature_kind_of(adata: Any) -> set[str]:
    """The ``feature_kind`` values present in ``adata.var``.

    Empty when the column is absent or entirely null, as on an object built before the schema carried it.
    """
    if "feature_kind" not in adata.var:
        return set()
    return {str(kind) for kind in pd.Series(adata.var["feature_kind"]).dropna().unique()}


def parse_feature_names(
    names: Sequence[str],
    channels: Sequence[str] | None = None,
    convention: Literal["cellprofiler", "cp_measure"] | None = None,
) -> pd.DataFrame:
    """Parse ``names`` into a table of feature annotations indexed by name.

    One grammar is read for all of ``names``, because it is a property of the file that wrote them rather than of any one column.
    An object whose name holds an underscore, such as ``Foci_NonCellEdge``, is read whole when its ``<Object>_Number_Object_Number`` column is among ``names``.

    Args:
        names: Column names from a CellProfiler or cp_measure table.
        channels: The channel vocabulary.
            When omitted it is inferred from ``names``, which is less reliable than passing the channels the reader found in ``Image.csv``.
            Not used for ``"cp_measure"``, whose names carry their channels after ``__``.
        convention: The grammar to read.
            ``"cp_measure"`` reads ``<Group>_<Feature>[__<Channel>[__<Channel2>]]`` and ``"cellprofiler"`` reads ``<Object>_<Group>_<Feature>_<Channel>``.
            When omitted, names containing ``__`` select ``"cp_measure"`` and anything else ``"cellprofiler"``.

    Returns:
        A frame indexed by ``names`` with the columns listed in :data:`COLUMNS`.
        Text columns are ``category`` dtype (so they survive an h5ad round trip even when they are entirely missing) and ``is_feature`` is ``bool``.
    """
    key = None if channels is None else tuple(channels)
    return _parse_feature_names(tuple(names), key, convention).copy()


@functools.lru_cache(maxsize=64)
def _parse_feature_names(
    names: tuple[str, ...], channels: tuple[str, ...] | None, convention: Literal["cellprofiler", "cp_measure"] | None
) -> pd.DataFrame:
    """:func:`parse_feature_names`, kept for the exports of a list read, which share their columns."""
    if convention is None:
        convention = "cp_measure" if any("__" in str(name) for name in names) else "cellprofiler"
    if convention == "cp_measure":
        rows = [_parse_cp_measure(str(name)) for name in names]
    else:
        channel_set = frozenset(channels if channels is not None else _infer_channels(names))
        specs = _channel_specs(channel_set)  # split the vocabulary once, not once per name
        objects = _object_specs(names)
        rows = [_parse_one(str(name), specs, objects) for name in names]
    parsed = pd.DataFrame(rows, index=pd.Index(names), columns=COLUMNS)
    parsed["feature_kind"] = measurement_kind(parsed["is_feature"].fillna(False))
    for column in _TEXT_COLUMNS:
        parsed[column] = parsed[column].astype("category")
    for column in _FLOAT_COLUMNS:
        parsed[column] = parsed[column].astype("float64")
    parsed["is_feature"] = parsed["is_feature"].astype(bool)
    return parsed


def empty_annotation(names: Sequence[str] | pd.Index, skip: Sequence[str] | None = None) -> pd.DataFrame:
    """The annotation table for features whose names carry no CellProfiler structure.

    Learned embeddings, cluster compositions and feature-family signatures all have columns that are features but are not measurements of a compartment in a channel.
    The schema still asks for the annotation columns, so they are supplied empty rather than guessed at: :func:`parse_feature_names` reads ``openphenom_nahualX_17`` as the ``nahualX`` group of the ``openphenom`` object, which would give such an object feature families named after the model's own tensors.

    Args:
        names: The feature names, which are used only as the index.
        skip: Text columns to leave out of the categorical fill, for a caller about to overwrite them.

    Returns:
        A frame indexed by ``names`` with the columns of :data:`COLUMNS`, every annotation column null and ``is_feature`` true.
        Text columns are ``category`` dtype, as :func:`parse_feature_names` returns them, so an entirely missing column survives an h5ad round trip.
    """
    index = pd.Index(names)
    empty = pd.DataFrame(index=index, columns=COLUMNS, dtype=object)
    blank = pd.Categorical.from_codes(np.full(len(index), -1, dtype=np.int8), pd.Index([], dtype=object))
    for column in _TEXT_COLUMNS:
        if column in (skip or ()):
            continue
        empty[column] = blank
    for column in _FLOAT_COLUMNS:
        empty[column] = np.full(len(index), np.nan)
    empty["is_feature"] = True
    return empty


def annotation(names: Sequence[str] | pd.Index, **known: Any) -> pd.DataFrame:
    """:func:`empty_annotation` with the columns the caller does know filled in.

    Every tool that returns features which are not CellProfiler measurements builds its ``var`` this way.
    Assigning a value into one of the text columns would replace it and drop the ``category`` dtype :func:`empty_annotation` gives it, so anything landing in one is wrapped here instead.

    Args:
        names: The feature names, used as the index.
        known: Column name to value, for the columns the caller can fill.
            A column outside :data:`COLUMNS` is added as given, which is how ``position`` and ``n_features`` are written.

    Returns:
        The annotation frame, the named columns filled and the rest empty.
    """
    frame = empty_annotation(names, skip=[column for column in known if column in _TEXT_COLUMNS])
    for column, values in known.items():
        frame[column] = values
        if column in _TEXT_COLUMNS:
            frame[column] = frame[column].astype("category")
    return frame


def load_blocklist(name: str = "default") -> list[str]:
    """Return the feature names blocked by default (the pycytominer blocklist)."""
    if name != "default":
        raise ValueError(f"unknown blocklist: {name!r}")
    text = (files("mantispy._core.data") / "blocklist_cellprofiler.txt").read_text()
    return [line.strip() for line in text.splitlines() if line.strip() and not line.startswith("#")]


def blocklist_hits(candidates: Sequence[np.ndarray], blocklist: str | Sequence[str] = "default") -> np.ndarray:
    """Boolean mask, ``True`` where any of ``candidates`` names a blocked feature.

    ``candidates`` is normally the current ``var_names`` together with ``var["original_name"]``, so a blocklist matches before and after :func:`~mantispy.pp.standardize_feature_names`.
    That function rewrites channel-bearing names into a grammar no blocklist entry matches, but keeps the incoming name in ``original_name``.
    """
    blocked = set(load_blocklist(blocklist) if isinstance(blocklist, str) else blocklist)
    return np.logical_or.reduce([np.isin(np.asarray(candidate), list(blocked)) for candidate in candidates])


def _identity_keys(frame: pd.DataFrame) -> list[tuple]:
    """A feature's identity without its object: group, feature, channels (alias-folded, in order) and scale."""
    keys = []
    for group, feature, channel, scale in frame[["feature_group", "feature", "channel", "scale"]].itertuples(
        index=False
    ):
        channels = tuple(canonical_channel(part) for part in str(channel).split("|")) if pd.notna(channel) else ()
        keys.append((str(group), str(feature), channels, None if pd.isna(scale) else float(scale)))
    return keys


def var_blocklist_hits(adata: Any, blocklist: str | Sequence[str] = "default") -> np.ndarray:
    """Boolean mask over ``adata.var``, ``True`` where a feature is on the blocklist.

    Names are matched as :func:`blocklist_hits` matches them, against ``var_names`` and ``var["original_name"]``.
    A feature whose name carries no object prefix, as cp_measure writes them, is matched on its parsed identity instead: group, feature, channels and scale, regardless of object, so ``Granularity_14__DNA`` meets the blocklist's ``Nuclei_Granularity_14_DNA``.
    A name that does carry its object is matched only by name, as before.
    """
    names = [adata.var_names.to_numpy()]
    if "original_name" in adata.var:
        names.append(adata.var["original_name"].astype(str).to_numpy())
    hits = blocklist_hits(names, blocklist)
    needed = {"object", "feature_group", "feature", "channel", "scale"}
    if not needed <= set(adata.var.columns):
        return hits
    var = adata.var
    written = names[-1]
    objects = var["object"].astype(object).to_numpy()
    unprefixed = np.array(
        [pd.isna(obj) or not str(name).startswith(f"{obj}_") for obj, name in zip(objects, written, strict=True)]
    )
    if not unprefixed.any():
        return hits
    entries = load_blocklist(blocklist) if isinstance(blocklist, str) else list(blocklist)
    blocked = set(_identity_keys(parse_feature_names(entries)))
    candidates = _identity_keys(var.loc[unprefixed])
    hits[unprefixed] |= np.array([key in blocked for key in candidates], dtype=bool)
    return hits
