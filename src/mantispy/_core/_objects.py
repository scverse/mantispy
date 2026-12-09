"""CellProfiler's per-object tables: their columns, what the links between them mean, and their roll-up into one row per root object.

Every export carries the pipeline that wrote it (``Experiment.csv`` or ``Per_Experiment``), and the module that identified an object says what its link to the parent means.
An export that holds CellProfiler's own relationship table (``Object relationships.csv`` or ``Per_RelationshipTypes``) names that module for each link it records.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from fnmatch import fnmatchcase
from functools import cache
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd
from anndata import AnnData

from mantispy._core._numba import MEAN, MEDIAN, STD, group_counts, grouped_stat
from mantispy._core._reduce import get_matrix
from mantispy._core.features import _TEXT_COLUMNS, IDENTITY_GROUPS, annotation
from mantispy._core.frames import as_frame, categorize_metadata
from mantispy._core.logging import get_logger
from mantispy._core.schema import stamp

#: The columns that key a CellProfiler object.
KEYS = ("ImageNumber", "ObjectNumber")


def prefixed(columns: Iterable[str], obj: str) -> list[str]:
    """An object's column names prefixed with its name, leaving the join keys and metadata alone."""
    return [c if c in KEYS or c.startswith((f"{obj}_", "Metadata_")) else f"{obj}_{c}" for c in columns]


def prefix_columns(frame: pd.DataFrame, obj: str) -> pd.DataFrame:
    """Prefix an object's columns with its name, leaving the join keys and metadata alone."""
    return frame.set_axis(prefixed(frame.columns, obj), axis=1)


#: What a link from a child table to a parent object means.
#: ``compartment``: one child per parent, a region of the same cell (IdentifySecondaryObjects, IdentifyTertiaryObjects, ExpandOrShrinkObjects, and the modules that dilate, erode, fill or shrink objects).
#: ``subset``: the child is one of the parent's objects, kept by FilterObjects, MaskObjects, EditObjectsManually or ClassifyObjects.
#: ``aggregate``: many children per parent, related by RelateObjects.
#: ``carrier``: a copy of an object that holds only its link (ResizeObjects, RelateObjects' saved children, the measurement-free input of a filter).
LINK_KINDS = ("compartment", "subset", "aggregate", "carrier")

#: Module name to (setting naming the child, settings naming the parent, link kind).
_MODULES = {
    "IdentifySecondaryObjects": ("Name the objects to be identified", ("Select the input objects",), "compartment"),
    "IdentifyTertiaryObjects": (
        "Name the tertiary objects to be identified",
        ("Select the larger identified objects", "Select the smaller identified objects"),
        "compartment",
    ),
    "ExpandOrShrinkObjects": ("Name the output objects", ("Select the input objects",), "compartment"),
    **dict.fromkeys(
        ("DilateObjects", "ErodeObjects", "FillObjects", "ShrinkToObjectCenters"),
        ("Name the output object", ("Select the input object",), "compartment"),
    ),
    "EditObjectsManually": ("Name the edited objects", ("Select the objects to be edited",), "subset"),
    "ClassifyObjects": ("Name the output objects", ("Select the object name",), "subset"),
    "RelateObjects": ("Child objects", ("Parent objects",), "aggregate"),
    "FilterObjects": ("Name the output objects", ("Select the objects to filter",), "subset"),
    "MaskObjects": ("Name the masked objects", ("Select objects to be masked",), "subset"),
    "ResizeObjects": ("Name the output object", ("Select the input object",), "carrier"),
    "SplitOrMergeObjects": ("Name the new objects", ("Select the input objects",), "split"),
}

#: The compartments a pipeline without its text is assumed to relate one to one, when their counts agree.
_COMPARTMENTS = frozenset({"Cells", "Cytoplasm", "Nuclei"})

_MODULE_RE = re.compile(r"\n(?=[A-Za-z0-9_]+:\[module_num)")
_HEADER_RE = re.compile(r"([A-Za-z0-9_]+):\[module_num:(\d+)\|.*?enabled:(True|False)")


def pipeline_links(text: str) -> dict[tuple[str, str], str]:
    """The ``(child, parent)`` links the enabled modules of a pipeline make, and the kind of each.

    Args:
        text: The pipeline, as CellProfiler stores it in ``Pipeline_Pipeline``.

    Returns:
        A mapping from ``(child, parent)`` object names to one of :data:`LINK_KINDS`, or ``"split"`` for SplitOrMergeObjects.
    """
    links: dict[tuple[str, str], str] = {}
    for block in _MODULE_RE.split(text):
        header = _HEADER_RE.match(block)
        if header is None or header.group(3) != "True" or header.group(1) not in _MODULES:
            continue
        pairs = [line.strip().partition(":")[::2] for line in block.splitlines()[1:]]
        settings: dict[str, str] = {}
        for key, value in pairs:
            settings.setdefault(key, value)
        module = header.group(1)
        # ClassifyObjects makes objects only of the classes it is asked to save, one setting each.
        if module == "ClassifyObjects" and settings.get("Save classes as new object sets?") != "Yes":
            continue
        child_key, parent_keys, kind = _MODULES[module]
        children = [value for key, value in pairs if key == child_key]
        child = children[0] if children else None
        for parent in (settings.get(key) for key in parent_keys):
            if parent and parent != "None":
                links |= dict.fromkeys(((name, parent) for name in children if name), kind)
        if (
            module == "RelateObjects"
            and settings.get("Do you want to save the children with parents as a new object set?") == "Yes"
        ):
            links[(settings.get("Name the output object", ""), str(child))] = "carrier"
        # Discarding the cells that touch the border also discards their nuclei, into a new object the cells then link to.
        primary, new = settings.get("Select the input objects"), settings.get("Name the new primary objects")
        if module == "IdentifySecondaryObjects" and settings.get("Discard the associated primary objects?") == "Yes":
            if primary and new and child:
                links[(new, primary)] = "subset"
                links[(child, new)] = "compartment"
        # FilterObjects relabels each additional object with the objects it keeps, and can keep the others too.
        if module == "FilterObjects":
            for source, target in _relabels(pairs):
                links[(target, source)] = "subset"
                if child:
                    links[(target, child)] = "compartment"
            removed, parent = settings.get("Name the objects removed by the filter"), settings.get(parent_keys[0])
            if settings.get("Keep removed objects as a separate set?") == "Yes" and removed and parent:
                links[(removed, parent)] = "subset"
    return links


def relationship_links(rows: Iterable[Sequence[Any]], pipeline: str | None) -> dict[tuple[str, str], str]:
    """The ``(child, parent)`` links CellProfiler's relationship table records, and the kind of each, as :func:`pipeline_links` gives it.

    Args:
        rows: ``(module, relationship, first object, second object)``, the module by name, or by number as a database records it, which `pipeline` names.
        pipeline: The pipeline text, if the export holds it.
    """
    names = {number: module for module, number, _ in _HEADER_RE.findall(pipeline or "")}
    links: dict[tuple[str, str], str] = {}
    for module, relationship, first, second in rows:
        name = names.get(str(module), str(module))
        # "Removed" relates the smaller objects IdentifyTertiaryObjects removed to the region it made of them.
        if relationship in ("Parent", "Removed") and name in _MODULES and first != second:
            links[(str(second), str(first))] = _MODULES[name][2]
    return links


def _relabels(pairs: Sequence[tuple[str, str]]) -> list[tuple[str, str]]:
    """The ``(object, relabelled object)`` pairs of a FilterObjects module's settings."""
    sources = [value for key, value in pairs if key == "Select additional object to relabel"]
    targets = [value for key, value in pairs if key == "Name the relabeled objects"]
    return [(source, target) for source, target in zip(sources, targets, strict=False) if source != "None"]


def relabelled(text: str) -> dict[str, str]:
    """The objects FilterObjects relabelled in a pipeline, each with the filtered objects it kept.

    A relabelled object k is the one around kept object k, and it has no ``Parent_`` column of them.
    CellProfiler 4.2.8 writes it no ``Parent_`` column at all when the module does not keep the removed objects, as an operator-precedence slip in ``FilterObjects.get_measurement_columns`` drops it; when it keeps them, the column names the object relabelled.
    """
    found: dict[str, str] = {}
    for block in _MODULE_RE.split(text):
        header = _HEADER_RE.match(block)
        if header is None or header.group(3) != "True" or header.group(1) != "FilterObjects":
            continue
        pairs = [line.strip().partition(":")[::2] for line in block.splitlines()[1:]]
        if kept := dict(pairs).get("Name the output objects"):
            found |= {target: kept for _, target in _relabels(pairs)}
    return found


def check_relations(relations: Mapping[str, Mapping[str, str]] | None) -> None:
    """Refuse a kind in `relations` that is not one of :data:`LINK_KINDS`.

    Raises:
        ValueError: A kind is unknown.
    """
    if unknown := {kind for parents in (relations or {}).values() for kind in parents.values()} - set(LINK_KINDS):
        raise ValueError(f"relations= kinds must be among {LINK_KINDS}, got {sorted(unknown)}")


def classify(
    tables: Mapping[str, pd.DataFrame],
    measured: Mapping[str, bool],
    pipeline: str | None,
    counts: pd.DataFrame,
    relations: Mapping[str, Mapping[str, str]] | None,
    columns: Mapping[str, Sequence[str]] | None = None,
    relationships: Iterable[Sequence[Any]] = (),
) -> tuple[dict[str, dict[str, str]], dict[tuple[str, str], str]]:
    """The kind of every ``Parent_`` link of every table, keyed by child and then by parent.

    Args:
        tables: The object tables, with CellProfiler's unprefixed column names.
        measured: Whether each table holds a measurement of its own, beyond location and links.
        pipeline: The pipeline text, if the export holds it.
        counts: The image table, whose ``Count_<Object>`` columns the classification without a pipeline compares.
        relations: Kinds given by the user, which override any other source.
        columns: Every column name of each table, when `tables` holds only some of them.
        relationships: The rows of CellProfiler's relationship table, as :func:`relationship_links` reads them, which the pipeline only fills in.

    Returns:
        For each table, its parent objects and the kind of the link to each, ``"split"`` for a link SplitOrMergeObjects made; and the ``(child, parent)`` links neither the pipeline nor a name rule classifies, with the kind the tables suggest for each.

    Raises:
        ValueError: A kind in `relations` is unknown.
    """
    check_relations(relations)
    names = columns or {name: list(frame.columns) for name, frame in tables.items()}
    known = (pipeline_links(pipeline) if pipeline else {}) | relationship_links(relationships, pipeline)
    given = {(child, parent): kind for child, parents in (relations or {}).items() for parent, kind in parents.items()}
    links: dict[str, dict[str, str]] = {}
    unexplained: dict[tuple[str, str], str] = {}
    for child, frame in tables.items():
        links[child] = {}
        for parent in (column.removeprefix("Parent_") for column in frame.columns if column.startswith("Parent_")):
            kind = given.get((child, parent)) or known.get((child, parent))
            if kind is None:
                kind = _by_name(child, parent, names, counts)
            if kind == "subset" and not measured.get(parent, True):
                kind = "carrier"
            if kind is None:
                unexplained[(child, parent)] = _likely(child, parent, tables, measured)
                continue
            links[child][parent] = kind
    return links, unexplained


def _likely(child: str, parent: str, tables: Mapping[str, pd.DataFrame], measured: Mapping[str, bool]) -> str:
    """The kind a link the pipeline does not explain most likely has, offered to the user to confirm.

    A child without measurements is a copy that carries the link, a parent with several children aggregates them, and otherwise the child is a compartment of its parent.
    """
    if not measured.get(child, True):
        return "carrier"
    frame = tables[child]
    linked = frame.loc[frame[f"Parent_{parent}"].fillna(0) > 0, ["ImageNumber", f"Parent_{parent}"]]
    return "aggregate" if linked.duplicated().any() else "compartment"


def _by_name(child: str, parent: str, names: Mapping[str, Sequence[str]], counts: pd.DataFrame) -> str | None:
    """The kind of a link the pipeline does not explain, when the column names or the counts leave no doubt."""
    if any(c.startswith("Distance_") and c.endswith(f"_{parent}") for c in names[child]) or (
        parent in names and any(c.startswith(f"Mean_{child}_") for c in names[parent])
    ):
        return "aggregate"
    pair = (f"Count_{child}", f"Count_{parent}")
    if {child, parent} <= _COMPARTMENTS and set(pair) <= set(counts.columns):
        if counts[pair[0]].equals(counts[pair[1]]):
            return "compartment"
    return None


def carriers(links: Mapping[str, Mapping[str, str]], measured: Mapping[str, bool]) -> list[str]:
    """The tables that only carry links: measurement-free, and every link they take part in a carrier link."""
    involved: dict[str, list[str]] = {}
    for child, parents in links.items():
        for parent, kind in parents.items():
            involved.setdefault(child, []).append(kind)
            involved.setdefault(parent, []).append(kind)
    return sorted(
        name for name, kinds in involved.items() if not measured.get(name, True) and set(kinds) == {"carrier"}
    )


def link_edges(links: Mapping[str, Mapping[str, str]]) -> Sequence[tuple[str, str, str]]:
    """The links as sorted ``(child, parent, kind)`` triples.

    A carrier is a copy of its object, so where both ends are kept its link joins them one to one, as a subset does.
    """
    return sorted((child, parent, kind) for child, parents in links.items() for parent, kind in parents.items())


def recorded_links(
    tables: Mapping[str, AnnData], relations: Mapping[str, Mapping[str, str]] | None
) -> dict[str, dict[str, str]]:
    """The links each table records in ``uns["mantispy"]["links"]``, with `relations` over them.

    Raises:
        ValueError: A kind in `relations` is unknown.
    """
    check_relations(relations)
    links = {name: dict(t.uns.get("mantispy", {}).get("links", {})) for name, t in tables.items()}
    for child, parents in (relations or {}).items():
        links.setdefault(child, {}).update(parents)
    return links


class ChannelFilter:
    """The features to leave out by channel: names or globs, gathered over a read which of them matched."""

    def __init__(self, patterns: str | Sequence[str] = ()) -> None:
        self.patterns = [patterns] if isinstance(patterns, str) else list(patterns)
        self.matched: set[str] = set()

    def apply(self, adata: AnnData) -> AnnData:
        """`adata` without the features measured in a matching channel, alone or as one of a pair."""
        if not self.patterns:
            return adata
        channels = as_frame(adata.var)["channel"]
        dropped: set[str] = set()
        for value in channels.dropna().unique():
            hits = [p for p in self.patterns if any(fnmatchcase(name, p) for name in str(value).split("|"))]
            self.matched.update(hits)
            if hits:
                dropped.add(value)
        return adata[:, ~channels.isin(dropped).to_numpy()].copy() if dropped else adata

    def check(self) -> None:
        """Refuse a pattern no channel of the read matched.

        Raises:
            ValueError: A pattern matched no channel.
        """
        if unmatched := [pattern for pattern in self.patterns if pattern not in self.matched]:
            raise ValueError(f"exclude_channels: no feature was measured in a channel matching {unmatched}")


@dataclass
class Omissions:
    """What a roll-up left out, gathered over its exports and logged once.

    The problems of the links themselves are findings of :func:`mantispy._core._links.check`, not omissions.
    """

    #: The root of the profile.
    root: str | None
    #: Objects of which one root has several, left out without ``func=``.
    several: set[str] = field(default_factory=set)
    #: Whether a child rolled up held the ``score=`` column.
    scored: bool = False

    def log(self) -> None:
        """Log what was left out, at warning level."""
        if self.several:
            get_logger().warning(
                "left out %s, of which one %s can have several; pass func= (for example func=('count', 'mean')) to "
                "roll them into it",
                sorted(self.several),
                self.root,
            )


#: The statistics a child's features are rolled into its root with; ``count`` is the number of children.
STATISTICS = ("count", "mean", "median", "std")
_KERNELS = {"mean": MEAN, "median": MEDIAN, "std": STD}


#: NamesAndTypes' record of where in a file each image sat, which the per-object tables keep and a profile does not.
_FILE_BOOKKEEPING = ("Metadata_ChannelNumber", "Metadata_FileLocation", "Metadata_Frame", "Metadata_Series")
#: CellProfiler's columns of an object that place it or link it rather than measure it, which the per-object tables keep in ``obs`` and a profile does not: its locations, number, child counts, parent links and distances, its neighbours' numbers and its per-parent means of them.
_OBJECT_BOOKKEEPING = re.compile(
    r"_(Location_.+|AreaShape_(Center|BoundingBox).+|Number_Object_Number|Children_.+_Count|Parent_.+|Distance_.+"
    r"|Neighbors_\w*ObjectNumber\w*)$|_Mean_"
)


def profile_obs(obs: pd.DataFrame) -> pd.DataFrame:
    """`obs` of a profile without CellProfiler's bookkeeping.

    The identity the schema asks for (image and object numbers, plate, well, site, centroid, the numbers of joined objects) stays.
    """
    return obs.drop(
        columns=[
            column
            for column in obs.columns
            if column in _FILE_BOOKKEEPING
            or (not column.startswith("Metadata_") and _OBJECT_BOOKKEEPING.search(column))
        ]
    )


def statistics(func: str | Sequence[str]) -> tuple[str, ...]:
    """`func` as a tuple of statistic names.

    Raises:
        ValueError: A name is not one of :data:`STATISTICS`, or none is given.
    """
    names = (func,) if isinstance(func, str) else tuple(func) if isinstance(func, Sequence) else ()
    if not names or not set(names) <= set(STATISTICS):
        raise ValueError(f"func must name one or more of {STATISTICS}, got {func!r}")
    return names


def candidate_roots(tables: Mapping[str, AnnData]) -> list[str]:
    """Every object a root can be, those without a feature marked as such."""
    return sorted(name if tables[name].n_vars else f"{name} (no features)" for name in tables)


def _take(values: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """``values[rows]``, with -1 where a row is -1."""
    return np.where(rows >= 0, values[np.clip(rows, 0, None)] if len(values) else -1, -1)


def _unique_children(up: np.ndarray, n_parents: int) -> np.ndarray:
    """For each parent row, the child row that links to it, or -1; the last one where several do, which the checks refuse."""
    linked = up >= 0
    children = np.full(n_parents, -1)
    children[up[linked]] = np.flatnonzero(linked)
    return children


def obs_keys(tables: Mapping[str, AnnData]) -> dict[str, pd.DataFrame]:
    """The key columns of each table as CellProfiler names them, read back from ``obs``.

    ``ImageNumber`` holds ``Metadata_ImageID``, and ``Parent_<Object>`` the link to each other table.
    """
    keys = {}
    for name, table in tables.items():
        obs = as_frame(table.obs)
        columns: dict[str, Any] = {
            "ImageNumber": obs["Metadata_ImageID"].astype(str).to_numpy(),
            "ObjectNumber": obs["Metadata_ObjectNumber"].to_numpy(),
        }
        for parent in tables:
            if parent != name and (column := f"Metadata_{parent}ObjectNumber") in obs:
                columns[f"Parent_{parent}"] = obs[column].to_numpy()
        for column in obs.columns:
            if column.startswith(f"{name}_Children_") and column.endswith("_Count"):
                columns[column.removeprefix(f"{name}_")] = obs[column].to_numpy()
        keys[name] = pd.DataFrame(columns)
    return keys


def parent_rows(keys: Mapping[str, pd.DataFrame], child: str, parent: str) -> np.ndarray:
    """The row of `parent` each row of `child` links to, or -1, `keys` holding the key columns of each table."""
    frame, other = keys[child], keys[parent]
    index = pd.MultiIndex.from_arrays([other["ImageNumber"].to_numpy(), other["ObjectNumber"].to_numpy()])
    numbers = frame[f"Parent_{parent}"].fillna(0).to_numpy()
    return index.get_indexer(pd.MultiIndex.from_arrays([frame["ImageNumber"].to_numpy(), numbers]))


#: How an object reaches the root: ``("join", rows, one_to_one, compartment)`` or ``("aggregate", rows, False, False)``.
State = tuple[str, np.ndarray, bool, bool]


def _pairs(state: State, n_rows: int) -> tuple[np.ndarray, np.ndarray]:
    """The ``(root row, object row)`` pairs of `state`, encoded as one integer each, and their object rows."""
    how, rows, *_ = state
    if how == "join":
        roots = np.flatnonzero(rows >= 0)
        objects = rows[roots]
    else:
        objects = np.flatnonzero(rows >= 0)
        roots = rows[objects]
    return roots.astype(np.int64) * max(n_rows, 1) + objects, objects


def resolve(
    keys: Mapping[str, pd.DataFrame],
    root: str,
    links: Mapping[str, Mapping[str, str]],
    skipped: Collection[str] = (),
    conflicts: dict[str, np.ndarray] | None = None,
) -> dict[str, State]:
    """How each object reaches `root` along the links between the tables of `keys`, none of them a carrier in `skipped`.

    ``("join", rows, one_to_one, compartment)`` gives each root row its row of the object (or -1), with whether no root row shares that row and whether every link on the way is a compartment; ``("aggregate", rows, False, False)`` gives each row of the object its root row (or -1).
    The first path found decides. With `conflicts`, every other path is followed too, and the rows of each object two paths give different root rows are added to it.
    """
    parents = cache(lambda child, parent: parent_rows(keys, child, parent))
    present = keys.keys() - set(skipped)
    edges = [(child, parent, kind) for child, parent, kind in link_edges(links) if {child, parent} <= present]

    def down(state: State, child: str, current: str, kind: str) -> State | None:
        how, rows, one_to_one, compartment = state
        up = parents(child, current)
        if how == "aggregate":
            return "aggregate", _take(rows, up), False, False
        if kind != "aggregate":
            children = _take(_unique_children(up, len(keys[current])), rows)
            return "join", children, one_to_one, compartment and kind == "compartment"
        if not one_to_one:
            return None
        inverse = np.full(len(keys[current]), -1)
        inverse[rows[rows >= 0]] = np.flatnonzero(rows >= 0)
        return "aggregate", _take(inverse, up), False, False

    def up_to(state: State, current: str, parent: str, kind: str) -> State | None:
        how, rows, one_to_one, compartment = state
        up = parents(current, parent)
        if how == "join":
            return "join", _take(up, rows), one_to_one and kind != "aggregate", compartment and kind == "compartment"
        if kind == "aggregate":
            return None
        return "aggregate", _take(rows, _unique_children(up, len(keys[parent]))), False, False

    state: dict[str, State] = {root: ("join", np.arange(len(keys[root])), True, True)}
    queue = [root]
    while queue:
        current = queue.pop(0)
        for child, parent, kind in edges:
            if child == parent or current not in (child, parent):
                continue
            other = child if parent == current else parent
            if other in state and conflicts is None:
                continue
            if parent == current:
                candidate = down(state[current], child, current, kind)
            else:
                candidate = up_to(state[current], current, parent, kind)
            if candidate is None:
                continue
            if other not in state:
                state[other] = candidate
                queue.append(other)
            elif conflicts is not None:
                n_rows = len(keys[other])
                first, first_rows = _pairs(state[other], n_rows)
                second, second_rows = _pairs(candidate, n_rows)
                differ = np.intersect1d(
                    np.intersect1d(first_rows, second_rows), np.setxor1d(first, second) % max(n_rows, 1)
                )
                if len(differ):
                    conflicts[other] = np.union1d(conflicts.get(other, differ), differ)
    return state


def _gather(values: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """Rows of `values` in the order of `rows`, NaN where a row is -1."""
    taken = values[np.clip(rows, 0, None)] if len(values) else np.empty((len(rows), *values.shape[1:]))
    if (rows < 0).any():
        taken = taken.astype(np.result_type(taken.dtype, np.float64) if taken.dtype.kind != "f" else taken.dtype)
        taken[rows < 0] = np.nan
    return taken


def _gather_column(column: pd.Series, rows: np.ndarray) -> np.ndarray:
    values = column.to_numpy()
    if not (rows < 0).any():
        return values[rows]
    if column.dtype.kind in "iufb":
        return _gather(values.astype(np.float64), rows)
    taken = values.astype(object)[np.clip(rows, 0, None)]
    taken[rows < 0] = None
    return taken


def categorical_annotation(var: pd.DataFrame, variables: Sequence[pd.DataFrame]) -> pd.DataFrame:
    """`var`, stacked from `variables`, with each text annotation one categorical holding the categories of all of them.

    Concatenating categoricals with different categories degrades them to object.
    """
    for column in (c for c in [*_TEXT_COLUMNS, "aggregation", "parent"] if c in var):
        known = [
            v[column].cat.categories
            for v in variables
            if column in v and isinstance(v[column].dtype, pd.CategoricalDtype)
        ]
        categories = sorted(set().union(*known, var[column].dropna().unique()))
        var[column] = pd.Categorical(var[column], categories=categories)
    return var


def _identity_columns(obs: pd.DataFrame, name: str) -> list[str]:
    """The columns of a child's ``obs`` that name a value rather than measure one: text, and integer identity groups."""
    identity = tuple(f"{name}_{group}_" for group in IDENTITY_GROUPS)
    return [
        column
        for column in obs.columns
        if column.startswith(f"{name}_")
        and (
            not pd.api.types.is_numeric_dtype(obs[column])
            or (pd.api.types.is_integer_dtype(obs[column]) and column.startswith(identity))
        )
    ]


def _unanimous(
    values: pd.Series, codes: np.ndarray, n_root: int, score: np.ndarray | None = None
) -> dict[str, np.ndarray]:
    """Per root, the value all its children with one agree on, as text, or missing where they disagree or none has one.

    With `score`, also the mean score of the children that made the call.
    """
    present = values.notna().to_numpy()
    codes = codes[present]
    value_codes, uniques = pd.factorize(values[present], sort=True)
    first = np.full(n_root, -1)
    # Reversed, so the first child of each root writes last.
    first[codes[::-1]] = value_codes[::-1]
    disagree = np.bincount(codes, weights=value_codes != first[codes], minlength=n_root) > 0
    called = (first >= 0) & ~disagree
    call = np.full(n_root, None, dtype=object)
    call[called] = np.asarray(uniques.astype(str), dtype=object)[first[called]]
    result = {"call": call}
    if score is not None:
        held = called[codes] & ~np.isnan(score[present])
        sums = np.bincount(codes[held], weights=score[present][held], minlength=n_root)
        held_counts = np.bincount(codes[held], minlength=n_root)
        result["call_score"] = np.divide(sums, held_counts, out=np.full(n_root, np.nan), where=held_counts > 0)
    return result


def replaced_means(var: pd.DataFrame, stats: Sequence[str]) -> np.ndarray:
    """Where `var` holds CellProfiler's own ``<Parent>_Mean_<Child>_`` columns of a child rolled up with ``"mean"``, which the roll-up replaces."""
    if "mean" not in stats or "aggregation" not in var:
        return np.zeros(len(var), dtype=bool)
    own = var["aggregation"].isna().to_numpy()
    children = set(var.loc[~own, "object"].dropna().astype(str))
    owners = set(var.loc[own, "object"].dropna().astype(str))
    means = tuple(f"{owner}_Mean_{child}_" for owner in owners for child in children)
    return own & var.index.str.startswith(means) if means else np.zeros(len(var), dtype=bool)


def combine(
    tables: Mapping[str, AnnData],
    root: str,
    *,
    func: Sequence[str] | None,
    relations: Mapping[str, Mapping[str, str]] | None = None,
    omissions: Omissions | None = None,
    score: str | None = None,
    exclude: ChannelFilter | None = None,
) -> AnnData:
    """One table per `root` object: compartments and ancestors joined, and children rolled up with `func` when it is given.

    The links are trusted: the caller has checked them with :func:`mantispy._core._links.check_tables` or as the readers do.
    What is left out is added to `omissions`, which the caller logs once; without it, it is logged here.

    Raises:
        ValueError: There is no `root` table, or two result columns share a name.
        KeyError: `score` is not a column of a child rolled into `root`.
    """
    report = Omissions(root) if omissions is None else omissions
    stats = tuple(func or ())
    links = recorded_links(tables, relations)
    skipped = set(carriers(links, {name: t.n_vars > 0 for name, t in tables.items()}))
    # After the carriers are known: a child left without a feature still has a count.
    if exclude is not None:
        tables = {name: exclude.apply(table) for name, table in tables.items()}
    if root not in tables:
        raise ValueError(f"there is no {root!r} table; pass root= one of {candidate_roots(tables)}")
    state = resolve(obs_keys(tables), root, links, skipped)
    joined = sorted(name for name, (how, *_) in state.items() if how == "join" and name != root)
    children = sorted(name for name, (how, *_) in state.items() if how == "aggregate")
    if children and func is None:
        report.several |= set(children)
        children = []

    base = tables[root]
    n_root = base.n_obs
    obs = as_frame(base.obs).copy()
    blocks: list[np.ndarray] = [get_matrix(base)]
    variables: list[pd.DataFrame] = [as_frame(base.var)]
    gathered: dict[str, Any] = {}
    for name in joined:
        _, rows, *_ = state[name]
        table = tables[name]
        blocks.append(_gather(get_matrix(table), rows))
        variables.append(as_frame(table.var))
        table_obs = as_frame(table.obs)
        gathered[f"Metadata_{name}ObjectNumber"] = _gather_column(table_obs["Metadata_ObjectNumber"], rows)
        for column in table_obs.columns:
            if column.startswith(f"{name}_") and not _OBJECT_BOOKKEEPING.search(column):
                gathered[column] = _gather_column(table_obs[column], rows)
    # Added in one concat: inserting one column at a time into a wide table trips pandas' fragmentation warning.
    for column in [c for c in gathered if c in obs]:
        obs[column] = gathered.pop(column)
    obs = pd.concat([obs, pd.DataFrame(gathered, index=obs.index)], axis=1)

    held = score is not None and any(score in tables[name].obs for name in children)
    report.scored |= held
    # A read of several exports checks once that any of them held it.
    if score is not None and not held and omissions is None:
        raise KeyError(f"score {score!r} is not a column of the objects rolled into {root}: {children}")
    named: dict[str, Any] = {}
    for name in children:
        _, rows, *_ = state[name]
        table = tables[name]
        linked = rows >= 0
        codes = rows[linked]
        child_obs = as_frame(table.obs).loc[linked]
        scores = child_obs[score].to_numpy(dtype=np.float64) if score in child_obs else None
        for column in _identity_columns(child_obs, name):
            for key, values in _unanimous(child_obs[column], codes, n_root, scores).items():
                named[f"{column}_{key}"] = values
        if "count" in stats:
            blocks.append(group_counts(codes, n_root).astype(np.float64)[:, None])
            variables.append(
                annotation(
                    [f"{name}_count"],
                    object=name,
                    feature_group="Count",
                    feature="count",
                    feature_kind="derived",
                    aggregation="count",
                    parent=root,
                )
            )
        X = get_matrix(table)[linked]
        for stat in (s for s in stats if s != "count" and table.n_vars):
            blocks.append(grouped_stat(X, codes, n_root, _KERNELS[stat], ddof=1))
            var = as_frame(table.var).copy()
            var.index = pd.Index([f"{feature}_{stat}" for feature in var.index])
            var["aggregation"] = stat
            var["parent"] = root
            variables.append(var)

    keep = ~replaced_means(pd.concat(variables), stats)
    var = categorical_annotation(pd.concat(variables).loc[keep], variables)
    if var.index.has_duplicates:
        raise ValueError(f"the rolled-up columns repeat names: {sorted(set(var.index[var.index.duplicated()]))[:5]}")
    if named:
        obs = pd.concat([obs, pd.DataFrame(named, index=obs.index)], axis=1)
    X = np.hstack(blocks)[:, keep]
    result = ad.AnnData(X=X, obs=categorize_metadata(profile_obs(obs)), var=var)
    stamp(result, resolution="object")
    store = base.uns.get("mantispy", {})
    if "image_table" in store:
        result.uns["mantispy"]["image_table"] = store["image_table"]
    if omissions is None:
        report.log()
    return result
