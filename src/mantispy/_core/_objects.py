"""CellProfiler's per-object tables: their columns, what the links between them mean, and their roll-up into one row per root object.

Every export carries the pipeline that wrote it (``Experiment.csv`` or ``Per_Experiment``), and the module that identified an object says what its link to the parent means.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from fnmatch import fnmatchcase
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


def prefix_columns(frame: pd.DataFrame, obj: str) -> pd.DataFrame:
    """Prefix an object's columns with its name, leaving the join keys and metadata alone."""
    keep = (f"{obj}_", "Metadata_")
    return frame.rename(columns={c: c if c in KEYS or c.startswith(keep) else f"{obj}_{c}" for c in frame.columns})


#: What a link from a child table to a parent object means.
#: ``compartment``: one child per parent, a region of the same cell (IdentifySecondaryObjects, IdentifyTertiaryObjects, ExpandOrShrinkObjects).
#: ``subset``: the child is one of the parent's objects, kept by FilterObjects or MaskObjects.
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
        child_key, parent_keys, kind = _MODULES[module]
        child = settings.get(child_key)
        for parent in (settings.get(key) for key in parent_keys):
            if child and parent and parent != "None":
                links[(child, parent)] = kind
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
        # FilterObjects relabels each additional object with the objects it keeps.
        if module == "FilterObjects":
            for source, target in _relabels(pairs):
                links[(target, source)] = "subset"
                if child:
                    links[(target, child)] = "compartment"
    return links


def _relabels(pairs: Sequence[tuple[str, str]]) -> list[tuple[str, str]]:
    """The ``(object, relabelled object)`` pairs of a FilterObjects module's settings."""
    sources = [value for key, value in pairs if key == "Select additional object to relabel"]
    targets = [value for key, value in pairs if key == "Name the relabeled objects"]
    return [(source, target) for source, target in zip(sources, targets, strict=False) if source != "None"]


def relabelled(text: str) -> dict[str, str]:
    """The objects FilterObjects relabelled in a pipeline, each with the filtered objects it kept.

    CellProfiler writes no ``Parent_`` column for a relabelled object, but its object k is the one around kept object k.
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
) -> tuple[dict[str, dict[str, str]], dict[tuple[str, str], str]]:
    """The kind of every ``Parent_`` link of every table, keyed by child and then by parent.

    Args:
        tables: The object tables, with CellProfiler's unprefixed column names.
        measured: Whether each table holds a measurement of its own, beyond location and links.
        pipeline: The pipeline text, if the export holds it.
        counts: The image table, whose ``Count_<Object>`` columns the classification without a pipeline compares.
        relations: Kinds given by the user, which override any other source.

    Returns:
        For each table, its parent objects and the kind of the link to each; and the ``(child, parent)`` links neither the pipeline nor a name rule classifies, with the kind the tables suggest for each.

    Raises:
        ValueError: A link was made by SplitOrMergeObjects, or a kind in `relations` is unknown.
    """
    check_relations(relations)
    from_pipeline = pipeline_links(pipeline) if pipeline else {}
    given = {(child, parent): kind for child, parents in (relations or {}).items() for parent, kind in parents.items()}
    links: dict[str, dict[str, str]] = {}
    unexplained: dict[tuple[str, str], str] = {}
    for child, frame in tables.items():
        links[child] = {}
        for parent in (column.removeprefix("Parent_") for column in frame.columns if column.startswith("Parent_")):
            kind = given.get((child, parent)) or from_pipeline.get((child, parent))
            if kind is None:
                kind = _by_name(child, parent, tables, counts)
            if kind == "split":
                raise ValueError(
                    f"{child} was made from {parent} by SplitOrMergeObjects, whose objects need not match any one "
                    f"{parent}; pass relations={{{child!r}: {{{parent!r}: ...}}}} to say how to read the link"
                )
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


def unexplained_message(unexplained: Mapping[tuple[str, str], str], pipeline: bool) -> str:
    """What the links in `unexplained` lack, and the ``relations=`` that reads them as the tables suggest."""
    names = ", ".join(f"{child} -> {parent}" for child, parent in sorted(unexplained))
    suggested: dict[str, dict[str, str]] = {}
    for (child, parent), kind in sorted(unexplained.items()):
        suggested.setdefault(child, {})[parent] = kind
    source = "the pipeline does not make them" if pipeline else "the export holds no pipeline"
    return (
        f"cannot tell what the link(s) {names} mean, as {source}; pass relations={suggested} if the pipeline made "
        f"them so (the kinds are {', '.join(LINK_KINDS)})"
    )


def _by_name(child: str, parent: str, tables: Mapping[str, pd.DataFrame], counts: pd.DataFrame) -> str | None:
    """The kind of a link the pipeline does not explain, when the column names or the counts leave no doubt."""
    columns = tables[child].columns
    if any(c.startswith("Distance_") and c.endswith(f"_{parent}") for c in columns) or (
        parent in tables and any(c.startswith(f"Mean_{child}_") for c in tables[parent].columns)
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
    """What a read left out, gathered over its objects and logged once, one warning line per kind."""

    #: The root of the profile, or None for the per-object readers.
    root: str | None
    #: Links nothing classifies, with the kind the tables suggest for each.
    unexplained: dict[tuple[str, str], str] = field(default_factory=dict)
    #: Whether the export held its pipeline, which the message about `unexplained` says.
    pipeline: bool = True
    #: Objects of which one root has several, left out without ``func=``.
    several: set[str] = field(default_factory=set)
    #: Objects with no link to the root.
    unlinked: set[str] = field(default_factory=set)
    #: Per object, how many of its rows link to no root, and how many it has.
    orphans: dict[str, list[int]] = field(default_factory=dict)
    #: Per compartment, how many roots have none.
    missing: dict[str, int] = field(default_factory=dict)
    #: Whether a child rolled up held the ``score=`` column.
    scored: bool = False

    def add_orphans(self, name: str, left_out: int, total: int) -> None:
        """Count `left_out` of `total` rows of `name` that link to no root."""
        counts = self.orphans.setdefault(name, [0, 0])
        counts[0] += left_out
        counts[1] += total

    def log(self) -> None:
        """Log what was left out, at warning level."""
        log = get_logger()
        if self.unexplained:
            log.warning(
                "left out %s: %s",
                sorted({child for child, _ in self.unexplained}),
                unexplained_message(self.unexplained, self.pipeline),
            )
        if self.several:
            log.warning(
                "left out %s, of which one %s can have several; pass func= (for example func=('count', 'mean')) to "
                "roll them into it",
                sorted(self.several),
                self.root,
            )
        if self.unlinked:
            log.warning(
                "left out %s, which are not linked to %s; their counts per image are in uns['mantispy']['image_table']",
                sorted(self.unlinked),
                self.root,
            )
        clauses = []
        if orphans := [f"{left} of {total} {name}" for name, (left, total) in sorted(self.orphans.items()) if left]:
            clauses.append(f"left out {', '.join(orphans)} object(s), which link to no {self.root}")
        clauses += [
            f"{count} {self.root} object(s) have no {name} and get NaN for its features"
            for name, count in sorted(self.missing.items())
            if count
        ]
        if clauses:
            log.warning("%s; the per-object readers keep every row", "; ".join(clauses))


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


def _check_one_to_one(up: np.ndarray, child: str, parent: str) -> None:
    """Refuse a link of `child` to `parent` that is not one to one, `up` giving the parent row of each child row.

    Raises:
        ValueError: A parent has more than one child.
    """
    _, counts = np.unique(up[up >= 0], return_counts=True)
    if (several := int((counts > 1).sum())) > 0:
        raise ValueError(
            f"{child} is linked to {parent} one to one, but {several} {parent} object(s) have more than one {child}. "
            f"Pass relations={{{child!r}: {{{parent!r}: 'aggregate'}}}} to summarise them instead."
        )


def _unique_children(up: np.ndarray, n_parents: int, child: str, parent: str) -> np.ndarray:
    """For each parent row, the one child row that links to it, or -1.

    Raises:
        ValueError: A parent has more than one such child.
    """
    _check_one_to_one(up, child, parent)
    linked = up >= 0
    children = np.full(n_parents, -1)
    children[up[linked]] = np.flatnonzero(linked)
    return children


def _resolve(
    tables: Mapping[str, AnnData], root: str, edges: Sequence[tuple[str, str, str]]
) -> dict[str, tuple[str, np.ndarray, bool, bool]]:
    """How each object reaches `root` along the links.

    ``("join", rows, one_to_one, compartment)`` gives each root row its row of the object (or -1), with whether no root row shares that row and whether every link on the way is a compartment; ``("aggregate", rows, False, False)`` gives each row of the object its root row (or -1).
    """
    keys = {
        name: pd.MultiIndex.from_arrays(
            [
                as_frame(t.obs)["Metadata_ImageID"].astype(str).to_numpy(),
                as_frame(t.obs)["Metadata_ObjectNumber"].to_numpy(),
            ]
        )
        for name, t in tables.items()
    }

    def parents(child: str, parent: str) -> np.ndarray:
        obs = as_frame(tables[child].obs)
        numbers = obs[f"Metadata_{parent}ObjectNumber"].fillna(0).to_numpy()
        rows = keys[parent].get_indexer(
            pd.MultiIndex.from_arrays([obs["Metadata_ImageID"].astype(str).to_numpy(), numbers])
        )
        if (missing := int(((rows < 0) & (numbers > 0)).sum())) > 0:
            raise ValueError(f"{missing} {child} object(s) link to a {parent} object number that is not in its table")
        return rows

    state = {root: ("join", np.arange(tables[root].n_obs), True, True)}
    queue = [root]
    while queue:
        current = queue.pop(0)
        how, rows, one_to_one, compartment = state[current]
        n_current = tables[current].n_obs
        for child, parent, kind in edges:
            if parent == current and child not in state:
                up = parents(child, current)
                if how == "aggregate":
                    state[child] = ("aggregate", _take(rows, up), False, False)
                elif kind != "aggregate":
                    children = _take(_unique_children(up, n_current, child, current), rows)
                    state[child] = ("join", children, one_to_one, compartment and kind == "compartment")
                elif one_to_one:
                    inverse = np.full(n_current, -1)
                    inverse[rows[rows >= 0]] = np.flatnonzero(rows >= 0)
                    state[child] = ("aggregate", _take(inverse, up), False, False)
                else:
                    continue
                queue.append(child)
            elif child == current and parent not in state:
                up = parents(current, parent)
                if how == "join":
                    if kind != "aggregate":
                        _check_one_to_one(up, current, parent)
                    joined = _take(up, rows)
                    state[parent] = (
                        "join",
                        joined,
                        one_to_one and kind != "aggregate",
                        compartment and kind == "compartment",
                    )
                elif kind != "aggregate":
                    unique = _unique_children(up, tables[parent].n_obs, current, parent)
                    state[parent] = ("aggregate", _take(rows, unique), False, False)
                else:
                    continue
                queue.append(parent)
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


def _majority(
    values: pd.Series, codes: np.ndarray, n_root: int, score: np.ndarray | None = None
) -> dict[str, np.ndarray | pd.api.extensions.ExtensionArray]:
    """Per root, the most common value of the children, its fraction, the number of distinct values and whether it ties.

    Missing values are not counted; a tie goes to the smallest value.
    With `score`, also the mean score of the children that hold the winning value.
    """
    present = values.notna().to_numpy()
    codes = codes[present]
    value_codes, uniques = pd.factorize(values[present], sort=True)
    n_values = max(len(uniques), 1)
    pairs, counts = np.unique(codes.astype(np.int64) * n_values + value_codes, return_counts=True)
    roots, kinds = pairs // n_values, pairs % n_values
    n_distinct = np.bincount(roots, minlength=n_root).astype(np.int64)
    total = np.bincount(roots, weights=counts, minlength=n_root)
    # Most children first and, among equal counts, the smallest value, so the first row of each root is its winner.
    order = np.lexsort((kinds, -counts, roots))
    first = order[np.r_[True, roots[order][1:] != roots[order][:-1]]] if len(order) else order
    winner = np.full(n_root, -1)
    winner[roots[first]] = kinds[first]
    top = np.zeros(n_root)
    top[roots[first]] = counts[first]
    has = n_distinct > 0
    tie = np.bincount(roots[counts == top[roots]], minlength=n_root) > 1
    labels = np.asarray(uniques.astype(str), dtype=object)
    majority = np.full(n_root, None, dtype=object)
    majority[has] = labels[winner[has]]
    ties = pd.array(tie, dtype="boolean")
    ties[~has] = pd.NA
    result: dict[str, np.ndarray | pd.api.extensions.ExtensionArray] = {
        "majority": majority,
        "fraction": np.divide(top, total, out=np.full(n_root, np.nan), where=has),
        "n_distinct": n_distinct,
        "tie": ties,
    }
    if score is not None:
        held = (value_codes == winner[codes]) & ~np.isnan(score[present])
        sums = np.bincount(codes[held], weights=score[present][held], minlength=n_root)
        held_counts = np.bincount(codes[held], minlength=n_root)
        result["majority_score"] = np.divide(sums, held_counts, out=np.full(n_root, np.nan), where=held_counts > 0)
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
    strict: bool = False,
    omissions: Omissions | None = None,
    score: str | None = None,
    exclude: ChannelFilter | None = None,
) -> AnnData:
    """One table per `root` object: compartments and ancestors joined, and children rolled up with `func` when it is given.

    What is left out is added to `omissions`, which the caller logs once; without it, it is logged here.

    Raises:
        ValueError: `strict` is set and a compartment row has no root or a root has no compartment, or as :func:`aggregate_objects`.
    """
    report = Omissions(root) if omissions is None else omissions
    stats = tuple(func or ())
    check_relations(relations)
    links = {name: dict(t.uns.get("mantispy", {}).get("links", {})) for name, t in tables.items()}
    for child, parents in (relations or {}).items():
        links.setdefault(child, {}).update(parents)
    skipped = set(carriers(links, {name: t.n_vars > 0 for name, t in tables.items()}))
    # After the carriers are known: a child left without a feature still has a count.
    if exclude is not None:
        tables = {name: exclude.apply(table) for name, table in tables.items()}
    if root not in tables:
        raise ValueError(f"there is no {root!r} table; pass root= one of {candidate_roots(tables)}")
    edges = [
        (child, parent, kind)
        for child, parent, kind in link_edges(links)
        if child in tables and parent in tables and not {child, parent} & skipped
    ]
    state = _resolve(tables, root, edges)
    joined = sorted(name for name, (how, *_) in state.items() if how == "join" and name != root)
    children = sorted(name for name, (how, *_) in state.items() if how == "aggregate")
    report.unlinked |= set(tables) - set(state) - skipped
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
        _, rows, _, compartment = state[name]
        table = tables[name]
        # A subset leaves out the objects it filtered by design, so only a compartment counts its orphans.
        if compartment:
            orphans = table.n_obs - len(np.unique(rows[rows >= 0]))
            missing = int((rows < 0).sum())
            if strict and (orphans or missing):
                raise ValueError(
                    f"{orphans} {name} object(s) have no {root}, and {missing} {root} object(s) have no {name}; "
                    "pass strict=False to leave the first out and give the second NaN for its features"
                )
            report.add_orphans(name, orphans, table.n_obs)
            report.missing[name] = report.missing.get(name, 0) + missing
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
        report.add_orphans(name, int((~linked).sum()), table.n_obs)
        codes = rows[linked]
        child_obs = as_frame(table.obs).loc[linked]
        scores = child_obs[score].to_numpy(dtype=np.float64) if score in child_obs else None
        for column in _identity_columns(child_obs, name):
            for key, values in _majority(child_obs[column], codes, n_root, scores).items():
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
