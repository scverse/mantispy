"""Check the links between the object tables of a CellProfiler export before they are read or rolled up.

The checks build the object graph from the key columns alone (``ImageNumber``, ``ObjectNumber``, ``Parent_*``, ``Children_*_Count`` and the image table's ``Count_*``) and return :class:`~mantispy._core.schema.Finding` objects.
The readers act on them: they raise on the errors, log the warnings once and leave out what a warning names.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import replace
from graphlib import CycleError, TopologicalSorter
from typing import Any, Literal

import numpy as np
import pandas as pd
from anndata import AnnData

from mantispy._core._objects import (
    LINK_KINDS,
    carriers,
    classify,
    link_edges,
    obs_keys,
    parent_rows,
    pipeline_links,
    recorded_links,
    relabelled,
    relationship_links,
    resolve,
)
from mantispy._core.logging import get_logger
from mantispy._core.schema import Finding, LinkGraph, ValidationReport

#: The columns the checks read: the keys of an object, its links, its child counts and the image table's object counts.
KEY_COLUMNS = re.compile(r"ImageNumber|ObjectNumber|Number_Object_Number|Parent_.+|Children_.+_Count|Count_.+")
#: The warnings ``strict=True`` turns into errors.
PROMOTED = frozenset({"ref.orphan", "ref.missing_table", "ref.count_mismatch", "card.children_count", "path.unlinked"})
#: The errors after which the paths are not followed, as they would disagree for the same reason.
_STRUCTURAL = frozenset({"link.split", "link.cycle", "ref.dangling", "card.compartment", "card.subset"})
_STRICT = " Pass strict=False to warn and read on."
_EXPORTER = "ExportToSpreadsheet (or ExportToDatabase)"


def is_key(column: str) -> bool:
    """Whether the checks read `column`."""
    return KEY_COLUMNS.fullmatch(column) is not None


def key_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """The key columns of a table."""
    return frame[[c for c in frame.columns if is_key(c)]]


def prepare(
    objects: Mapping[str, pd.DataFrame], pipeline: str | None
) -> tuple[dict[str, pd.DataFrame], dict[str, str], dict[str, list[str]]]:
    """The object tables with a row, each relabelled object linked to the objects FilterObjects kept, and no link to an object without a table.

    Returns:
        The tables; the relabelled objects with the object each is linked to; and per table, the objects without a table it linked to.
    """
    tables = {name: frame for name, frame in objects.items() if len(frame)}
    relabels: dict[str, str] = {}
    # A relabelled object has no Parent_ column of the objects FilterObjects kept, and their numbers.
    for name, kept in (relabelled(pipeline) if pipeline else {}).items():
        if name in tables and kept in tables and f"Parent_{kept}" not in tables[name]:
            # concat, as inserting into a wide table trips pandas' fragmentation warning.
            tables[name] = pd.concat([tables[name], tables[name]["ObjectNumber"].rename(f"Parent_{kept}")], axis=1)
            relabels[name] = kept
    unexported: dict[str, list[str]] = {}
    for name, frame in tables.items():
        if dangling := [
            c for c in frame.columns if c.startswith("Parent_") and c.removeprefix("Parent_") not in tables
        ]:
            unexported[name] = [c.removeprefix("Parent_") for c in dangling]
            tables[name] = frame.drop(columns=dangling)
    return tables, relabels, unexported


Severity = Literal["error", "warning", "info"]


def _keys(images: Iterable[Any], numbers: Iterable[Any]) -> tuple[tuple[Any, int], ...]:
    """Up to five ``(image, object)`` keys, as plain Python values."""
    return tuple(
        (image.item() if hasattr(image, "item") else image, int(number))
        for image, number in list(zip(images, numbers, strict=True))[:5]
    )


def _found(
    code: str,
    severity: Severity,
    objects: tuple[str, ...],
    frame: pd.DataFrame,
    mask: np.ndarray,
    message: str,
    fix: str | None = None,
    name: str | None = None,
) -> Finding:
    """A finding about the rows of `frame`, a table of `name` or else of the first of `objects`, where `mask` holds.

    ``{count}``, ``{total}`` and ``{where}`` in `message` are filled in, the last with the image and object of the first row.
    """
    rows = np.flatnonzero(mask)
    image, number = frame["ImageNumber"].to_numpy()[rows], frame["ObjectNumber"].to_numpy()[rows]
    where = f"image {image[0]}" + (f", {name or objects[0]} {number[0]}" if number[0] else "")
    message = message.replace("{count}", str(len(rows))).replace("{total}", str(len(mask))).replace("{where}", where)
    return Finding(code, severity, objects, len(rows), len(mask), _keys(image, number), fix, message)


def _span(frame: pd.DataFrame, image: Any, name: str) -> str:
    """The objects `frame` holds in `image`, as ``"Nuclei 1 to 85"`` or ``"no Nuclei"``."""
    numbers = frame.loc[frame["ImageNumber"].to_numpy() == image, "ObjectNumber"]
    return f"{name} {numbers.min()} to {numbers.max()}" if len(numbers) else f"no {name}"


def _duplicates(keys: Mapping[str, pd.DataFrame], image: pd.DataFrame) -> list[Finding]:
    """The tables in which two rows share a key: an image number in the image table, an image and object number in an object table."""
    found = []
    for name, frame in [("Image", image[["ImageNumber"]].assign(ObjectNumber=0)), *sorted(keys.items())]:
        if (repeated := frame.duplicated(["ImageNumber", "ObjectNumber"]).to_numpy()).any():
            message = (
                f"The {name} table holds {{count}} of {{total}} rows whose key another row holds too, such as {{where}}. "
                "Exports appended to the same files twice, or runs merged into one table whose ImageNumber restarts "
                "at 1, repeat keys."
            )
            fix = "Write each run to a folder of its own and pass the folders to read_cellprofiler as a list."
            found.append(_found("key.duplicate", "error", (name,), frame, repeated, message, fix))
    return found


def _unexplained(child: str, parent: str, kind: str, pipeline: bool, root: bool) -> Finding:
    """A link nothing classifies, with the kind the tables suggest."""
    argument = f"relations={{{child!r}: {{{parent!r}: {kind!r}}}}}"
    if pipeline:
        cause = "no module of the pipeline the export holds makes it that mantispy knows, nor does a relationship table"
        fix = (
            f"Pass {argument} if the module that made {child} makes that kind of link (one of {', '.join(LINK_KINDS)})."
        )
    else:
        cause = "the export holds no pipeline, which ExportToSpreadsheet writes to Experiment.csv"
        fix = (
            f"Export the Experiment table, which holds the pipeline, or pass {argument} if that is what the link means."
        )
    outcome = f"{child} cannot be the root of a profile" if root else f"The read leaves {child} out"
    message = f"Nothing says what the link from {child} to {parent} means, as {cause}. {outcome}."
    return Finding("link.unexplained", "error" if root else "warning", (child, parent), fix=fix, message=message)


def _dangling(
    tables: Mapping[str, pd.DataFrame],
    parent: str,
    lost: Sequence[tuple[str, np.ndarray]],
    knock_on: Sequence[tuple[str, str, int]],
) -> Finding:
    """One finding for the objects of `parent` that the rows of `lost` name and its table lacks, with what follows from it."""
    owner = tables[parent]
    named = pd.concat(
        [
            pd.DataFrame(
                {"image": tables[c]["ImageNumber"].to_numpy()[m], "number": tables[c][f"Parent_{parent}"].to_numpy()[m]}
            )
            for c, m in lost
        ]
    ).drop_duplicates()
    child, mask = lost[0]
    frame, row = tables[child], np.flatnonzero(mask)[0]
    image, number, named_as = (frame[c].iloc[row] for c in ("ImageNumber", "ObjectNumber", f"Parent_{parent}"))
    who = " and ".join(f"{int(m.sum())} {c}" for c, m in lost)
    message = (
        f"{who} link to {parent} objects the {parent} table lacks, such as image {image}, {child} {number} names "
        f"{parent} {int(named_as)}, but image {image} has {_span(owner, image, parent)}."
    )
    if knock_on:
        message += (
            " So " + ", and ".join(f"{p}'s Children_{c}_Count disagrees in {n} {p}" for c, p, n in knock_on) + "."
        )
    message += f" The {parent} table was cut or filtered after the export, or comes from another run than the rest."
    fix = (
        f"Export {parent} and the tables that link to it from one run of the pipeline and read them as written; "
        "filter the profile after reading instead."
    )
    examples = _keys(named["image"], named["number"])
    return Finding(
        "ref.dangling", "error", (parent, *(c for c, _ in lost)), len(named), len(owner), examples, fix, message
    )


def check(
    objects: Mapping[str, pd.DataFrame],
    image: pd.DataFrame,
    *,
    measured: Mapping[str, bool],
    links: Mapping[str, Mapping[str, str]] | None = None,
    pipeline: str | None = None,
    relations: Mapping[str, Mapping[str, str]] | None = None,
    columns: Mapping[str, Sequence[str]] | None = None,
    relabels: Mapping[str, str] | None = None,
    unexported: Mapping[str, Sequence[str]] | None = None,
    relationships: Iterable[Sequence[Any]] = (),
    root: str | None = None,
    exported: bool = True,
) -> ValidationReport:
    """Check the links of an export's tables, as :func:`prepare` leaves them.

    Args:
        objects: The object tables, whole or only their key columns, with CellProfiler's unprefixed names.
        image: The image table, at least ``ImageNumber`` and its ``Count_<Object>`` columns.
        measured: Whether each table holds a measurement of its own.
        links: The kind of each link, by child and then by parent; without it, the links are classified from `pipeline`, `relationships`, `relations` and `columns`.
        pipeline: The pipeline text, if the export holds it.
        relations: Kinds given by the user, which override any other source.
        columns: Every column name of each table, when `objects` holds only some of them.
        relabels: The objects FilterObjects relabelled, with the object each is linked to.
        unexported: Per table, the objects without a table it links to, which :func:`prepare` dropped the links to.
        relationships: The rows of CellProfiler's relationship table.
        root: The object a profile has one row per, or ``None`` for the per-object tables.
        exported: Whether the tables are as CellProfiler wrote them, so that their counts of objects hold; tables in memory may have been filtered.

    Raises:
        ValueError: A kind in `relations` is unknown.
    """
    keys, counts = {name: key_frame(frame) for name, frame in objects.items()}, key_frame(image)
    if found := _duplicates(keys, counts):
        return ValidationReport.of(found, LinkGraph({name: len(frame) for name, frame in keys.items()}, {}))
    unexplained: dict[tuple[str, str], str] = {}
    if links is None:
        links, unexplained = classify(objects, measured, pipeline, image, relations, columns, relationships)
    found = [
        _unexplained(child, parent, kind, pipeline is not None, child == root)
        for (child, parent), kind in sorted(unexplained.items())
    ]
    # A table with a link nothing explains is left out of the read.
    tables = {name: frame for name, frame in keys.items() if name not in {child for child, _ in unexplained}}
    linked = [child for child in sorted(links) if child in tables]
    for child, parent in [(c, p) for c in linked for p, kind in links[c].items() if kind == "split"]:
        message = (
            f"{child} was made from {parent} by SplitOrMergeObjects, whose objects need not match any one {parent}."
        )
        fix = f"Pass relations={{{child!r}: {{{parent!r}: ...}}}} with what the split made, such as 'aggregate' for several {child} in one {parent}."
        found.append(Finding("link.split", "error", (child, parent), fix=fix, message=message))
    kept = {child: {p: k for p, k in links[child].items() if k != "split" and p in keys} for child in linked}
    # The links to a table left out stay in what the read records, and are not checked.
    checked = {child: {p: k for p, k in parents.items() if p in tables} for child, parents in kept.items()}
    try:
        TopologicalSorter(checked).prepare()
    except CycleError as error:
        cycle = error.args[1][::-1]
        message = f"The links form a cycle, {' -> '.join(cycle)}, which no CellProfiler module makes."
        fix = "Check relations= and the Parent_ columns of these tables, which an edit after the export can change."
        found.append(Finding("link.cycle", "error", tuple(cycle), fix=fix, message=message))
    skipped = set(carriers(kept, measured))
    found += [
        Finding(
            "link.relabel",
            "info",
            (name, by),
            message=f"{name} was relabelled by FilterObjects and is linked to {by} by object number.",
        )
        for name, by in sorted((relabels or {}).items())
        if name in tables
    ]
    # A subset needs no table of the objects it was filtered from, as JUMP's Cells of its CellsIncludingEdges.
    filtered = (pipeline_links(pipeline) if pipeline else {}) | relationship_links(relationships, pipeline)
    filtered |= {
        (child, parent): kind for child, parents in (relations or {}).items() for parent, kind in parents.items()
    }
    for name, missing in sorted((unexported or {}).items()):
        for parent in (p for p in missing if name in tables):
            if filtered.get((name, parent)) in ("subset", "carrier"):
                message = f"{name} were filtered from {parent}, which the export has no table of; the link is left out."
                found.append(Finding("ref.missing_table", "info", (parent, name), message=message))
                continue
            counted = f"Count_{parent}" in counts and (counts[f"Count_{parent}"].fillna(0) > 0).any()
            message = f"The export has no {parent} table, but {name} link to {parent}" + (
                " and the image table counts them." if counted else "."
            )
            fix = f"Select {parent} in {_EXPORTER} and re-run, or put the file back."
            found.append(Finding("ref.missing_table", "error", (parent, name), fix=fix, message=message))

    lost: dict[str, list[tuple[str, np.ndarray]]] = {}
    wrong: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}
    for child, parent, kind in link_edges(checked):
        frame, owner = tables[child], tables[parent]
        up = parent_rows(tables, child, parent)
        if (dangling := (up < 0) & (frame[f"Parent_{parent}"].fillna(0).to_numpy() > 0)).any():
            lost.setdefault(parent, []).append((child, dangling))
        children = np.bincount(up[up >= 0], minlength=len(owner))
        if kind in ("compartment", "subset") and (several := children > 1).any():
            message = (
                f"{child} is linked to {parent} one to one, but {{count}} {parent} have more than one {child}, "
                f"such as {{where}}."
            )
            fix = f"Pass relations={{{child!r}: {{{parent!r}: 'aggregate'}}}} to summarise them instead."
            found.append(_found(f"card.{kind}", "error", (child, parent), owner, several, message, fix, parent))
        if kind == "subset" and len(frame) > len(owner):
            message = f"{child} is a subset of {parent} but has {len(frame)} rows to its {len(owner)}."
            fix = f"Check that {child} and {parent} come from one run of the pipeline."
            found.append(
                Finding("card.subset", "error", (child, parent), len(frame), len(owner), message=message, fix=fix)
            )
        column = f"Children_{child}_Count"
        if exported and column in owner and (disagree := owner[column].fillna(0).to_numpy() != children).any():
            wrong[(child, parent)] = (disagree, children)
    knock_on: dict[str, list[tuple[str, str, int]]] = {parent: [] for parent in lost}
    for (child, parent), (disagree, children) in sorted(wrong.items()):
        if (cause := parent if child in {c for c, _ in lost.get(parent, [])} else child) in lost:
            knock_on[cause].append((child, parent, int(disagree.sum())))
            continue
        row = np.flatnonzero(disagree)[0]
        owner = tables[parent]
        message = (
            f"{parent}'s Children_{child}_Count disagrees with the {child} that link to it in {{count}} of {{total}} "
            f"{parent}, such as {{where}}, which counts {owner[f'Children_{child}_Count'].iloc[row]:g} and has "
            f"{children[row]} linking to it. The {child} table was filtered or edited after the export, or comes "
            "from another run."
        )
        fix = "Read the tables as CellProfiler wrote them, and filter the profile after reading instead."
        found.append(_found("card.children_count", "warning", (parent, child), owner, disagree, message, fix))
    found += [_dangling(tables, parent, lost[parent], knock_on[parent]) for parent in sorted(lost)]

    images = counts.assign(ObjectNumber=0)
    names = sorted(c.removeprefix("Count_") for c in counts.columns if c.startswith("Count_"))
    for name in (name for name in names if name in tables and exported):
        rows = tables[name].groupby("ImageNumber").size().reindex(counts["ImageNumber"], fill_value=0).to_numpy()
        expected = counts[f"Count_{name}"].fillna(0).to_numpy()
        if (differ := rows != expected).any():
            first = np.flatnonzero(differ)[0]
            message = (
                f"{name} has another number of rows than the image table's Count_{name} in {{count}} of {{total}} "
                f"images, such as {{where}} with {rows[first]} rows to a count of {expected[first]:g}. The {name} "
                "table was cut, the run did not finish, or the export holds only some of the images."
            )
            fix = f"Export {name} again from a run that finished, and read the files as written."
            found.append(_found("ref.count_mismatch", "warning", (name,), images, differ, message, fix))
    named = {parent for missing in (unexported or {}).values() for parent in missing}
    for name in (name for name in names if name not in keys and name not in named and exported):
        if (present := counts[f"Count_{name}"].fillna(0).to_numpy() > 0).any():
            message = (
                f"The image table counts {name} in {{count}} of {{total}} images, but the export has no {name} table, "
                "and no other table links to it."
            )
            fix = f"Select {name} in {_EXPORTER} and re-run to read its features."
            found.append(_found("ref.missing_table", "warning", (name,), images, present, message, fix))

    reached: dict[str, str] = {}
    if root is not None and root in tables:
        conflicts: dict[str, np.ndarray] | None = None if any(f.code in _STRUCTURAL for f in found) else {}
        state = resolve(tables, root, kept, skipped, conflicts)
        reached = {name: how for name, (how, *_) in state.items()}
        for name, rows in sorted((conflicts or {}).items()):
            mask = np.isin(np.arange(len(tables[name])), rows)
            message = f"{{count}} {name} reach a different {root} along two paths of links, such as {{where}}."
            fix = f"Check relations= and the Parent_ columns: two links disagree on which {root} these belong to."
            found.append(_found("path.ambiguous", "error", (name, root), tables[name], mask, message, fix))
        for name in sorted(set(tables) - set(state) - skipped):
            mask = np.ones(len(tables[name]), dtype=bool)
            # A carrier only copies the object, so it does not relate it to any other.
            if any(k != "carrier" for k in kept.get(name, {}).values()) or any(
                parents.get(name, "carrier") != "carrier" for parents in kept.values()
            ):
                message = f"No path of links joins {name} to {root}, so the read leaves it out."
                fix = f"Pass root= an object {name} is linked to, or read the per-object tables."
            else:
                message = (
                    f"{name} links to no other object, so the read leaves it out. CellProfiler writes a Parent_ "
                    "column only where a module relates two objects."
                )
                fix = f"Add RelateObjects (parent {root}, child {name}) before the export module and re-run."
            found.append(_found("path.unlinked", "warning", (name, root), tables[name], mask, message, fix))
        # A dangling link leaves orphans too, which its finding covers.
        if not lost:
            found += _orphans(tables, root, state, kept)
    else:
        for child, parent, kind in link_edges(checked):
            if kind != "carrier" and (none := tables[child][f"Parent_{parent}"].fillna(0).to_numpy() == 0).any():
                message = f"{{count}} of {{total}} {child} have no {parent}, such as {{where}}."
                found.append(_found("ref.orphan", "info", (child, parent), tables[child], none, message))
    graph = LinkGraph({name: len(frame) for name, frame in tables.items()}, kept, root if reached else None, reached)
    return ValidationReport.of(found, graph)


def _orphans(
    tables: Mapping[str, pd.DataFrame],
    root: str,
    state: Mapping[str, Any],
    kept: Mapping[str, Mapping[str, str]],
) -> list[Finding]:
    """The objects that link to no `root`, each reported once along a chain of one-to-one links, and the roots without a compartment."""
    found, lone = [], {}
    for name, (how, rows, _, compartment) in sorted(state.items()):
        # A subset leaves out the objects it filtered by design, so only a compartment counts its orphans.
        if how == "join" and compartment and name != root:
            if (missing := rows < 0).any():
                message = (
                    f"{{count}} {root} have no {name} and get NaN for its features, such as {{where}}. The module "
                    f"that made {name}, or a filter after it, left them without one."
                )
                fix = f"Nothing to do if some {root} have no {name}; pass strict=True to make it an error."
                found.append(_found("ref.orphan", "warning", (root, name), tables[root], missing, message, fix))
            orphans = np.ones(len(tables[name]), dtype=bool)
            orphans[rows[rows >= 0]] = False
        elif how == "aggregate":
            orphans = rows < 0
        else:
            continue
        if orphans.any():
            lone[name] = orphans
    # The same objects along a subset, compartment or carrier link are orphans of both tables.
    into = {}
    for child, parent, kind in link_edges(kept):
        if kind != "aggregate" and child != parent and child in lone and parent in lone:
            up = parent_rows(tables, child, parent)[lone[child]]
            if (up >= 0).all() and lone[parent][up].all():
                into[child] = parent
    same: dict[str, list[str]] = {}
    for name in into:
        top = name
        for _ in range(len(into)):
            top = into.get(top, top)
        same.setdefault(top, []).append(name)
    for name, orphans in lone.items():
        if name in into:
            continue
        also = f", as do the same objects in {' and '.join(sorted(same[name]))}" if name in same else ""
        message = (
            f"{{count}} of {{total}} {name} link to no {root}{also}, such as {{where}}. CellProfiler links an object "
            "that lies outside every parent to none."
        )
        fix = f"Nothing to do if these lie outside every {root}: the profile leaves them out and the per-object readers keep them."
        found.append(_found("ref.orphan", "warning", (name, root), tables[name], orphans, message, fix))
    return found


def check_tables(
    tables: Mapping[str, AnnData], *, root: str | None = None, relations: Mapping[str, Mapping[str, str]] | None = None
) -> ValidationReport:
    """Check the links the per-object tables of :func:`~mantispy.io.read_cellprofiler_csv` record, with `relations` over them.

    The tables may have been filtered since they were read, so their counts of objects are not checked.

    Raises:
        ValueError: A kind in `relations` is unknown.
    """
    image = next(
        (t.uns["mantispy"]["image_table"] for t in tables.values() if "image_table" in t.uns.get("mantispy", {})),
        pd.DataFrame(),
    )
    counts = pd.DataFrame({"ImageNumber": image.index.astype(str)})
    links = recorded_links(tables, relations)
    measured = {name: t.n_vars > 0 for name, t in tables.items()}
    return check(
        obs_keys(tables), counts, measured=measured, links=links, root=root if root in tables else None, exported=False
    )


class Findings:
    """The findings of a read, gathered over its exports, then raised at once and logged once with one line per code.

    Args:
        root: The root of the profile, or ``None`` for the per-object tables.
        strict: Whether the warnings of :data:`PROMOTED` are errors.
        rolled: Whether the children of `root` are rolled up; without it, their orphans are not reported, as all of them are left out.
    """

    def __init__(self, root: str | None = None, *, strict: bool = False, rolled: bool = True) -> None:
        self.root, self.strict, self.rolled = root, strict, rolled
        self.found: list[Finding] = []
        self.labels: dict[str | None, str | None] = {None: None}
        self.present: set[str] = set()
        self.exports = 0

    def add(self, report: ValidationReport, source: str | None = None, label: str | None = None) -> None:
        """Add the findings of one export, `source` its path and `label` the name the messages give it in a read of several."""
        graph = report.graph or LinkGraph({}, {})
        self.exports += 1
        self.present |= set(graph.objects)
        self.labels[source] = label
        self.found += [
            replace(f, source=source)
            for f in report.findings
            if self.rolled or f.code != "ref.orphan" or graph.reached.get(f.objects[0]) != "aggregate"
        ]

    def resolved(self) -> list[tuple[Finding, bool]]:
        """The findings, each with whether `strict` made an error of it.

        In a read of several exports, a table one export lacks and another holds is a warning, as its roll-ups are missing there, not 0.
        """
        result = []
        for finding in self.found:
            if (
                finding.code == "ref.missing_table"
                and finding.severity != "info"
                and self.exports > 1
                and finding.objects[0] in self.present
            ):
                message = f"{finding.message} Another export holds it, so its roll-ups are NaN in this one."
                finding = replace(finding, severity="warning", message=message)
            promoted = self.strict and finding.severity == "warning" and finding.code in PROMOTED
            result.append((replace(finding, severity="error") if promoted else finding, promoted))
        return result

    @property
    def failed(self) -> bool:
        """Whether any finding is an error."""
        return any(f.severity == "error" for f, _ in self.resolved())

    def finish(self) -> None:
        """Raise one error listing every error found, and otherwise log the warnings, one line per code.

        Raises:
            ValueError: Any finding is an error.
        """
        if errors := self._lines("error"):
            listed = f"{len(errors)} problems with the links between the object tables:\n- " + "\n- ".join(errors)
            raise ValueError(errors[0] if len(errors) == 1 else listed)
        for line in self._lines("warning"):
            get_logger().warning("%s", line)

    def _lines(self, severity: str) -> list[str]:
        by_code: dict[str, list[tuple[Finding, bool]]] = {}
        for finding, promoted in self.resolved():
            if finding.severity == severity:
                by_code.setdefault(finding.code, []).append((finding, promoted))
        lines = []
        for code, found in by_code.items():
            suffix = _STRICT if any(promoted for _, promoted in found) else ""
            sums = _sums(f for f, _ in found)
            if code == "ref.orphan":
                lines.append(self._orphans(sums) + suffix)
            elif code == "ref.count_mismatch":
                listed = ", ".join(f"{name} in {count} of {total}" for (name,), (count, total) in sums.items())
                lines.append(
                    f"the rows of {listed} image(s) differ from the image table's Count_ columns, as in an export "
                    f"that was cut or did not finish.{suffix}"
                )
            else:
                # One line per message, naming the exports that gave it.
                texts: dict[str, list[str]] = {}
                for f, promoted in found:
                    text = " ".join(filter(None, [f.message, f.fix])) + (_STRICT if promoted else "")
                    texts.setdefault(text, []).append(str(self.labels.get(f.source) or ""))
                lines += [
                    f"{', '.join(filter(None, labels))}: {text}" if any(labels) else text
                    for text, labels in texts.items()
                ]
        return lines

    def _orphans(self, sums: Mapping[tuple[str, ...], tuple[int, int]]) -> str:
        ordered = sorted(sums.items())
        clauses = []
        if listed := [f"{left} of {total} {name}" for (name, up), (left, total) in ordered if up == self.root]:
            clauses.append(f"left out {', '.join(listed)} object(s), which link to no {self.root}")
        clauses += [
            f"{count} {self.root} object(s) have no {name} and get NaN for its features"
            for (up, name), (count, _) in ordered
            if up == self.root and name != self.root
        ]
        return "; ".join(clauses) + "; the per-object readers keep every row."


def _sums(found: Iterable[Finding]) -> dict[tuple[str, ...], tuple[int, int]]:
    """The counts and totals of `found`, summed over the exports per objects."""
    sums: dict[tuple[str, ...], tuple[int, int]] = {}
    for f in found:
        count, total = sums.get(f.objects, (0, 0))
        sums[f.objects] = (count + f.count, total + f.total)
    return sums
