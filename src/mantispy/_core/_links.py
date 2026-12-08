"""Check the links between the object tables of a CellProfiler export before they are read or rolled up.

The checks build the object graph from the key columns alone (``ImageNumber``, ``ObjectNumber``, ``Parent_*``, ``Children_*_Count`` and the image table's ``Count_*``) and return :class:`~mantispy._core.schema.Finding` objects.
The readers act on them: they raise on the errors, log the warnings once and leave out what a warning names.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import replace
from graphlib import CycleError, TopologicalSorter

import numpy as np
import pandas as pd
from anndata import AnnData

from mantispy._core._objects import (
    carriers,
    classify,
    link_edges,
    obs_keys,
    parent_rows,
    recorded_links,
    relabelled,
    resolve,
    unexplained_message,
)
from mantispy._core.logging import get_logger
from mantispy._core.schema import Finding, LinkGraph, ValidationReport

#: The columns the checks read: the keys of an object, its links, its child counts and the image table's object counts.
KEY_COLUMNS = re.compile(r"ImageNumber|ObjectNumber|Number_Object_Number|Parent_.+|Children_.+_Count|Count_.+")
#: The warnings ``strict=True`` turns into errors.
PROMOTED = frozenset({"ref.orphan", "ref.missing_table", "ref.count_mismatch", "path.unlinked"})
#: The errors after which the paths are not followed, as they would disagree for the same reason.
_STRUCTURAL = frozenset({"link.split", "link.cycle", "ref.dangling", "card.compartment", "card.subset"})
_STRICT = "; pass strict=False to warn and read on"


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
    # FilterObjects links the objects it relabels to nothing; their numbers are those of the objects it kept.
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


def _found(
    code: str, severity: str, objects: tuple[str, ...], frame: pd.DataFrame, mask: np.ndarray, message: str, fix=None
) -> Finding:
    """A finding about the rows of `frame` where `mask` holds; ``{count}`` and ``{total}`` in `message` are filled in."""
    rows = np.flatnonzero(mask)
    count, total = len(rows), len(mask)
    examples = tuple(
        (image.item() if hasattr(image, "item") else image, int(number))
        for image, number in zip(
            frame["ImageNumber"].to_numpy()[rows[:5]], frame["ObjectNumber"].to_numpy()[rows[:5]], strict=True
        )
    )
    message = message.replace("{count}", str(count)).replace("{total}", str(total))
    return Finding(code, severity, objects, count, total, examples, fix, message)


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
    root: str | None = None,
) -> ValidationReport:
    """Check the links of an export's tables, as :func:`prepare` leaves them.

    Args:
        objects: The object tables, whole or only their key columns, with CellProfiler's unprefixed names.
        image: The image table, at least ``ImageNumber`` and its ``Count_<Object>`` columns.
        measured: Whether each table holds a measurement of its own.
        links: The kind of each link, by child and then by parent; without it, the links are classified from `pipeline`, `relations` and `columns`.
        pipeline: The pipeline text, if the export holds it.
        relations: Kinds given by the user, which override any other source.
        columns: Every column name of each table, when `objects` holds only some of them.
        relabels: The objects FilterObjects relabelled, with the object each is linked to.
        root: The object a profile has one row per, or ``None`` for the per-object tables.

    Raises:
        ValueError: A kind in `relations` is unknown.
    """
    unexplained: dict[tuple[str, str], str] = {}
    if links is None:
        links, unexplained = classify(objects, measured, pipeline, image, relations, columns)
    keys, counts = {name: key_frame(frame) for name, frame in objects.items()}, key_frame(image)
    found = [
        Finding(
            "link.unexplained",
            "error" if child == root else "warning",
            (child, parent),
            fix=f"relations={{{child!r}: {{{parent!r}: {kind!r}}}}}",
            message=unexplained_message({(child, parent): kind}, pipeline is not None),
        )
        for (child, parent), kind in sorted(unexplained.items())
    ]
    # A table with a link nothing explains is left out of the read.
    tables = {name: frame for name, frame in keys.items() if name not in {child for child, _ in unexplained}}
    linked = [child for child in sorted(links) if child in tables]
    for child, parent in [(c, p) for c in linked for p, kind in links[c].items() if kind == "split"]:
        fix = f"relations={{{child!r}: {{{parent!r}: ...}}}}"
        message = (
            f"{child} was made from {parent} by SplitOrMergeObjects, whose objects need not match any one {parent}; "
            f"pass {fix} to say how to read the link"
        )
        found.append(Finding("link.split", "error", (child, parent), fix=fix, message=message))
    kept = {child: {p: k for p, k in links[child].items() if k != "split" and p in keys} for child in linked}
    # The links to a table left out stay in what the read records, and are not checked.
    checked = {child: {p: k for p, k in parents.items() if p in tables} for child, parents in kept.items()}
    try:
        TopologicalSorter(checked).prepare()
    except CycleError as error:
        cycle = error.args[1][::-1]
        found.append(
            Finding("link.cycle", "error", tuple(cycle), message=f"the links form a cycle, {' -> '.join(cycle)}")
        )
    skipped = set(carriers(kept, measured))
    found += [
        Finding("link.carrier", "info", (name,), message=f"{name} only carries a link and is not read as an object")
        for name in sorted(skipped)
    ]
    found += [
        Finding(
            "link.relabel",
            "info",
            (name, by),
            message=f"{name} was relabelled by FilterObjects and is linked to {by} by object number",
        )
        for name, by in sorted((relabels or {}).items())
        if name in tables
    ]

    for child, parent, kind in link_edges(checked):
        frame, owner = tables[child], tables[parent]
        up = parent_rows(tables, child, parent)
        if (dangling := (up < 0) & (frame[f"Parent_{parent}"].fillna(0).to_numpy() > 0)).any():
            message = f"{{count}} {child} object(s) link to a {parent} object number that is not in its table"
            found.append(_found("ref.dangling", "error", (child, parent), frame, dangling, message))
        children = np.bincount(up[up >= 0], minlength=len(owner))
        if kind in ("compartment", "subset") and (several := children > 1).any():
            fix = f"relations={{{child!r}: {{{parent!r}: 'aggregate'}}}}"
            message = (
                f"{child} is linked to {parent} one to one, but {{count}} {parent} object(s) have more than one "
                f"{child}. Pass {fix} to summarise them instead."
            )
            found.append(_found(f"card.{kind}", "error", (child, parent), owner, several, message, fix))
        if kind == "subset" and len(frame) > len(owner):
            message = f"{child} is a subset of {parent} but has {len(frame)} rows to its {len(owner)}"
            found.append(Finding("card.subset", "error", (child, parent), len(frame), len(owner), message=message))
        column = f"Children_{child}_Count"
        if column in owner and (wrong := owner[column].fillna(0).to_numpy() != children).any():
            message = (
                f"{parent}'s {column} disagrees with the {child} objects that link to it in {{count}} of {{total}}"
            )
            found.append(_found("card.children_count", "error", (child, parent), owner, wrong, message))

    images = counts.assign(ObjectNumber=0)
    names = sorted(c.removeprefix("Count_") for c in counts.columns if c.startswith("Count_"))
    for name in (name for name in names if name in tables):
        rows = tables[name].groupby("ImageNumber").size().reindex(counts["ImageNumber"], fill_value=0).to_numpy()
        if (wrong := rows != counts[f"Count_{name}"].fillna(0).to_numpy()).any():
            message = (
                f"{name} has another number of rows than the image table's Count_{name} in {{count}} of {{total}} "
                "image(s)"
            )
            found.append(_found("ref.count_mismatch", "warning", (name,), images, wrong, message))
    for name in (name for name in names if name not in keys):
        if (counted := counts[f"Count_{name}"].fillna(0).to_numpy() > 0).any():
            message = (
                f"the image table counts {name} in {{count}} of {{total}} image(s), and the export has no table of them"
            )
            found.append(_found("ref.missing_table", "info", (name,), images, counted, message))

    reached: dict[str, str] = {}
    if root is not None and root in tables:
        conflicts: dict[str, np.ndarray] | None = None if any(f.code in _STRUCTURAL for f in found) else {}
        state = resolve(tables, root, kept, skipped, conflicts)
        reached = {name: how for name, (how, *_) in state.items()}
        for name, rows in sorted((conflicts or {}).items()):
            mask = np.isin(np.arange(len(tables[name])), rows)
            message = f"{{count}} {name} object(s) reach a different {root} along two paths of links"
            found.append(_found("path.ambiguous", "error", (name, root), tables[name], mask, message))
        for name in sorted(set(tables) - set(state) - skipped):
            mask = np.ones(len(tables[name]), dtype=bool)
            found.append(
                _found("path.unlinked", "warning", (name, root), tables[name], mask, f"{name} is not linked to {root}")
            )
        for name, (how, rows, _, compartment) in sorted(state.items()):
            # A subset leaves out the objects it filtered by design, so only a compartment counts its orphans.
            if how == "join" and compartment and name != root:
                if (missing := rows < 0).any():
                    message = f"{{count}} {root} object(s) have no {name} and get NaN for its features"
                    found.append(_found("ref.orphan", "warning", (root, name), tables[root], missing, message))
                orphans = np.ones(len(tables[name]), dtype=bool)
                orphans[rows[rows >= 0]] = False
            elif how == "aggregate":
                orphans = rows < 0
            else:
                continue
            if orphans.any():
                message = f"{{count}} of {{total}} {name} object(s) link to no {root}"
                found.append(_found("ref.orphan", "warning", (name, root), tables[name], orphans, message))
    else:
        for child, parent, kind in link_edges(checked):
            if kind != "carrier" and (none := tables[child][f"Parent_{parent}"].fillna(0).to_numpy() == 0).any():
                message = f"{{count}} of {{total}} {child} object(s) have no {parent}"
                found.append(_found("ref.orphan", "info", (child, parent), tables[child], none, message))
    graph = LinkGraph({name: len(frame) for name, frame in tables.items()}, kept, root if reached else None, reached)
    return ValidationReport.of(found, graph)


def check_tables(
    tables: Mapping[str, AnnData], *, root: str | None = None, relations: Mapping[str, Mapping[str, str]] | None = None
) -> ValidationReport:
    """Check the links the per-object tables of :func:`~mantispy.io.read_cellprofiler_csv` record, with `relations` over them.

    Raises:
        ValueError: A kind in `relations` is unknown.
    """
    image = next(
        (t.uns["mantispy"]["image_table"] for t in tables.values() if "image_table" in t.uns.get("mantispy", {})),
        pd.DataFrame(),
    )
    counts = pd.concat(
        [pd.DataFrame({"ImageNumber": image.index.astype(str)}), key_frame(image).reset_index(drop=True)], axis=1
    )
    links = recorded_links(tables, relations)
    measured = {name: t.n_vars > 0 for name, t in tables.items()}
    return check(obs_keys(tables), counts, measured=measured, links=links, root=root if root in tables else None)


class Findings:
    """The findings of a read, gathered over its exports, then raised at once and logged once with one line per code.

    Args:
        root: The root of the profile, or ``None`` for the per-object tables.
        strict: Whether the warnings of :data:`PROMOTED` are errors.
        rolled: Whether the children of `root` are rolled up; without it, their orphans are not reported, as all of them are left out.
    """

    def __init__(self, root: str | None = None, *, strict: bool = False, rolled: bool = True) -> None:
        self.root, self.strict, self.rolled = root, strict, rolled
        self.found: list[tuple[str | None, Finding]] = []
        self.present: set[str] = set()
        self.exports = 0

    def add(self, report: ValidationReport, source: str | None = None) -> None:
        """Add the findings of one export, `source` naming it in a read of several."""
        graph = report.graph or LinkGraph({}, {})
        self.exports += 1
        self.present |= set(graph.objects)
        self.found += [
            (source, self._promote(f))
            for f in report.findings
            if self.rolled or f.code != "ref.orphan" or graph.reached.get(f.objects[0]) != "aggregate"
        ]

    def _promote(self, finding: Finding) -> Finding:
        if not self.strict or finding.severity != "warning" or finding.code not in PROMOTED:
            return finding
        return replace(finding, severity="error", message=finding.message + _STRICT)

    @property
    def failed(self) -> bool:
        """Whether any finding is an error."""
        return any(f.severity == "error" for _, f in self.found)

    @property
    def merged(self) -> list[tuple[str | None, Finding]]:
        """The findings, a table one export lacks and another holds a warning, as its roll-ups are missing there, not 0."""
        if self.exports < 2:
            return self.found
        return [
            (source, self._promote(replace(f, severity="warning")))
            if f.code == "ref.missing_table" and f.objects[0] in self.present
            else (source, f)
            for source, f in self.found
        ]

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
        by_code: dict[str, list[tuple[str | None, Finding]]] = {}
        for source, finding in self.merged:
            if finding.severity == severity:
                by_code.setdefault(finding.code, []).append((source, finding))
        suffix = _STRICT if severity == "error" else ""
        lines = []
        for code, found in by_code.items():
            sums = _sums(f for _, f in found)
            if code == "link.unexplained" and not suffix:
                # The kind each fix suggests, as in relations={'Spots': {'Cells': 'aggregate'}}.
                links = {(f.objects[0], f.objects[1]): str(f.fix).rsplit(":", 1)[-1].strip(" '}") for _, f in found}
                pipeline = all("no pipeline" not in f.message for _, f in found)
                lines.append(f"left out {sorted({c for c, _ in links})}: {unexplained_message(links, pipeline)}")
            elif code == "path.unlinked":
                names = sorted({f.objects[0] for _, f in found})
                lines.append(
                    f"left out {names}, which are not linked to {self.root}; their counts per image are in "
                    f"uns['mantispy']['image_table']{suffix}"
                )
            elif code == "ref.orphan":
                lines.append(self._orphans(sums) + suffix)
            elif code == "ref.missing_table":
                gaps: dict[str, list[str]] = {}
                for source, f in found:
                    gaps.setdefault(f.objects[0], []).append(str(source))
                listed = "; ".join(f"{name} in {sorted(labels)}" for name, labels in sorted(gaps.items()))
                lines.append(
                    f"the image table counts objects whose table is not in the export: {listed}; their roll-ups are "
                    f"NaN there{suffix}"
                )
            elif code == "ref.count_mismatch":
                listed = ", ".join(f"{name} in {count} of {total}" for (name,), (count, total) in sums.items())
                lines.append(
                    f"the rows of {listed} image(s) differ from the image table's Count_ columns, as in an export "
                    f"that was cut or did not finish{suffix}"
                )
            else:
                lines += [f"{source}: {f.message}" if source else f.message for source, f in found]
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
        return "; ".join(clauses) + "; the per-object readers keep every row"


def _sums(found: Iterable[Finding]) -> dict[tuple[str, ...], tuple[int, int]]:
    """The counts and totals of `found`, summed over the exports per objects."""
    sums: dict[tuple[str, ...], tuple[int, int]] = {}
    for f in found:
        count, total = sums.get(f.objects, (0, 0))
        sums[f.objects] = (count + f.count, total + f.total)
    return sums
