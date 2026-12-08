"""Check the links between the object tables of a CellProfiler export before they are read or rolled up.

The checks build the object graph from the key columns alone (``ImageNumber``, ``ObjectNumber``, ``Parent_*``, ``Children_*_Count`` and the image table's ``Count_*``) and return :class:`~mantispy._core.schema.Finding` objects.
The readers act on them: they raise on the errors, log the warnings once and leave out what a warning names.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import replace

import numpy as np
import pandas as pd
from anndata import AnnData

from mantispy._core._objects import (
    carriers,
    classify,
    link_edges,
    obs_keys,
    recorded_links,
    relabelled,
    resolve,
    root_edges,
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


def key_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """The key columns of a table."""
    return frame[[c for c in frame.columns if KEY_COLUMNS.fullmatch(c)]]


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


def _cycle(links: Mapping[str, Mapping[str, str]]) -> list[str]:
    """The objects of one cycle of child-to-parent links, or an empty list."""
    done: set[str] = set()
    path: list[str] = []

    def visit(name: str) -> list[str]:
        if name in path:
            return [*path[path.index(name) :], name]
        if name in done:
            return []
        path.append(name)
        for parent in sorted(links.get(name, {})):
            if found := visit(parent):
                return found
        path.pop()
        done.add(name)
        return []

    for name in sorted(links):
        if found := visit(name):
            return found
    return []


def _parent_rows(keys: Mapping[str, pd.DataFrame], child: str, parent: str) -> tuple[np.ndarray, np.ndarray]:
    """The parent row of each child row (-1 where there is none) and the parent number the child names (0 for none)."""
    frame, other = keys[child], keys[parent]
    numbers = frame[f"Parent_{parent}"].fillna(0).to_numpy()
    index = pd.MultiIndex.from_arrays([other["ImageNumber"].to_numpy(), other["ObjectNumber"].to_numpy()])
    return index.get_indexer(pd.MultiIndex.from_arrays([frame["ImageNumber"].to_numpy(), numbers])), numbers


def _counts(keys: Mapping[str, pd.DataFrame], counts: pd.DataFrame) -> list[Finding]:
    """``ref.count_mismatch``: per image, the rows of an object against the image table's ``Count_<Object>``."""
    found = []
    images = counts.assign(ObjectNumber=0)
    for name, frame in sorted(keys.items()):
        if (column := f"Count_{name}") in counts:
            rows = frame.groupby("ImageNumber").size().reindex(images["ImageNumber"], fill_value=0).to_numpy()
            if (wrong := rows != counts[column].fillna(0).to_numpy()).any():
                message = f"{name} has another number of rows than the image table's {column} in {{count}} of {{total}} image(s)"
                found.append(_found("ref.count_mismatch", "warning", (name,), images, wrong, message))
    return found


def check(
    keys: Mapping[str, pd.DataFrame],
    counts: pd.DataFrame,
    links: Mapping[str, Mapping[str, str]],
    *,
    measured: Mapping[str, bool],
    unexplained: Mapping[tuple[str, str], str] | None = None,
    pipeline: bool = True,
    relabels: Mapping[str, str] | None = None,
    root: str | None = None,
    strict: bool = False,
) -> ValidationReport:
    """Check the links of an export, given the key columns of its tables and the kind of each link.

    Args:
        keys: The key columns of each object table with a row, as :data:`KEY_COLUMNS` names them.
        counts: ``ImageNumber`` and the ``Count_<Object>`` columns of the image table.
        links: The kind of each link, by child and then by parent, ``"split"`` for SplitOrMergeObjects.
        measured: Whether each table holds a measurement of its own.
        unexplained: The links nothing classifies, with the kind the tables suggest for each.
        pipeline: Whether the export holds its pipeline, which the message about `unexplained` says.
        relabels: The objects FilterObjects relabelled, with the object each is linked to.
        root: The object a profile has one row per, or ``None`` for the per-object tables.
        strict: Whether the warnings of :data:`PROMOTED` are errors.

    Returns:
        The findings, and the graph of the tables the read keeps.
    """
    found: list[Finding] = []
    unexplained = dict(unexplained or {})
    # A table with a link nothing explains is left out of the read.
    dropped = {child for child, _ in unexplained}
    for (child, parent), kind in sorted(unexplained.items()):
        found.append(
            Finding(
                "link.unexplained",
                "error" if child == root else "warning",
                (child, parent),
                fix=f"relations={{{child!r}: {{{parent!r}: {kind!r}}}}}",
                message=unexplained_message({(child, parent): kind}, pipeline),
            )
        )
    kept: dict[str, dict[str, str]] = {}
    for child, parents in sorted(links.items()):
        if child in dropped or child not in keys:
            continue
        kept[child] = {}
        for parent, kind in parents.items():
            if kind == "split":
                found.append(
                    Finding(
                        "link.split",
                        "error",
                        (child, parent),
                        fix=f"relations={{{child!r}: {{{parent!r}: ...}}}}",
                        message=f"{child} was made from {parent} by SplitOrMergeObjects, whose objects need not match "
                        f"any one {parent}; pass relations={{{child!r}: {{{parent!r}: ...}}}} to say how to read the link",
                    )
                )
            elif parent in keys:
                kept[child][parent] = kind
    tables = {name: frame for name, frame in keys.items() if name not in dropped}
    # The links to a table left out stay in what the read records, and are not checked.
    checked = {child: {p: k for p, k in parents.items() if p in tables} for child, parents in kept.items()}
    if cycle := _cycle(checked):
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
            (name, kept_by),
            message=f"{name} was relabelled by FilterObjects and is linked to {kept_by} by object number",
        )
        for name, kept_by in sorted((relabels or {}).items())
        if name in tables
    ]

    for child, parent, kind in link_edges(checked):
        frame, owner = tables[child], tables[parent]
        up, numbers = _parent_rows(tables, child, parent)
        message = f"{{count}} {child} object(s) link to a {parent} object number that is not in its table"
        if (dangling := (up < 0) & (numbers > 0)).any():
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
        if (column := f"Children_{child}_Count") in owner:
            wrong = owner[column].fillna(0).to_numpy() != children
            message = (
                f"{parent}'s {column} disagrees with the {child} objects that link to it in {{count}} of {{total}}"
            )
            if wrong.any():
                found.append(_found("card.children_count", "error", (child, parent), owner, wrong, message))

    found += _counts(tables, counts)
    for name in sorted(c.removeprefix("Count_") for c in counts.columns if c.startswith("Count_")):
        if name not in keys and (counted := counts[f"Count_{name}"].fillna(0).to_numpy() > 0).any():
            message = (
                f"the image table counts {name} in {{count}} of {{total}} image(s), and the export has no table of them"
            )
            found.append(_found("ref.missing_table", "info", (name,), counts.assign(ObjectNumber=0), counted, message))

    reached: dict[str, str] = {}
    if root is not None and root in tables:
        conflicts: dict[str, np.ndarray] | None = None if any(f.code in _STRUCTURAL for f in found) else {}
        state = resolve(tables, root, root_edges(kept, set(tables), skipped), conflicts)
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
                message = f"{{count}} {root} object(s) have no {name} and get NaN for its features"
                if (missing := rows < 0).any():
                    found.append(_found("ref.orphan", "warning", (root, name), tables[root], missing, message))
                orphans = np.ones(len(tables[name]), dtype=bool)
                orphans[rows[rows >= 0]] = False
            elif how == "aggregate":
                orphans = rows < 0
            else:
                continue
            message = f"{{count}} of {{total}} {name} object(s) link to no {root}"
            if orphans.any():
                found.append(_found("ref.orphan", "warning", (name, root), tables[name], orphans, message))
    else:
        for child, parent, kind in link_edges(checked):
            none = tables[child][f"Parent_{parent}"].fillna(0).to_numpy() == 0
            message = f"{{count}} of {{total}} {child} object(s) have no {parent}"
            if kind != "carrier" and none.any():
                found.append(_found("ref.orphan", "info", (child, parent), tables[child], none, message))
    if strict:
        found = [promote(f) for f in found]
    graph = LinkGraph({name: len(frame) for name, frame in tables.items()}, kept, root if reached else None, reached)
    return ValidationReport.of(found, graph)


def promote(finding: Finding) -> Finding:
    """`finding` as an error, when ``strict=True`` makes one of it."""
    if finding.severity != "warning" or finding.code not in PROMOTED:
        return finding
    return replace(finding, severity="error", message=finding.message + _STRICT)


def check_export(
    objects: Mapping[str, pd.DataFrame],
    image: pd.DataFrame,
    pipeline: str | None,
    *,
    measured: Mapping[str, bool],
    columns: Mapping[str, Sequence[str]] | None = None,
    relations: Mapping[str, Mapping[str, str]] | None = None,
    relabels: Mapping[str, str] | None = None,
    root: str | None = None,
    strict: bool = False,
) -> ValidationReport:
    """Classify the links of an export's tables, as :func:`prepare` leaves them, and check them.

    Args:
        objects: The object tables, whole or only their key columns, with CellProfiler's unprefixed names.
        image: The image table, at least ``ImageNumber`` and its ``Count_<Object>`` columns.
        pipeline: The pipeline text, if the export holds it.
        measured: Whether each table holds a measurement of its own.
        columns: Every column name of each table, when `objects` holds only some of them.
        relations: Kinds given by the user, which override any other source.
        relabels: The objects FilterObjects relabelled, as :func:`prepare` gives them.
        root: As for :func:`check`.
        strict: As for :func:`check`.

    Raises:
        ValueError: A kind in `relations` is unknown.
    """
    links, unexplained = classify(objects, measured, pipeline, image, relations, columns)
    keys = {name: key_frame(frame) for name, frame in objects.items()}
    counts = key_frame(image)
    return check(
        keys,
        counts,
        links,
        measured=measured,
        unexplained=unexplained,
        pipeline=pipeline is not None,
        relabels=relabels,
        root=root,
        strict=strict,
    )


def check_tables(
    tables: Mapping[str, AnnData],
    *,
    root: str | None = None,
    relations: Mapping[str, Mapping[str, str]] | None = None,
    strict: bool = False,
) -> ValidationReport:
    """Check the links of the per-object tables :func:`~mantispy.io.read_cellprofiler_csv` returns.

    The links are those the tables record, with `relations` over them.

    Raises:
        ValueError: A kind in `relations` is unknown.
    """
    links = recorded_links(tables, relations)
    image = next(
        (t.uns["mantispy"]["image_table"] for t in tables.values() if "image_table" in t.uns.get("mantispy", {})),
        pd.DataFrame(),
    )
    counts = pd.concat(
        [pd.DataFrame({"ImageNumber": image.index.astype(str)}), key_frame(image).reset_index(drop=True)], axis=1
    )
    return check(
        obs_keys(tables),
        counts,
        links,
        measured={name: t.n_vars > 0 for name, t in tables.items()},
        root=root if root in tables else None,
        strict=strict,
    )


class Findings:
    """The findings of a read, gathered over its exports: raised at once, logged once with one line per code.

    Args:
        root: The root of the profile, or ``None`` for the per-object tables.
        strict: Whether the warnings of :data:`PROMOTED` are errors.
        rolled: Whether the children of the root are rolled up; without it, their orphans are not reported, as all of them are left out.
    """

    def __init__(self, root: str | None = None, *, strict: bool = False, rolled: bool = True) -> None:
        self.root = root
        self.strict = strict
        self.rolled = rolled
        self.found: list[tuple[str | None, Finding]] = []
        self.present: set[str] = set()
        self.exports = 0

    def add(self, report: ValidationReport, source: str | None = None) -> None:
        """Add the findings of one export, `source` naming it in a read of several."""
        self.exports += 1
        reached = report.graph.reached if report.graph is not None else {}
        for finding in report.findings:
            if finding.code == "ref.orphan" and not self.rolled and reached.get(finding.objects[0]) == "aggregate":
                continue
            self.found.append((source, promote(finding) if self.strict else finding))
        if report.graph is not None:
            self.present |= set(report.graph.objects)

    def finish(self) -> None:
        """Warn about the tables one export lacks and another holds, as their roll-ups are missing there, not 0."""
        if self.exports < 2:
            return
        warned = [
            (source, replace(f, severity="warning"))
            if f.code == "ref.missing_table" and f.objects[0] in self.present
            else (source, f)
            for source, f in self.found
        ]
        self.found = [(source, promote(f)) if self.strict else (source, f) for source, f in warned]

    @property
    def failed(self) -> bool:
        """Whether any finding is an error."""
        return any(f.severity == "error" for _, f in self.found)

    def raise_errors(self) -> None:
        """Raise one error listing every error found.

        Raises:
            ValueError: Any finding is an error.
        """
        if lines := self._lines("error"):
            if len(lines) == 1:
                raise ValueError(lines[0])
            raise ValueError(
                f"{len(lines)} problems with the links between the object tables:\n- " + "\n- ".join(lines)
            )

    def log(self) -> None:
        """Log the warnings, one line per code."""
        for line in self._lines("warning"):
            get_logger().warning("%s", line)

    def _lines(self, severity: str) -> list[str]:
        by_code: dict[str, list[tuple[str | None, Finding]]] = {}
        for source, finding in self.found:
            if finding.severity == severity:
                by_code.setdefault(finding.code, []).append((source, finding))
        suffix = _STRICT if severity == "error" else ""
        lines = []
        for code, found in by_code.items():
            if code == "link.unexplained" and severity == "warning":
                links = {(f.objects[0], f.objects[1]): _suggested(f) for _, f in found}
                lines.append(
                    f"left out {sorted({child for child, _ in links})}: "
                    + unexplained_message(links, all("no pipeline" not in f.message for _, f in found))
                )
            elif code == "path.unlinked":
                names = sorted({f.objects[0] for _, f in found})
                lines.append(
                    f"left out {names}, which are not linked to {self.root}; their counts per image are in "
                    f"uns['mantispy']['image_table']{suffix}"
                )
            elif code == "ref.orphan":
                lines.append(self._orphans([f for _, f in found]) + suffix)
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
                merged = _merge(found)
                listed = ", ".join(f"{name} in {count} of {total}" for (name,), (count, total) in merged.items())
                lines.append(
                    f"the rows of {listed} image(s) differ from the image table's Count_ columns, as in an export "
                    f"that was cut or did not finish{suffix}"
                )
            else:
                lines += [f"{source}: {f.message}" if source else f.message for source, f in found]
        return lines

    def _orphans(self, found: list[Finding]) -> str:
        children = _merge([(None, f) for f in found if f.objects[1] == self.root])
        roots = _merge([(None, f) for f in found if f.objects[0] == self.root and f.objects[1] != self.root])
        clauses = []
        if listed := [f"{left} of {total} {name}" for (name, _), (left, total) in sorted(children.items())]:
            clauses.append(f"left out {', '.join(listed)} object(s), which link to no {self.root}")
        clauses += [
            f"{count} {self.root} object(s) have no {name} and get NaN for its features"
            for (_, name), (count, _) in sorted(roots.items())
        ]
        return "; ".join(clauses) + "; the per-object readers keep every row"


def _merge(found: Iterable[tuple[str | None, Finding]]) -> dict[tuple[str, ...], tuple[int, int]]:
    """The counts and totals of `found`, summed over the exports per objects."""
    merged: dict[tuple[str, ...], tuple[int, int]] = {}
    for _, f in found:
        count, total = merged.get(f.objects, (0, 0))
        merged[f.objects] = (count + f.count, total + f.total)
    return merged


def _suggested(finding: Finding) -> str:
    """The kind the ``fix`` of a ``link.unexplained`` finding suggests."""
    return str(finding.fix).rsplit(":", 1)[-1].strip(" '}")
