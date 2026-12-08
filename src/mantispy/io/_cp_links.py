"""Check the links between the object tables of CellProfiler exports, reading only their key columns."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path

import pandas as pd
from anndata import AnnData

from mantispy._core._links import KEY_COLUMNS, Findings, check_export, check_tables, prepare
from mantispy._core._objects import prefix_columns
from mantispy._core.schema import ValidationReport
from mantispy.io._cellprofiler import _database, _kind, _measured
from mantispy.io._cp_export import extract_csv, extract_sqlite


def _labels(paths: Sequence[Path]) -> list[str]:
    from mantispy.io._cp_directories import _labels

    return _labels(paths)


def _export_report(
    path: Path,
    *,
    root: str | None,
    relations: Mapping[str, Mapping[str, str]] | None,
    files: Mapping[str, str | Path] | None,
    strict: bool,
) -> ValidationReport:
    """The findings of one export, read from its key columns."""

    def keep(column: str) -> bool:
        return KEY_COLUMNS.fullmatch(column) is not None

    raw = extract_csv(path, files, keep=keep) if _kind(path) == "csv" else extract_sqlite(_database(path), keep=keep)
    tables, relabels, _ = prepare(raw.objects, raw.pipeline)
    headers = {name: raw.headers.get(name, list(frame.columns)) for name, frame in tables.items()}
    prefixed = {
        name: list(prefix_columns(pd.DataFrame(columns=names), name).columns) for name, names in headers.items()
    }
    measured, _ = _measured(prefixed, pd.DataFrame(columns=raw.headers.get("Image", [])), None)
    return check_export(
        tables,
        raw.image,
        raw.pipeline,
        measured=measured,
        columns=headers,
        relations=relations,
        relabels=relabels,
        root=root,
        strict=strict,
    )


def validate_links(
    path_or_tables: str | Path | Sequence[str | Path] | Mapping[str, AnnData],
    *,
    root: str | None = "Cells",
    relations: Mapping[str, Mapping[str, str]] | None = None,
    files: Mapping[str, str | Path] | None = None,
    strict: bool = False,
) -> ValidationReport:
    """Check the links between the object tables of a CellProfiler export before reading it.

    The readers run the same checks before they build a table. They raise one error that lists every error, and they log each kind of warning once.
    Given a path, only the key columns are read, which are ``ImageNumber``, ``ObjectNumber``, the ``Parent_`` links, the ``Children_<Object>_Count`` columns and the image table's ``Count_<Object>`` columns.
    So the check of a large export takes a fraction of the time a read takes.

    Each :class:`~mantispy._core.schema.Finding` carries a stable ``code``:

    - ``link.unexplained``: nothing classifies a link, neither the pipeline, `relations` nor a name rule. The read leaves the child out with a warning, and it is an error when the child is `root`.
    - ``link.split`` and ``link.cycle``: a link SplitOrMergeObjects made, or links that form a cycle. Both are errors.
    - ``link.carrier`` and ``link.relabel``: a copy that only carries a link, or an object FilterObjects relabelled. Both are for information.
    - ``ref.dangling``: a child names a parent number that is not in the parent's table. It is an error.
    - ``ref.orphan``: rows that link to no `root`, or roots without a compartment. It is a warning, and without `root` it lists the children with no parent for information.
    - ``ref.count_mismatch``: the rows of an object in an image differ from the image table's ``Count_<Object>``. It is a warning.
    - ``ref.missing_table``: the image table counts an object the export holds no table of. It is for information, and a warning in a list where another export holds the table.
    - ``card.compartment`` and ``card.subset``: a parent has several children on a one-to-one link, or a subset has more rows than its superset. Both are errors.
    - ``card.children_count``: a parent's ``Children_<Object>_Count`` disagrees with the children that link to it. It is an error.
    - ``path.ambiguous``: two paths of links from `root` give an object different roots. It is an error.
    - ``path.unlinked``: no path of links joins an object to `root`. It is a warning.

    `strict` makes errors of the warnings ``ref.orphan``, ``ref.count_mismatch``, ``ref.missing_table`` and ``path.unlinked``, as it does for :func:`read_cellprofiler`.

    Args:
        path_or_tables: An export directory or database, a list of them, or the tables :func:`read_cellprofiler_csv` or :func:`read_cellprofiler_sqlite` returns.
        root: The object one row of a profile is, as for :func:`read_cellprofiler`.
            The checks of paths and orphans start from it; ``None``, or an object without a table, checks each link on its own, as the per-object readers do.
        relations: What a link means, by child and then by parent, as for :func:`read_cellprofiler_csv`.
        files: Object tables under custom file names in each export, as for :func:`read_cellprofiler_csv`.
        strict: Make errors of the warnings that :func:`read_cellprofiler` raises on with ``strict=True``.

    Returns:
        A :class:`~mantispy._core.schema.ValidationReport` whose ``findings`` list what was found and whose ``graph`` holds the objects and the kind of each link, for one export.
        The messages of a list start with the name of the export.

    Raises:
        FileNotFoundError: A path does not exist or is not a CellProfiler export.
        ValueError: A kind in `relations` is unknown.

    Examples:
        >>> import mantispy as mt
        >>> report = mt.io.validate_links("analysis/")  # doctest: +SKIP
        >>> report.ok, [finding.code for finding in report.findings]  # doctest: +SKIP
    """
    if isinstance(path_or_tables, Mapping):
        return check_tables(path_or_tables, root=root, relations=relations, strict=strict)
    paths = [Path(path_or_tables)] if isinstance(path_or_tables, str | Path) else [Path(p) for p in path_or_tables]
    labels: list[str | None] = list(_labels(paths)) if len(paths) > 1 else [None]
    found = Findings(root, strict=strict)
    reports = []
    for path, label in zip(paths, labels, strict=True):
        reports.append(_export_report(path, root=root, relations=relations, files=files, strict=strict))
        found.add(reports[-1], label)
    found.finish()
    findings = [replace(f, message=f"{source}: {f.message}") if source else f for source, f in found.found]
    return ValidationReport.of(findings, reports[0].graph if len(reports) == 1 else None)
