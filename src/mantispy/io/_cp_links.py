"""Check the links between the object tables of CellProfiler exports, reading only their key columns."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path

import pandas as pd
from anndata import AnnData

from mantispy._core._links import Findings, check, check_tables, is_key, prepare
from mantispy._core._objects import prefixed
from mantispy._core.schema import ValidationReport
from mantispy.io._cellprofiler import _database, _kind, _measured
from mantispy.io._cp_directories import _labels
from mantispy.io._cp_export import extract_csv, extract_sqlite


def _export_report(
    path: Path,
    files: Mapping[str, str | Path] | None,
    root: str | None,
    relations: Mapping[str, Mapping[str, str]] | None,
) -> ValidationReport:
    """The findings of one export, read from its key columns."""
    raw = extract_csv(path, files, is_key) if _kind(path) == "csv" else extract_sqlite(_database(path), is_key)
    tables, relabels, _ = prepare(raw.objects, raw.pipeline)
    headers = {name: raw.headers[name] for name in tables}
    names = {name: prefixed(columns, name) for name, columns in headers.items()}
    measured, _ = _measured(names, pd.DataFrame(columns=raw.headers.get("Image", [])), None)
    return check(
        tables,
        raw.image,
        measured=measured,
        pipeline=raw.pipeline,
        relations=relations,
        columns=headers,
        relabels=relabels,
        root=root,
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

    The readers run the same checks first: they raise one error that lists every error, and log each kind of warning once.
    Given a path, only the key columns are read (``ImageNumber``, ``ObjectNumber``, ``Parent_*``, ``Children_*_Count`` and the image table's ``Count_*``), so the check takes a fraction of the time a read takes.

    Each :class:`~mantispy._core.schema.Finding` carries a stable ``code``, here with its severity:

    - ``link.unexplained`` (warning, error when the child is `root`): nothing classifies a link, neither the pipeline, `relations` nor a name rule, and the read leaves the child out.
    - ``link.split`` and ``link.cycle`` (error): a link SplitOrMergeObjects made, or links that form a cycle.
    - ``link.carrier`` and ``link.relabel`` (info): a copy that only carries a link, or an object FilterObjects relabelled.
    - ``ref.dangling`` (error): a child names a parent number that is not in the parent's table.
    - ``ref.orphan`` (warning): rows that link to no `root`, or roots without a compartment; without `root`, children with no parent (info).
    - ``ref.count_mismatch`` (warning): the rows of an object in an image differ from the image table's ``Count_<Object>``.
    - ``ref.missing_table`` (info, warning in a list where another export holds the table): the image table counts an object the export has no table of.
    - ``card.compartment`` and ``card.subset`` (error): a parent has several children on a one-to-one link, or a subset has more rows than its superset.
    - ``card.children_count`` (error): a parent's ``Children_<Object>_Count`` disagrees with the children that link to it.
    - ``path.ambiguous`` (error): two paths of links from `root` give an object different roots.
    - ``path.unlinked`` (warning): no path of links joins an object to `root`.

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
    labels: list[str | None] = [None]
    if isinstance(path_or_tables, Mapping):
        reports = [check_tables(path_or_tables, root=root, relations=relations)]
    else:
        paths = [Path(path_or_tables)] if isinstance(path_or_tables, str | Path) else list(map(Path, path_or_tables))
        reports = [_export_report(path, files, root, relations) for path in paths]
        labels = list(_labels(paths)) if len(paths) > 1 else labels
    found = Findings(root, strict=strict)
    for report, label in zip(reports, labels, strict=True):
        found.add(report, label)
    findings = [replace(f, message=f"{source}: {f.message}") if source else f for source, f in found.merged]
    return ValidationReport.of(findings, reports[0].graph if len(reports) == 1 else None)
