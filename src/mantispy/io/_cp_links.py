"""Check the links between the object tables of CellProfiler exports, reading only their key columns."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path

from anndata import AnnData

from mantispy._core._links import Findings, check_tables
from mantispy._core.schema import ValidationReport
from mantispy.io._cellprofiler import _check_export, _kind
from mantispy.io._cp_directories import _labels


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
    Given the tables a reader returned, the counts are not checked, as the tables may have been filtered since.

    The common cases, as what you see, its usual cause in CellProfiler, and what to do:

    - A table links to objects another table lacks: that table was cut or filtered after the export, or comes from another run. Export the tables from one run and read them as written.
    - The export has no table of an object others link to: the export module did not select it. Select it in ExportToSpreadsheet or ExportToDatabase and re-run.
    - Two rows share a key: the same files were appended to twice, or runs were merged into one table. Give each run a folder of its own and read the folders as a list.
    - An object links to nothing: no RelateObjects relates it to the others. Add RelateObjects before the export module and re-run.
    - The rows differ from the image table's counts: the run did not finish, or the export was cut. Export again from a finished run.

    Each :class:`~mantispy._core.schema.Finding` carries a stable ``code``, here with its severity:

    - ``key.duplicate`` (error): two rows of a table share their image and object number, or two rows of the image table their image number.
    - ``link.unexplained`` (warning, error when the child is `root`): nothing says what a link means, neither the pipeline, CellProfiler's relationship table, `relations` nor a name rule, and the read leaves the child out.
    - ``link.split`` and ``link.cycle`` (error): a link SplitOrMergeObjects made, or links that form a cycle.
    - ``link.relabel`` (info): an object FilterObjects relabelled.
    - ``ref.dangling`` (error): tables link to object numbers another table lacks.
    - ``ref.missing_table`` (error when a table links to the object, warning when only the image table counts it, and a warning in a list where another export holds the table): the export has no table of an object.
    - ``ref.orphan`` (warning): rows that link to no `root`, or roots without a compartment; without `root`, children with no parent (info).
    - ``ref.count_mismatch`` (warning): the rows of an object in an image differ from the image table's ``Count_<Object>``.
    - ``card.compartment`` and ``card.subset`` (error): a parent has several children on a one-to-one link, or a subset has more rows than its superset.
    - ``card.children_count`` (warning): a parent's ``Children_<Object>_Count`` disagrees with the children that link to it.
    - ``path.ambiguous`` (error): two paths of links from `root` give an object different roots.
    - ``path.unlinked`` (warning): no path of links joins an object to `root`.

    `strict` makes errors of the warnings ``ref.orphan``, ``ref.count_mismatch``, ``ref.missing_table``, ``card.children_count`` and ``path.unlinked``, as it does for :func:`read_cellprofiler`.

    Args:
        path_or_tables: An export directory or database, a list of them, or the tables :func:`read_cellprofiler_csv` or :func:`read_cellprofiler_sqlite` returns.
        root: The object one row of a profile is, as for :func:`read_cellprofiler`.
            The checks of paths and orphans start from it.
            ``None``, or an object without a table, checks each link on its own, as the per-object readers do; :func:`read_cellprofiler` reads ``"Cells"`` when its `root` is left out.
        relations: What a link means, by child and then by parent, as for :func:`read_cellprofiler_csv`.
        files: Object tables under custom file names in each export, as for :func:`read_cellprofiler_csv`.
        strict: Make errors of the warnings that :func:`read_cellprofiler` raises on with ``strict=True``.

    Returns:
        A :class:`~mantispy._core.schema.ValidationReport` whose ``findings`` list what was found and whose ``graph`` holds the objects and the kind of each link, for one export.
        Each finding of a path names it as its ``source``, and the messages of a list start with the name of the export.

    Raises:
        FileNotFoundError: A path does not exist or is not a CellProfiler export.
        ValueError: A kind in `relations` is unknown.

    Examples:
        >>> import mantispy as mt
        >>> report = mt.io.validate_links("analysis/")  # doctest: +SKIP
        >>> report.ok, [finding.code for finding in report.findings]  # doctest: +SKIP
    """
    found = Findings(root, strict=strict)
    if isinstance(path_or_tables, Mapping):
        report = check_tables(path_or_tables, root=root, relations=relations)
        found.add(report)
    else:
        paths = [Path(path_or_tables)] if isinstance(path_or_tables, str | Path) else list(map(Path, path_or_tables))
        labels: Sequence[str | None] = _labels(paths) if len(paths) > 1 else [None]
        for path, label in zip(paths, labels, strict=True):
            report = _check_export(path, _kind(path), files=files, relations=relations, root=root)
            found.add(report, str(path), label)
    findings = [
        replace(f, message=f"{found.labels[f.source]}: {f.message}") if found.labels.get(f.source) else f
        for f, _ in found.resolved()
    ]
    return ValidationReport.of(findings, report.graph if found.exports == 1 else None)
