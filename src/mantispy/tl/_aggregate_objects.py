"""Roll the objects of a CellProfiler export into one table, one row per root object."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from anndata import AnnData

from mantispy._core._links import Findings, check_tables
from mantispy._core._objects import STATISTICS, combine, statistics
from mantispy._core.provenance import record_params


def aggregate_objects(
    objects: Mapping[str, AnnData],
    root: str = "Cells",
    func: str | Sequence[str] = STATISTICS,
    relations: Mapping[str, Mapping[str, str]] | None = None,
    score: str | None = None,
) -> AnnData:
    """Roll the per-object tables of an export into one table, one row per `root` object.

    The objects one to one with `root` (its compartments, such as the cytoplasm and nucleus of a cell) and its ancestors are joined onto it.
    The objects of which a root has several, such as the nucleoli of a nucleus or the foci of a cell, are summarised per root with each statistic of `func`.
    Which is which follows the link kinds each table records in ``uns["mantispy"]["links"]``, as :func:`~mantispy.io.read_cellprofiler_csv` writes them, never the counts observed.
    A child is reached through any chain of links, so the foci of a filtered subset of foci still roll into the cell that subset belongs to.

    Missing values of a child are skipped; a root with no child has a count of 0 and NaN for every other statistic.
    ``std`` is the sample standard deviation (``ddof=1``), NaN for a single child, and ``median`` averages the two middle values of an even count.
    Children that link to no root (a parent number of 0) are left out before the statistics, with one warning giving their number for every child.

    A child's columns that name a value instead of measuring one, its text columns and the barcode calls (``Barcode_*``) of a pooled screen, are summarised in ``obs`` by a unanimous call per root: the value every child with one agrees on, and missing where they disagree.
    A single child is trivially unanimous, and a cell whose foci all carry the same misread is still called, so filter on the child count and the score.

    Args:
        objects: The per-object tables, keyed by object name.
        root: The object one row of the result is.
        func: The statistics to take, from ``"count"``, ``"mean"``, ``"median"`` and ``"std"``.
        relations: Link kinds that override the recorded ones, by child and then by parent, for example ``{"Nucleoli": {"Nuclei": "aggregate"}}``.
        score: A numeric ``obs`` column of a child, such as ``"Foci_Barcode_MatchedTo_Score"``, averaged over the children that made the call of each of that child's summarised columns.

    Returns:
        An object-resolution :class:`~anndata.AnnData` with the root's features, those of the joined objects, and per child the column ``<Child>_<column>_<stat>`` for each of its features and statistics, plus ``<Child>_count`` when `func` includes ``"count"``.
        ``var`` keeps the parsed annotation of the child's column and adds ``aggregation``, the statistic, and ``parent``, the root.
        With ``"mean"``, CellProfiler's own ``<Parent>_Mean_<Child>_`` columns are left out for each child rolled up here.
        ``obs`` is the root's, with the number of each joined object as ``Metadata_<Object>ObjectNumber`` and without the bookkeeping :func:`~mantispy.io.read_cellprofiler` leaves out, and per summarised column ``<column>_call``, the unanimous value as text.
        With `score`, ``<column>_call_score`` holds its mean over the children that made the call.

    Raises:
        KeyError: `score` is not a column of a child rolled into `root`.
        ValueError: There is no table for `root`, `func` names an unknown statistic, `relations` names an unknown kind, the links have an error as :func:`~mantispy.io.validate_links` finds them, or two result columns share a name.

    Examples:
        >>> import mantispy as mt
        >>> objects = mt.io.read_cellprofiler_csv("analysis/")  # doctest: +SKIP
        >>> cells = mt.tl.aggregate_objects(objects, root="Cells", func=("count", "mean"))  # doctest: +SKIP
    """
    stats = statistics(func)
    # The links are checked first, so that one error lists every problem.
    findings = Findings(root)
    findings.add(check_tables(objects, root=root, relations=relations))
    findings.raise_errors()
    findings.log()
    adata = combine(dict(objects), root, func=stats, relations=relations, score=score)
    record_params(
        adata, "aggregate_objects", {"root": root, "func": list(stats), "relations": relations, "score": score}
    )
    return adata
