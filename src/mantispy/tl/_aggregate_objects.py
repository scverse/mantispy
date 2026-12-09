"""Roll the objects of a CellProfiler export into one table, one row per root object."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from anndata import AnnData

from mantispy._core._objects import STATISTICS, combine, statistics
from mantispy._core.provenance import record_params


def aggregate_objects(
    objects: Mapping[str, AnnData],
    root: str = "Cells",
    func: str | Sequence[str] = STATISTICS,
    relations: Mapping[str, Mapping[str, str]] | None = None,
) -> AnnData:
    """Roll the per-object tables of an export into one table, one row per `root` object.

    The objects one to one with `root` (its compartments, such as the cytoplasm and nucleus of a cell) and its ancestors are joined onto it.
    The objects of which a root has several, such as the nucleoli of a nucleus or the foci of a cell, are summarised per root with each statistic of `func`.
    Which is which follows the link kinds each table records in ``uns["mantispy"]["links"]``, as :func:`~mantispy.io.read_cellprofiler_csv` writes them, never the counts observed.
    A child is reached through any chain of links, so the foci of a filtered subset of foci still roll into the cell that subset belongs to.

    Missing values of a child are skipped; a root with no child has a count of 0 and NaN for every other statistic.
    ``std`` is the sample standard deviation (``ddof=1``), NaN for a single child, and ``median`` averages the two middle values of an even count.
    Children that link to no root (a parent number of 0) are left out before the statistics, with one warning giving their number for every child.

    Args:
        objects: The per-object tables, keyed by object name.
        root: The object one row of the result is.
        func: The statistics to take, from ``"count"``, ``"mean"``, ``"median"`` and ``"std"``.
        relations: Link kinds that override the recorded ones, by child and then by parent, for example ``{"Nucleoli": {"Nuclei": "aggregate"}}``.

    Returns:
        An object-resolution :class:`~anndata.AnnData` with the root's features, those of the joined objects, and per child the column ``<Child>_<column>_<stat>`` for each of its features and statistics, plus ``<Child>_count`` when `func` includes ``"count"``.
        ``var`` keeps the parsed annotation of the child's column and adds ``aggregation``, the statistic, and ``parent``, the root.
        With ``"mean"``, CellProfiler's own ``<Parent>_Mean_<Child>_`` columns are left out for each child rolled up here.
        ``obs`` is the root's, with the number of each joined object as ``Metadata_<Object>ObjectNumber`` and without the bookkeeping :func:`~mantispy.io.read_cellprofiler` leaves out.

    Raises:
        ValueError: There is no table for `root`, `func` names an unknown statistic, `relations` names an unknown kind, a compartment is not one to one with its parent, a child links to an object number its parent table lacks, or two result columns share a name.

    Examples:
        >>> import mantispy as mt
        >>> objects = mt.io.read_cellprofiler_csv("analysis/")  # doctest: +SKIP
        >>> cells = mt.tl.aggregate_objects(objects, root="Cells", func=("count", "mean"))  # doctest: +SKIP
    """
    stats = statistics(func)
    adata = combine(dict(objects), root, func=stats, relations=relations)
    record_params(adata, "aggregate_objects", {"root": root, "func": list(stats), "relations": relations})
    return adata
