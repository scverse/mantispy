# Reading and writing

```{eval-rst}
.. module:: mantispy.io
.. currentmodule:: mantispy
```

Read CellProfiler exports, profiles, plates and JUMP data into `AnnData` or `SpatialData`, and check them against the schema.

```{eval-rst}
.. autosummary::
   :toctree: generated

   io.read_cellprofiler
   io.read_cellprofiler_csv
   io.read_cellprofiler_sqlite
   io.read_profiles
   io.read_cellprofiler_spatialdata
   io.read_cellprofiler_gallery
   io.read_jump
   io.unexpressed_genes
   io.read
   io.write
   io.stamp
   io.from_dataframe
   io.from_embedding
   io.validate
   io.validate_links
```

```{eval-rst}
.. autoclass:: mantispy._core.schema.ValidationReport
    :members:

.. autoclass:: mantispy._core.schema.Finding

.. autoclass:: mantispy._core.schema.LinkGraph
```
