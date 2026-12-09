# CellProfiler tutorials

CellProfiler’s [Beginner, Advanced and Translocation tutorials](https://tutorials.cellprofiler.org) teach you how to segment cells and measure them.
The Beginner and Advanced tutorials stop once the measurements are exported, and the Translocation tutorial goes on in CellProfiler Analyst, where you train a classifier and plot its share of positive cells against the dose.
Each notebook below loads the export of the tutorial’s final pipeline, which mantispy hosts, and analyses it with mantispy to answer a biological question about the cells.
The docs show the Advanced notebook as it was run and don’t run it again, because its database is a download of about a gigabyte.

To analyse your own export, replace the download in the first code cell with the folder that your ExportToSpreadsheet wrote or the database that your ExportToDatabase wrote.
mantispy reads the plate and well of each image from the `Metadata_Plate` and `Metadata_Well` columns, so make your pipeline’s Metadata module write them.
Add the treatment of each well in the same way, or pass a table of it per well with `platemap=` to `mt.io.read_cellprofiler`.

```{toctree}
:maxdepth: 1

beginner
advanced
translocation
```
