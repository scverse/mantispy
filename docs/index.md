# mantispy - Image-based profiling in Python

mantispy brings Cell Painting and other image-based profiling data into the scverse ecosystem, from reading what a pipeline wrote through quality control, normalization and batch correction to evaluating what survived.
Everything operates on an `AnnData`, so scanpy’s PCA, neighbors, UMAP and Leiden work on the same object, and {func}`~mantispy.io.read_cellprofiler_gallery` and {func}`~mantispy.io.read_cellprofiler_spatialdata` read the images behind the profiles as `SpatialData`.

mantispy follows three canonical workflows, and each has its own tutorials:

- {doc}`Compound screens <tutorials/compound_screens>`: call hits, group them by mechanism of action, test enrichment and fit dose responses.
- {doc}`Genetic screens <tutorials/genetic_screens>`: aggregate guides to genes and read a CRISPR screen as clusters and gene sets.
- {doc}`Learned embeddings <tutorials/data/embeddings>`: bring in features from a trained model and treat them like measured ones.

Have your own table? {doc}`Bring your own data <tutorials/data/bring_your_own>` takes it to a stamped mantispy object.

::::{grid} 1 2 2 3
:gutter: 3

:::{grid-item-card} {octicon}`desktop-download;1.5em;sd-mr-1` Installation
:link: installation
:link-type: doc

New to *mantispy*? Check out the installation guide.
:::

:::{grid-item-card} {octicon}`rocket;1.5em;sd-mr-1` Quickstart
:link: tutorials/overview
:link-type: doc

The whole workflow on one page, from a public screen to called hits.
:::

:::{grid-item-card} {octicon}`play;1.5em;sd-mr-1` Tutorials
:link: tutorials/general
:link-type: doc

The tutorials walk you through real-world applications of mantispy.
:::

:::{grid-item-card} {octicon}`code-square;1.5em;sd-mr-1` API reference
:link: api
:link-type: doc

The API reference contains a detailed description of the mantispy API.
:::

:::{grid-item-card} {octicon}`comment-discussion;1.5em;sd-mr-1` Discussion
:link: https://discourse.scverse.org/

Need help? Reach out on our forum to get your questions answered.
:::

:::{grid-item-card} {octicon}`mark-github;1.5em;sd-mr-1` GitHub
:link: https://github.com/scverse/mantispy

Found a bug? Interested in improving mantispy? Check out our GitHub for the latest developments.
:::
::::

## Citation

```{eval-rst}
.. include:: about/cite.md
    :start-line: 2
    :parser: myst
```

```{toctree}
:caption: Getting started
:hidden: true
:maxdepth: 2

installation
tutorials/overview
```

```{toctree}
:caption: Guides
:hidden: true
:maxdepth: 2

tutorials/general
tutorials/compound_screens
tutorials/genetic_screens
tutorials/single_cells
case_studies/index
```

```{toctree}
:caption: Reference
:hidden: true
:maxdepth: 2

api
data_model/index
data_model/stamp_reference
data_model/schema_spec
about/known_limitations
about/background
```

```{toctree}
:caption: Project
:hidden: true
:maxdepth: 2

contributing
about/cite
references
GitHub <https://github.com/scverse/mantispy>
Discourse <https://discourse.scverse.org/>
```
