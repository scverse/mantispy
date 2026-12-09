from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import spatialdata as sd

import mantispy as mt
from mantispy._core.frames import as_frame
from mantispy.ds._datasets import (
    _BASE_URL,
    _DATASETS,
    TARGET2_DEFAULT,
    _assemble_cp_posh,
    _assemble_scallops_arv471,
    _plate,
)


@pytest.mark.parametrize(("n_wells", "n_sites"), [(1, 1), (4, 2)])
def test_blobs_is_a_plate_with_everything_on_it(n_wells: int, n_sites: int) -> None:
    sdata = mt.ds.blobs(n_wells=n_wells, n_sites=n_sites)

    assert len(sdata.images) == n_wells * n_sites
    assert len(sdata.labels) == n_wells * n_sites * 3
    assert set(sdata.tables) == {"cells", "wells"}
    assert sdata.tables["wells"].n_obs == n_wells
    assert len(sdata.shapes["BLOBS01_wells"]) == 96


def test_blobs_looks_like_a_plate_that_was_read() -> None:
    sdata = mt.ds.blobs(n_wells=2, n_sites=2)
    cells = np.asarray(sdata["BLOBS01_A01_s1_cells"])
    nuclei = np.asarray(sdata["BLOBS01_A01_s1_nuclei"])
    var = as_frame(sdata.tables["cells"].var)

    assert {"BLOBS01", "BLOBS01_A01", "BLOBS01_A01_s1"} <= set(sdata.coordinate_systems)
    assert sd.get_extent(sdata["BLOBS01_A02_s1_image"], coordinate_system="BLOBS01")["x"][0] == pytest.approx(9000.0)
    assert set(np.unique(nuclei)) <= set(np.unique(cells))
    assert np.array_equal(np.asarray(sdata["BLOBS01_A01_s1_cytoplasm"]), np.where(nuclei > 0, 0, cells))
    assert var.loc["Cells_Intensity_MeanIntensity_DNA", "channel"] == "DNA"
    assert var.loc["Cells_Correlation_Correlation_DNA_RNA", "channel"] == "DNA|RNA"
    for table in sdata.tables.values():
        assert mt.io.validate(table).ok, mt.io.validate(table).errors


def test_the_same_seed_gives_the_same_data() -> None:
    def build(seed: int) -> np.ndarray:
        return np.asarray(mt.ds.blobs(seed=seed).tables["cells"].X)

    assert np.array_equal(build(1), build(1))
    assert not np.array_equal(build(1), build(2))


@pytest.mark.parametrize("name", sorted(_DATASETS))
def test_every_registered_dataset_has_a_loader_and_hashed_files(name: str) -> None:
    entry = _DATASETS[name]

    assert entry.files
    assert all(file.sha256 and (file.s3_key or file.url) for file in entry.files)
    # names starting with an underscore hold files another loader reads, such as JUMP's annotation tables
    assert name.startswith("_") or getattr(mt.ds, name)


def test_jump_target2_default_names_one_pinned_plate_per_source() -> None:
    """A typo in a default barcode otherwise surfaces only over the network, on every tutorial call.

    The s3 key carries the source, so the one-plate-from-every-source invariant is checkable offline.
    """
    source_of = {
        _plate(file.name): file.s3_key.split("/")[1]
        for file in _DATASETS["jump_target2"].files
        if file.s3_key and file.s3_key.startswith("cpg0016-jump/")
    }
    assert set(TARGET2_DEFAULT) <= set(source_of)
    assert sorted(source_of[plate] for plate in TARGET2_DEFAULT) == sorted(set(source_of.values()))


@pytest.mark.network
def test_every_gallery_file_in_the_registry_is_still_served() -> None:
    """The Cell Painting Gallery moves prefixes (cpg0016-jump-assembled went into cpg0016-jump), which 404s a pin."""
    from concurrent.futures import ThreadPoolExecutor
    from urllib.error import HTTPError
    from urllib.request import Request, urlopen

    def missing(key: str) -> bool:
        try:
            urlopen(Request(f"{_BASE_URL}/{key}", method="HEAD"), timeout=30)
        except HTTPError:
            return True
        return False

    keys = [file.s3_key for entry in _DATASETS.values() for file in entry.files if file.s3_key]
    with ThreadPoolExecutor(32) as pool:
        assert [key for key, gone in zip(keys, pool.map(missing, keys), strict=True) if gone] == []


@pytest.mark.network
@pytest.mark.slow
# Entries without a shape do not return an AnnData: jump_plate is a SpatialData and jump_export a directory.
@pytest.mark.parametrize("name", sorted(name for name, entry in _DATASETS.items() if "shape" in entry.metadata))
def test_the_downloads_read_back_at_the_shape_the_registry_claims(name: str) -> None:
    adata = getattr(mt.ds, name)()

    assert list(adata.shape) == _DATASETS[name].metadata["shape"]
    assert adata.obs_names.is_unique
    # A loader that names the perturbation unit also says what kind it is, from the fixed vocabulary, with a
    # sane cardinality. neuropainting sets neither: it varies a design factor, not a reagent.
    if name == "neuropainting":
        assert "Metadata_Perturbation" not in adata.obs
    else:
        assert adata.obs["Metadata_Perturbation"].nunique() >= 2
        assert set(adata.obs["Metadata_Perturbation_Type"].astype(str)) <= {"compound", "orf", "crispr", "untreated"}
    if name == "aconcagua":
        # The guide column is the schema's Metadata_sgRNA, not the non-schema Metadata_Guide.
        assert "Metadata_sgRNA" in adata.obs and "Metadata_Guide" not in adata.obs
        # The tiers the loader's docstring lists.
        tiers = {"control", "positive_control", "strong", "weak", "random"}
        assert set(adata.obs["Metadata_Tier"].astype(str)) == tiers
    if name == "bbbc021":
        assert adata.obs["Metadata_MOA"].notna().all()
        assert adata.obs["Metadata_Control"].sum() == 330
    # Regression test for #63; the cell- or barcode-resolution datasets carry no per-well count.
    if name not in ("jump_cells", "pooled_rare", "scallops_arv471", "cp_posh"):
        assert (adata.obs["Metadata_CellCount"] > 0).all()
        # jump_crispr's count table has no field count and JUMP-Lite publishes one count per well, not per field.
        if name not in ("jump_crispr", "jump_lite"):
            assert adata.obs["Metadata_SiteCount"].between(1, 36).all()


@pytest.mark.network
@pytest.mark.slow
def test_cp_beginner_export_holds_nucleoli_to_roll_up() -> None:
    """The tutorial's example of objects a cell has several of; it is rehosted, so no path of the machine that ran it may be in it."""
    import base64
    import re

    directory = mt.ds.cp_beginner_export()
    cells = mt.io.read_cellprofiler(directory, func=("count", "mean"))
    image = pd.read_csv(directory / "MyExpt_Image.csv")
    assert cells.shape == (848, 757)
    assert cells.n_obs == image["Count_Cells"].sum()
    assert 0 < np.asarray(cells[:, "Nucleoli_count"].X).sum() <= image["Count_Nucleoli"].sum()
    local = re.compile("/lustre|/ictstr01|/home/|/Users/")
    for path in directory.glob("*.csv"):
        text = path.read_text()
        encoded = [base64.b64decode(m) for m in re.findall(r"[A-Za-z0-9+/]{200,}={0,2}", text)]
        assert not local.search(text + "".join(blob.decode("latin1") for blob in encoded)), path.name


@pytest.mark.network
@pytest.mark.slow
def test_cp_translocation_export_reads_one_row_per_cell() -> None:
    """The tutorial's database keeps every object in one table; it is rehosted, so no path of the machine that ran it may be in it."""
    import re

    path = mt.ds.cp_translocation_export()
    cells = mt.io.read_cellprofiler(path)
    assert cells.shape == (4860, 52)
    assert not re.search(rb"/lustre|/ictstr01|/home/|/Users/", path.read_bytes())


@pytest.mark.network
@pytest.mark.slow
def test_cp_advanced_export_holds_no_local_path() -> None:
    """The database is rehosted, so no path of the machine that ran it may be in it."""
    import re
    import sqlite3
    from contextlib import closing

    path = mt.ds.cp_advanced_export()
    with closing(sqlite3.connect(path)) as connection:
        assert connection.execute("select count(*) from Per_Image").fetchone() == (240,)
    # The pipeline the tutorial ships names its author's folder, /Users/pryder, and is kept as written.
    local = re.compile(rb"/lustre|/ictstr01|/home/|/Users/(?!pryder/)")
    tail = b""
    with path.open("rb") as file:
        while chunk := file.read(1 << 26):
            assert not local.search(tail + chunk)
            tail = chunk[-256:]


@pytest.mark.network
@pytest.mark.slow
def test_jump_export_is_an_export_directory_that_reads() -> None:
    """The fixture tutorial 1 reads: a real ExportToSpreadsheet directory, untouched."""
    directory = mt.ds.jump_export()

    assert {path.name for path in directory.glob("*.csv")} == {
        "Cells.csv",
        "Cytoplasm.csv",
        "Experiment.csv",
        "Image.csv",
        "Nuclei.csv",
    }
    # JUMP gives Cytoplasm both parents and Cells none, so Cytoplasm is the root that joins all three.
    adata = mt.io.read_cellprofiler(directory, root="Cytoplasm")
    assert str(adata.obs["Metadata_Well"].iloc[0]) == "J04"
    assert mt.io.validate(adata).ok

    # Each row holds its cytoplasm's own cell and nucleus, matched by the links and not by object number.
    cytoplasm = pd.read_csv(directory / "Cytoplasm.csv")
    for obj in ("Cells", "Nuclei"):
        table = pd.read_csv(directory / f"{obj}.csv").set_index(["ImageNumber", "ObjectNumber"])
        keys = pd.MultiIndex.from_arrays([cytoplasm["ImageNumber"], cytoplasm[f"Parent_{obj}"]])
        np.testing.assert_array_equal(
            np.asarray(adata[:, f"{obj}_AreaShape_Area"].X).ravel(), table.loc[keys, "AreaShape_Area"].to_numpy()
        )
    assert adata.obs["Metadata_Site"].dtype == np.int64


@pytest.mark.network
@pytest.mark.slow
def test_aconcagua_cells_holds_eight_genes_and_the_controls_at_cell_resolution() -> None:
    adata = mt.ds.aconcagua_cells()

    assert adata.shape == (38674, 1483)
    assert adata.uns["mantispy"]["resolution"] == "object"
    genes = {"nontargeting", "RRM1", "DTL", "SKA2", "HAUS6", "ITGAV", "TLN1", "PSMB7", "SF3B3"}
    assert set(adata.obs["Metadata_Gene"].astype(str)) == genes
    assert adata.obs_names.is_unique
    # The guide column is the schema's Metadata_sgRNA, not the non-schema Metadata_Guide.
    assert "Metadata_sgRNA" in adata.obs and "Metadata_Guide" not in adata.obs


@pytest.mark.network
@pytest.mark.slow
def test_jump_cells_holds_controls_and_treatments_at_cell_resolution() -> None:
    adata = mt.ds.jump_cells()

    assert adata.uns["mantispy"]["resolution"] == "object"
    assert adata.obs["Metadata_Well"].nunique() == 24
    assert adata.obs["Metadata_Site"].nunique() == 4
    assert bool(adata.obs["Metadata_Control"].any()) and not bool(adata.obs["Metadata_Control"].all())
    assert adata.obs_names.is_unique
    assert mt.io.validate(adata).ok


@pytest.mark.network
@pytest.mark.slow
def test_jump_cells_keeps_the_quality_of_every_field_and_where_each_cell_sits() -> None:
    """Each field numbers its images from one, and stacking them kept the first field's quality alone."""
    adata = mt.ds.jump_cells()
    images = adata.uns["mantispy"]["image_table"]

    assert len(images) == 24 * 4 and images.index.is_unique
    assert images.index.name == "Metadata_ImageID"
    assert adata.obs["Metadata_ImageID"].isin(images.index).all()
    assert np.isfinite(as_frame(adata.obs)[["Metadata_Center_X", "Metadata_Center_Y"]].to_numpy(dtype=float)).all()
    assert not any("_Center_" in name for name in adata.var_names)


@pytest.mark.network
@pytest.mark.slow
def test_jump_plate_reads_the_fields_that_were_downloaded() -> None:
    sdata = mt.ds.jump_plate()

    assert len(sdata.images) == 2
    assert len(sdata.labels) == 2 * 3
    assert sdata.tables["cells"].n_obs > 0
    # The channel vocabulary comes from load_data, so no invented channel reaches var.
    channels = {
        part for value in as_frame(sdata.tables["cells"].var)["channel"].dropna() for part in str(value).split("|")
    }
    assert channels <= {"AGP", "Brightfield", "Brightfield_H", "Brightfield_L", "DNA", "ER", "Mito", "RNA"}


@pytest.mark.network
@pytest.mark.slow
def test_jump_cells_can_hand_back_only_the_selected_features() -> None:
    full = mt.ds.jump_cells()
    selected = mt.ds.jump_cells(selected=True)

    assert selected.n_obs == full.n_obs
    assert selected.n_vars < full.n_vars
    assert list(selected.var_names) == list(full.var_names[full.var["selected"].to_numpy()])


def test_selecting_without_the_annotation_is_refused() -> None:
    """The mask is computed against the negative controls, which only the annotation names."""
    with pytest.raises(KeyError, match="needs annotate"):
        mt.ds.jump_cells(annotate=False, selected=True)


@pytest.mark.network
@pytest.mark.slow
@pytest.mark.parametrize(
    ("model", "n_features"),
    [
        ("openphenom", 384),
        ("dinov2", 384),
        ("dinov2_random", 384),
        ("subcell", 1536),
        ("morphem", 1920),
        ("cp_measure", 2550),
    ],
)
def test_every_jump_lite_feature_set_reads_back_at_its_own_width(model: str, n_features: int) -> None:
    """The registry records one shape and the generic shape test only ever loads the default model, so the other five widths are asserted nowhere else.

    The rows are the same wells in all six.
    """
    adata = mt.ds.jump_lite(model=model, annotate=False)

    assert adata.shape == (1536, n_features)
    assert adata.obs["Metadata_CellCount"].notna().all()


def test_jump_lite_names_its_feature_sets():
    """The six feature sets cover the same wells, so a typo has to fail loudly rather than silently fall back to one of them."""
    with pytest.raises(ValueError, match="model must be one of"):
        mt.ds.jump_lite(model="openphenome")
    assert "cp_measure" in mt.ds.JUMP_LITE_MODELS


def test_jump_lite_returns_every_feature_set_in_one_row_order(tmp_path, monkeypatch):
    """Each feature set is distributed with the wells in its own order, so two of them stacked by position paired one well's features with another's.

    Read back, every set lists the wells in the same order.
    """
    from mantispy.ds import _datasets

    ids = ["P2_A01", "P1_B01", "P1_A01"]
    wells = pd.DataFrame(
        {
            "Metadata_Plate": ["P2", "P1", "P1"],
            "Metadata_Well": ["A01", "B01", "A01"],
            "Metadata_Source": ["source_4", "source_3", "source_3"],
            "Metadata_Batch": "b1",
            "Metadata_id": ids,
            "value": [2.0, 1.0, 0.0],
        }
    )
    wells.rename(columns={"value": "openphenom_0"}).to_parquet(tmp_path / "openphenom.parquet")
    shuffled = wells.iloc[[2, 0, 1]].reset_index(drop=True)
    shuffled.rename(columns={"value": "dinov2_0"}).to_parquet(tmp_path / "dinov2.parquet")
    pd.DataFrame({"Metadata_id": ids, "cell_count": [100, 110, 120]}).to_parquet(tmp_path / "cell_count.parquet")

    def files(name, cache_dir, select=None):
        return [path for path in sorted(tmp_path.glob("*.parquet")) if select is None or select(path.name)]

    monkeypatch.setattr(_datasets, "_files", files)

    first, second = (mt.ds.jump_lite(model=model, annotate=False) for model in ("openphenom", "dinov2"))

    assert list(first.obs_names) == list(second.obs_names)
    assert np.asarray(first.X)[:, 0].tolist() == np.asarray(second.X)[:, 0].tolist() == [0.0, 1.0, 2.0]


@pytest.mark.parametrize(("model", "parsed"), [("openphenom", False), ("cp_measure", False)])
def test_jump_lite_does_not_read_an_embedding_dimension_as_a_measurement(tmp_path, monkeypatch, model, parsed):
    """The parser finds structure in names that have none: it reads `openphenom_nahualX_17` as the `nahualX` feature group of an `openphenom` object, so the model's own tensor names became feature families and `scale` became the dimension index.

    The staged cp_measure table still uses the retired slash-form names, which no grammar reads, so its columns are kept unparsed.
    """
    from mantispy.ds import _datasets

    names = (
        [f"{model}_nahualX_{index}" for index in range(4)]
        if model == "openphenom"
        else ["cell_0/max/sizeshapeSolidity", "nuclei_3/max/intensityIntensity_MeanIntensity"]
    )
    wells = pd.DataFrame(
        {
            "Metadata_Plate": ["P1", "P1"],
            "Metadata_Well": ["A01", "A02"],
            "Metadata_Source": ["source_3", "source_3"],
            "Metadata_Batch": ["b1", "b1"],
            "Metadata_id": ["P1_A01", "P1_A02"],
            **{name: [float(index), float(index) + 1] for index, name in enumerate(names)},
        }
    )
    wells.to_parquet(tmp_path / f"{model}.parquet")
    pd.DataFrame({"Metadata_id": ["P1_A01", "P1_A02"], "cell_count": [120, 130]}).to_parquet(
        tmp_path / "cell_count.parquet"
    )

    def files(name, cache_dir, select=None):
        return [path for path in sorted(tmp_path.glob("*.parquet")) if select is None or select(path.name)]

    monkeypatch.setattr(_datasets, "_files", files)

    adata = mt.ds.jump_lite(model=model, annotate=False)

    assert bool(adata.var["feature_group"].notna().any()) is parsed
    if model == "cp_measure":
        assert (adata.var["feature_kind"] == "embedding").all()
    assert adata.n_vars == len(names)
    assert list(adata.obs["Metadata_CellCount"]) == [120, 130]


def _write_scallops_fixture(path):
    """A small stand-in for the SCALLOPS upstream table, with the columns scallops_arv471 reads.

    It holds both conditions, a boundary-touching cell, and a cell missing a feature, so the loader's condition filter, boundary drop and NaN drop are all exercised.
    The ARV-471 arm has thirty non-targeting cells, two targeted genes and one olfactory-receptor negative control.
    """
    from mantispy.ds._datasets import _SCALLOPS_FEATURES

    rng = np.random.default_rng(0)
    groups = [
        ("NTC", "NTC_1", "ntc", 15),
        ("NTC", "NTC_2", "ntc", 15),
        ("ESR1", "ESR1_1", "target", 8),
        ("ESR1", "ESR1_2", "target", 8),
        ("CRBN", "CRBN_1", "target", 8),
        ("CRBN", "CRBN_2", "target", 8),
        ("OR1L4", "OR1L4_1", "neg", 8),
    ]
    rows = []
    for gene, guide, kind, n in groups:
        for _ in range(n):
            rows.append((gene, guide, kind, "A", 3, "ARV-471", False))
    clean = len(rows)
    rows += [("NTC", "NTC_1", "ntc", "A", 1, "DMSO", False) for _ in range(5)]
    rows += [("ESR1", "ESR1_1", "target", "A", 3, "ARV-471", True) for _ in range(3)]
    nan_rows = [("CRBN", "CRBN_1", "target", "A", 3, "ARV-471", False) for _ in range(2)]
    rows += nan_rows

    frame = pd.DataFrame(
        rows,
        columns=[
            "gene_symbol",
            "sgRNA_id",
            "type",
            "plate",
            "well",
            "Condition",
            "Cells_Location_IntersectsBoundary_IF",
        ],
    )
    for feature in _SCALLOPS_FEATURES:
        frame[feature] = rng.normal(size=len(frame))
    # The last two rows are nan_rows.
    frame.loc[frame.index[-2:], _SCALLOPS_FEATURES[0]] = np.nan
    frame.to_parquet(path)
    return clean


def _patch_files(monkeypatch, path):
    from mantispy.ds import _datasets

    monkeypatch.setattr(_datasets, "_files", lambda name, cache_dir, select=None: [path])


def test_scallops_arv471_loads_clean_cell_resolution(tmp_path, monkeypatch):
    """The loader keeps only the ARV-471 cells with a full feature vector and validates against the schema."""
    path = tmp_path / "fig3.pq"
    clean = _write_scallops_fixture(path)
    _patch_files(monkeypatch, path)

    adata = _assemble_scallops_arv471()

    assert adata.shape == (clean, 9)
    assert adata.uns["mantispy"]["resolution"] == "object"
    report = mt.io.validate(adata)
    assert report.ok, report.errors
    assert adata.obs_names.is_unique
    assert "Condition" not in adata.obs
    # Spec 10 vocabulary: NTC guides are negcon, every other guide (targets and the olfactory negatives) a treatment.
    assert set(adata.obs["Metadata_Control_Type"].astype(str)) == {"negcon", "treatment"}


def test_scallops_arv471_maps_controls_and_guides(tmp_path, monkeypatch):
    """NTC becomes the non-targeting control, and every other guide is a targeted perturbation."""
    path = tmp_path / "fig3.pq"
    _write_scallops_fixture(path)
    _patch_files(monkeypatch, path)

    adata = _assemble_scallops_arv471()
    obs = as_frame(adata.obs)

    assert "NTC" not in set(obs["Metadata_Gene"].astype(str))
    assert "nontargeting" in set(obs["Metadata_Gene"].astype(str))
    assert obs["Metadata_Gene"].nunique() == 4  # nontargeting, ESR1, CRBN, OR1L4
    assert obs["Metadata_sgRNA"].nunique() == 7
    assert list(obs["Metadata_Perturbation"].astype(str)) == list(obs["Metadata_sgRNA"].astype(str))
    assert set(obs["Metadata_Perturbation_Type"].astype(str)) == {"crispr"}
    # Both control and targeted cells are present, and only the NTC cells are marked control.
    control = obs["Metadata_Control"].to_numpy()
    assert control.dtype == bool
    assert control.any() and not control.all()
    assert control.sum() == 30
    assert set(obs.loc[control, "Metadata_Gene"].astype(str)) == {"nontargeting"}
    assert list(obs["Metadata_Well"].unique()) == ["W03"]


def test_scallops_arv471_runs_hit_calling(tmp_path, monkeypatch):
    path = tmp_path / "fig3.pq"
    _write_scallops_fixture(path)
    _patch_files(monkeypatch, path)

    adata = _assemble_scallops_arv471()

    result = mt.tl.hit_calling(
        adata,
        groupby="Metadata_Gene",
        reference="negcon",
        replicate="Metadata_sgRNA",
        n_permutations=50,
        seed=0,
        copy=True,
    )

    hits = result.uns["mantispy"]["hits"]
    assert isinstance(hits, pd.DataFrame)
    assert not hits.empty
    assert {"group", "is_hit"} <= set(hits.columns)


#: CellStats-style names that, like the real ones, carry no CellProfiler structure.
_CP_POSH_FIXTURE_FEATURES = (
    "nucleus_mask_height",
    "nucleus_mask_area_pixel_sq",
    "cell_mask_eccentricity",
    "median_cell_mask_DAPI_pixel_intensity",
    "mean_cell_mask_WGA_pixel_intensity",
    "cyto_mask_solidity",
)


def _write_cp_posh_fixture(path):
    """A small stand-in for the cp-POSH upstream parquet, with the columns cp_posh reads.

    The metadata columns are written as the pandas MultiIndex, as the real file stores them, so the loader's ``reset_index`` brings them back.
    It holds both control classes (non-targeting and intergenic) and three targeted genes, so the control mapping and the gene and guide counts are all exercised.
    """
    from mantispy.ds._datasets import _CP_POSH_METADATA

    rng = np.random.default_rng(0)
    groups = [
        ("nontargeting", "ntc_1", 20, 0.0),
        ("nontargeting", "ntc_2", 20, 0.0),
        ("intergenic", "int_1", 15, 0.0),
        ("intergenic", "int_2", 15, 0.0),
        ("KIF18A", "KIF18A_1", 10, 3.0),
        ("KIF18A", "KIF18A_2", 10, 3.0),
        ("PSMB1", "PSMB1_1", 10, 2.5),
        ("ARPC4", "ARPC4_1", 10, 2.0),
    ]
    rows, shifts = [], []
    for gene, guide, n, shift in groups:
        for _ in range(n):
            # In _CP_POSH_METADATA order: barcode (the guide), gene_id (the gene), treatment, plate_well, plate, ID.
            rows.append((guide, gene, "none", "EL37_B04", "EL37", f"EL37_B04_{len(rows)}"))
            shifts.append(shift)
    frame = pd.DataFrame(rows, columns=list(_CP_POSH_METADATA))
    for feature in _CP_POSH_FIXTURE_FEATURES:
        frame[feature] = rng.normal(size=len(frame)) + np.asarray(shifts)
    controls = int(sum(n for _, _, n, _ in groups[:4]))  # non-targeting + intergenic
    frame.set_index(list(_CP_POSH_METADATA)).to_parquet(path)
    return len(frame), controls


def test_cp_posh_loads_clean_cell_resolution(tmp_path, monkeypatch):
    """Every cell keeps a full feature vector and the object validates against the schema at cell resolution."""
    path = tmp_path / "cp_posh.pq"
    cells, _ = _write_cp_posh_fixture(path)
    _patch_files(monkeypatch, path)

    adata = _assemble_cp_posh()

    assert adata.shape == (cells, len(_CP_POSH_FIXTURE_FEATURES))
    assert adata.uns["mantispy"]["resolution"] == "object"
    assert adata.X.dtype == np.float32
    report = mt.io.validate(adata)
    assert report.ok, report.errors
    assert adata.obs_names.is_unique
    assert set(adata.var_names) == set(_CP_POSH_FIXTURE_FEATURES)
    assert not adata.var["is_feature"].isna().any()
    # obs is categorized like every other loader's, so string columns are not left as object on 163k rows.
    assert adata.obs["Metadata_Gene"].dtype == "category"


def test_cp_posh_maps_controls_and_guides(tmp_path, monkeypatch):
    path = tmp_path / "cp_posh.pq"
    _, controls = _write_cp_posh_fixture(path)
    _patch_files(monkeypatch, path)

    adata = _assemble_cp_posh()
    obs = as_frame(adata.obs)

    assert obs["Metadata_Gene"].nunique() == 5  # nontargeting, intergenic, KIF18A, PSMB1, ARPC4
    assert obs["Metadata_sgRNA"].nunique() == 8
    assert list(obs["Metadata_Perturbation"].astype(str)) == list(obs["Metadata_sgRNA"].astype(str))
    assert set(obs["Metadata_Perturbation_Type"].astype(str)) == {"crispr"}
    # Both control classes and a targeted gene are present.
    genes = set(obs["Metadata_Gene"].astype(str))
    assert {"nontargeting", "intergenic"} <= genes
    assert genes - {"nontargeting", "intergenic"}
    control = obs["Metadata_Control"].to_numpy()
    assert control.dtype == bool
    assert control.any() and not control.all()
    assert control.sum() == controls
    assert set(obs.loc[control, "Metadata_Gene"].astype(str)) == {"nontargeting", "intergenic"}
    assert list(obs["Metadata_Well"].unique()) == ["B04"]


def test_cp_posh_runs_hit_calling(tmp_path, monkeypatch):
    path = tmp_path / "cp_posh.pq"
    _write_cp_posh_fixture(path)
    _patch_files(monkeypatch, path)

    adata = _assemble_cp_posh()

    # One well holds every guide, a pooled design, so the null draws whole guides.
    result = mt.tl.hit_calling(
        adata,
        groupby="Metadata_Gene",
        reference="negcon",
        replicate="Metadata_sgRNA",
        n_permutations=50,
        seed=0,
        copy=True,
    )

    hits = result.uns["mantispy"]["hits"]
    assert isinstance(hits, pd.DataFrame)
    assert not hits.empty
    assert {"group", "is_hit", "distance", "qvalue"} <= set(hits.columns)
    # The fixture shifts KIF18A three sigma off the controls, the strongest planted signal.
    ranked = hits.set_index("group")
    assert ranked["distance"].idxmax() == "KIF18A"
    assert ranked.loc["KIF18A", "qvalue"] <= ranked["qvalue"].median()


def test_fetch_variant_declares_feature_kind_for_a_staged_embedding(tmp_path, monkeypatch):
    """A staged 1.0 embedding object cannot be migrated unless its feature_kind is declared (jump_lite regression)."""
    import anndata as ad

    from mantispy._core.features import empty_annotation
    from mantispy.ds import _datasets

    names = [f"openphenom_dim{i}" for i in range(4)]
    var = empty_annotation(names).drop(columns="feature_kind")
    var["is_feature"] = True
    obj = ad.AnnData(
        X=np.ones((2, 4), dtype=np.float32),
        obs=pd.DataFrame({"Metadata_Plate": ["P1", "P1"], "Metadata_Well": ["A01", "A02"]}, index=["0", "1"]),
        var=var,
    )
    obj.uns["mantispy"] = {"schema_version": "1.0", "resolution": "well"}
    path = tmp_path / "jump_lite_openphenom.h5ad"
    obj.write_h5ad(path)

    monkeypatch.setattr(_datasets, "_files", lambda name, cache_dir, select=None: [path])

    # Without a declared kind the staged object cannot be migrated (the feature names are not CellProfiler's).
    with pytest.raises(ValueError, match="feature_kind"):
        _datasets._fetch_variant("jump_lite", "jump_lite_openphenom.h5ad", None)

    # Declaring it lets the object migrate and validate at the current schema.
    loaded = _datasets._fetch_variant("jump_lite", "jump_lite_openphenom.h5ad", None, feature_kind="embedding")
    assert (loaded.var["feature_kind"] == "embedding").all()
    assert mt.io.validate(loaded).ok, mt.io.validate(loaded).errors
