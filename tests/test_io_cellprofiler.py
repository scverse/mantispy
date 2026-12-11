"""Reading CellProfiler exports: per-object tables, and the one profile read_cellprofiler joins from them."""

import logging
import re
import shutil
import sqlite3
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import mantispy as mt
from mantispy._core import _links
from mantispy._core.schema import validate
from mantispy.io import _cellprofiler

#: Slices of real exports of the CellProfiler tutorials and of PERISCOPE (cpg0021, plate CP257A, Well1 site 21):
#: the first images and a few linked objects of each table, with absolute paths scrubbed.
#: The SQLite databases hold the same objects as the CSV slices of the same tutorial.
EXPORTS = Path(__file__).parent / "data" / "cellprofiler"
SQLITE = EXPORTS / "sqlite"
#: How the count check's warning starts: the slices above keep the image table's Count_ columns of the whole export.
COUNTS_DIFFER = "the rows of "


def _warnings_besides_counts(caplog) -> list[str]:
    """The warnings logged, without the one the count check gives on every slice."""
    return [r.getMessage() for r in caplog.records if not r.getMessage().startswith(COUNTS_DIFFER)]


def _with_sliced_counts(directory: Path, image: str = "Image.csv") -> Path:
    """`directory` with its image table counting the rows its slices keep, so the count check passes."""
    frame = pd.read_csv(directory / image)
    for column in [c for c in frame.columns if c.startswith("Count_")]:
        path = directory / image.replace("Image", column.removeprefix("Count_"))
        rows = pd.read_csv(path).groupby("ImageNumber").size() if path.is_file() else pd.Series(dtype=int)
        frame[column] = frame["ImageNumber"].map(rows).fillna(0).astype(int)
    frame.to_csv(directory / image, index=False)
    return directory


def _assert_same_tables(left: dict, right: dict) -> None:
    assert sorted(left) == sorted(right)
    for name in left:
        a, b = left[name], right[name]
        assert list(a.var_names) == list(b.var_names), name
        np.testing.assert_allclose(a.X, b.X, rtol=1e-12, err_msg=name)
        for column in ("Metadata_ImageID", "Metadata_ObjectNumber", "Metadata_Plate", "Metadata_Well", "Metadata_Site"):
            if column in a.obs:
                assert list(a.obs[column]) == list(b.obs[column]), (name, column)
        # The database held CellProfiler's integer columns, such as the bounding box, as floats.
        assert a.obs.dtypes.astype(str).to_dict() == b.obs.dtypes.astype(str).to_dict(), name
        assert a.uns["mantispy"]["links"] == b.uns["mantispy"]["links"], name
        images = a.uns["mantispy"]["image_table"], b.uns["mantispy"]["image_table"]
        assert images[0].dtypes.astype(str).to_dict() == images[1].dtypes.astype(str).to_dict(), name


# --- the profile, on the synthetic export ------------------------------------


@pytest.mark.parametrize("link_on", ["child", "primary"])
def test_parent_link_is_found_on_either_table(tmp_path, make_cellprofiler_dir, link_on):
    """CellProfiler writes Parent_Nuclei on the primary table when cells came from nuclei, and Parent_Cells on the child table otherwise."""
    directory = make_cellprofiler_dir(tmp_path / link_on, link_on=link_on)
    adata = mt.io.read_cellprofiler(directory)
    assert "Nuclei_AreaShape_Area" in adata.var_names
    assert np.isfinite(adata[:, "Nuclei_AreaShape_Area"].X).all()


def test_objects_linked_only_through_a_shared_child_are_joined(tmp_path, make_cellprofiler_dir):
    """JUMP gives Cytoplasm a Parent_Cells and a Parent_Nuclei and Cells no parent, so Cells and Nuclei are related only through it (#61)."""
    directory = make_cellprofiler_dir(tmp_path / "jump", link_on="child")
    cells = pd.read_csv(directory / "Cells.csv")
    nuclei = pd.read_csv(directory / "Nuclei.csv")
    n = cells["ObjectNumber"].max()
    # The nucleus of cell k is number n + 1 - k, so pairing by object number would be wrong.
    nuclei["ObjectNumber"] = n + 1 - nuclei["ObjectNumber"]
    nuclei.drop(columns=["Parent_Cells"]).to_csv(directory / "Nuclei.csv", index=False)
    pd.DataFrame(
        {
            "ImageNumber": cells["ImageNumber"],
            "ObjectNumber": cells["ObjectNumber"],
            "Parent_Cells": cells["ObjectNumber"],
            "Parent_Nuclei": n + 1 - cells["ObjectNumber"],
            "AreaShape_Area": 100.0,
        }
    ).to_csv(directory / "Cytoplasm.csv", index=False)

    adata = mt.io.read_cellprofiler(directory)

    expected = nuclei.set_index(["ImageNumber", "ObjectNumber"])["AreaShape_Area"]
    keys = list(zip(cells["ImageNumber"], n + 1 - cells["ObjectNumber"], strict=True))
    np.testing.assert_allclose(adata[:, "Nuclei_AreaShape_Area"].X.ravel(), expected.loc[keys].to_numpy())


def test_an_object_without_a_link_is_left_out_not_paired_by_number(tmp_path, make_cellprofiler_dir, caplog):
    """Merging on ObjectNumber alone would pair unrelated objects with no error."""
    directory = make_cellprofiler_dir(tmp_path / "nolink", link_on="child")
    pd.read_csv(directory / "Nuclei.csv").drop(columns=["Parent_Cells"]).to_csv(directory / "Nuclei.csv", index=False)
    with caplog.at_level(logging.INFO, logger="scverse.mantispy"):
        adata = mt.io.read_cellprofiler(directory)
    assert not [name for name in adata.var_names if name.startswith("Nuclei_")]
    assert "Nuclei links to no other object, so the read leaves it out" in caplog.text


def test_a_compartment_that_is_not_one_to_one_raises(tmp_path, make_cellprofiler_dir):
    directory = make_cellprofiler_dir(tmp_path / "dup", one_to_one=False)
    with pytest.raises(ValueError, match="more than one Nuclei"):
        mt.io.read_cellprofiler(directory)
    adata = mt.io.read_cellprofiler(directory, relations={"Nuclei": {"Cells": "aggregate"}}, func="count")
    assert adata[:, "Nuclei_count"].X.sum() == 25


def test_a_link_nothing_explains_leaves_its_table_out_and_suggests_its_kind(tmp_path, make_cellprofiler_dir, caplog):
    """Without the pipeline, only the compartments with matching counts and RelateObjects' columns are read by name."""
    directory = make_cellprofiler_dir(tmp_path / "spots")
    image = pd.read_csv(directory / "Image.csv").assign(Count_Spots=2)
    image.to_csv(directory / "Image.csv", index=False)
    pd.DataFrame(
        {"ImageNumber": [1, 1], "ObjectNumber": [1, 2], "Parent_Cells": [1, 1], "Intensity_MeanIntensity_DNA": 0.5}
    ).to_csv(directory / "Spots.csv", index=False)
    suggestion = "relations={'Spots': {'Cells': 'aggregate'}}"
    with caplog.at_level(logging.WARNING, logger="scverse.mantispy"):
        tables = mt.io.read_cellprofiler_csv(directory)
        adata = mt.io.read_cellprofiler(directory, func="count")
    assert "Spots" not in tables
    assert "Spots_count" not in adata.var_names
    assert caplog.text.count("Nothing says what the link from Spots to Cells means") == 2
    assert suggestion in caplog.text
    # The root's own links decide what a row is, so they are never guessed.
    with pytest.raises(ValueError, match=re.escape(suggestion)):
        mt.io.read_cellprofiler(directory, root="Spots")
    adata = mt.io.read_cellprofiler(directory, relations={"Spots": {"Cells": "aggregate"}}, func="count")
    assert adata[:, "Spots_count"].X.ravel().tolist()[:2] == [2.0, 0.0]


def test_a_wide_export_reads_without_a_fragmentation_warning(tmp_path, make_cellprofiler_dir):
    """Joining a wide object table once trips pandas' fragmentation warning; the readers add columns via concat so it does not (reading a real CellProfiler export was noisy)."""
    directory = make_cellprofiler_dir(tmp_path / "wide", extra_object_columns=150)
    with warnings.catch_warnings():
        warnings.simplefilter("error", pd.errors.PerformanceWarning)
        adata = mt.io.read_cellprofiler(directory)
        # The non-features of the joined objects, which the per-object tables keep, were added one at a time.
        mt.io.read_cellprofiler(EXPORTS / "beginner", func="mean")
    assert "Nuclei_AreaShape_Area" in adata.var_names


def test_platemap_is_joined_by_well(cellprofiler_dir, platemap_path):
    adata = mt.io.read_cellprofiler(cellprofiler_dir, platemap=platemap_path)
    mt.pp.annotate_controls(adata, negcon=("DMSO",))
    assert set(adata.obs["Metadata_Perturbation"]) == {"DMSO", "compound_a"}
    assert adata.obs["Metadata_Control"].sum() == 12
    assert adata.uns["mantispy"]["params"]["read_cellprofiler"]["root"] == "Cells"


def test_a_duplicated_platemap_row_is_refused(cellprofiler_dir, platemap_path):
    """Merging it would multiply the cells of that well and leave the object with more rows than the images produced."""
    frame = pd.read_csv(platemap_path)
    doubled = pd.concat([frame, frame.iloc[[0]]], ignore_index=True)

    with pytest.raises(ValueError, match="more than one row"):
        mt.io.read_cellprofiler(cellprofiler_dir, platemap=doubled)


def test_metadata_on_both_the_object_and_image_tables_keeps_the_image_value(tmp_path, make_cellprofiler_dir):
    """CellProfiler can copy image metadata into the object tables, and the merge then suffixed the pair Metadata_Plate_x/_y, so the schema's plate column vanished silently."""
    directory = make_cellprofiler_dir(tmp_path / "collide")
    cells = pd.read_csv(directory / "Cells.csv")
    cells["Metadata_Plate"] = "from_the_object_table"
    cells.to_csv(directory / "Cells.csv", index=False)

    adata = mt.io.read_cellprofiler(directory)

    assert not [column for column in adata.obs.columns if column.endswith(("_x", "_y"))]
    assert set(adata.obs["Metadata_Plate"]) == {"P1"}
    assert validate(adata).ok, validate(adata).errors


def test_a_missing_root_or_a_path_that_is_no_export_says_why(cellprofiler_dir, tmp_path):
    with pytest.raises(ValueError, match=r"no 'Nope' table; pass root= one of \['Cells', 'Nuclei'\]"):
        mt.io.read_cellprofiler(cellprofiler_dir, root="Nope")
    (tmp_path / "empty").mkdir()
    (tmp_path / "empty" / "notes.txt").write_text("")
    with pytest.raises(FileNotFoundError, match=r"not a CellProfiler export.*notes.txt"):
        mt.io.read_cellprofiler(tmp_path / "empty")


def test_a_missing_root_names_every_object_on_either_route():
    """The bonus tutorials name their cells CellposeCells, which measure nothing and were left out of the names."""
    objects = mt.io.read_cellprofiler_csv(EXPORTS / "translocation")
    for read in (
        lambda: mt.io.read_cellprofiler(EXPORTS / "translocation", root="CellposeCells"),
        lambda: mt.tl.aggregate_objects(objects, root="CellposeCells"),
    ):
        with pytest.raises(ValueError, match=r"pass root= one of \['Cells \(no features\)', 'Cytoplasm', 'Nuclei'\]"):
            read()
    unlinked = {name: table for name, table in objects.items() if name != "Cytoplasm"}
    for table in unlinked.values():
        table.uns["mantispy"]["links"] = {}
    unlinked["Nuclei"] = unlinked["Nuclei"][:, []]
    with pytest.raises(ValueError, match=r"pass root= one of \['Cells \(no features\)', 'Nuclei \(no features\)'\]"):
        mt.tl.aggregate_objects(unlinked, root="CellposeCells")


def test_a_path_that_is_not_an_export_names_the_right_one(tmp_path):
    """A missing path, one table of an export, and a spreadsheet export given to the database reader all said only that no export was found."""
    with pytest.raises(FileNotFoundError, match="does not exist"):
        mt.io.read_cellprofiler(tmp_path / "nope")
    with pytest.raises(FileNotFoundError, match="pass the directory that holds it"):
        mt.io.read_cellprofiler(EXPORTS / "beginner" / "MyExpt_Cells.csv")
    with pytest.raises(FileNotFoundError, match="ExportToSpreadsheet export; read it with mt.io.read_cellprofiler_csv"):
        mt.io.read_cellprofiler_sqlite(EXPORTS / "beginner")


@pytest.mark.parametrize("func", [True, "sum"])
def test_func_that_names_no_statistic_is_refused(func):
    with pytest.raises(ValueError, match="func must name one or more of"):
        mt.io.read_cellprofiler(EXPORTS / "beginner", func=func)


def test_a_3d_export_is_refused(tmp_path, make_cellprofiler_dir):
    directory = make_cellprofiler_dir(tmp_path / "3d")
    cells = pd.read_csv(directory / "Cells.csv").assign(Location_Center_Z=3.0)
    cells.to_csv(directory / "Cells.csv", index=False)
    with pytest.raises(ValueError, match="3D"):
        mt.io.read_cellprofiler(directory)


def test_a_cp_object_is_identifiable_without_parsing_obs_names(cellprofiler_dir):
    """A primary object is identified by its own columns; the index carries no meaning."""
    adata = mt.io.read_cellprofiler(cellprofiler_dir)
    assert {"Metadata_ImageID", "Metadata_ObjectType", "Metadata_ObjectNumber"} <= set(adata.obs.columns)
    assert set(adata.obs["Metadata_ObjectType"]) == {"Cells"}
    assert not adata.obs[["Metadata_ImageID", "Metadata_ObjectNumber"]].duplicated().any()
    scrambled = adata.copy()
    scrambled.obs_names = [f"x{i}" for i in range(scrambled.n_obs)]
    assert validate(scrambled).ok, validate(scrambled).errors


def test_related_object_numbers_survive_a_cp_read(tmp_path, make_cellprofiler_dir):
    """Nuclei/cytoplasm instance numbers are kept as Metadata_<obj>ObjectNumber, not dropped (spec 5.4)."""
    directory = make_cellprofiler_dir(tmp_path / "related", link_on="child")
    adata = mt.io.read_cellprofiler(directory)
    assert (adata.obs["Metadata_NucleiObjectNumber"].to_numpy() == adata.obs["Metadata_ObjectNumber"].to_numpy()).all()


def test_image_table_holds_every_image_keyed_by_image_id(cellprofiler_dir):
    adata = mt.io.read_cellprofiler(cellprofiler_dir)
    table = adata.uns["mantispy"]["image_table"]
    assert table.index.name == "Metadata_ImageID"
    assert set(adata.obs["Metadata_ImageID"]) == set(table.index)
    assert {"Count_Cells", "Metadata_Plate", "ImageQuality_FocusScore_DNA"} <= set(table.columns)
    assert validate(adata).ok, validate(adata).errors


def test_the_image_table_keeps_every_image_measurement_once():
    """It kept only quality and counts, so the thresholds of an image were lost, and every object held its own copy."""
    objects = mt.io.read_cellprofiler_csv(EXPORTS / "beginner")
    table = objects["Cells"].uns["mantispy"]["image_table"]
    assert [c for c in table.columns if c.startswith("Threshold_")]
    assert not [c for c in table.columns if c.startswith(("ModuleError_", "ExecutionTime_"))]
    assert all(table is objects[name].uns["mantispy"]["image_table"] for name in objects)
    assert not [name for name in mt.io.read_cellprofiler(EXPORTS / "beginner").var_names if "Threshold" in name]


def test_a_link_to_the_objects_a_subset_was_filtered_from_needs_no_table(tmp_path, make_cellprofiler_dir):
    """JUMP links Cells to CellsIncludingEdges, which it counts but never exports; a missing compartment is an error."""
    directory = make_cellprofiler_dir(tmp_path / "edges")
    pd.read_csv(directory / "Cells.csv").assign(Parent_CellsIncludingEdges=1).to_csv(
        directory / "Cells.csv", index=False
    )
    with pytest.raises(ValueError, match="The export has no CellsIncludingEdges table, but Cells link to"):
        mt.io.read_cellprofiler_csv(directory)
    tables = mt.io.read_cellprofiler_csv(directory, relations={"Cells": {"CellsIncludingEdges": "subset"}})
    assert "Metadata_CellsIncludingEdgesObjectNumber" not in tables["Cells"].obs


def test_a_compartment_without_a_root_is_kept_in_its_table_and_left_out_of_the_profile(
    tmp_path, make_cellprofiler_dir, caplog
):
    """PERISCOPE has a few cytoplasm objects with no cell (parent 0) on some sites."""
    directory = make_cellprofiler_dir(tmp_path / "orphan", link_on="child")
    nuclei = pd.read_csv(directory / "Nuclei.csv")
    nuclei.loc[0, "Parent_Cells"] = 0
    nuclei.to_csv(directory / "Nuclei.csv", index=False)
    cells = pd.read_csv(directory / "Cells.csv")
    cells.loc[0, "Children_Nuclei_Count"] = 0
    cells.to_csv(directory / "Cells.csv", index=False)

    tables = mt.io.read_cellprofiler_csv(directory)
    assert tables["Nuclei"].n_obs == len(nuclei)
    with caplog.at_level(logging.INFO, logger="scverse.mantispy"):
        adata = mt.io.read_cellprofiler(directory)
    assert "left out 1 of 24 Nuclei object(s), which link to no Cells; 1 Cells object(s) have no Nuclei" in caplog.text
    assert np.isnan(adata[:, "Nuclei_AreaShape_Area"].X).sum() == 1
    with pytest.raises(ValueError, match="strict=False"):
        mt.io.read_cellprofiler(directory, strict=True)


# --- per-object tables of the tutorial exports ------------------------------


def test_every_object_table_is_read_with_its_link_kinds():
    """Beginner: Nucleoli belong to nuclei many to one; NucleoliChildObjects, RelateObjects' saved copy, only carries the link."""
    tables = mt.io.read_cellprofiler_csv(EXPORTS / "beginner")
    assert {name: t.uns["mantispy"]["links"] for name, t in tables.items()} == {
        "Cells": {"Nuclei": "compartment"},
        "Cytoplasm": {"Cells": "compartment", "Nuclei": "compartment"},
        "Nuclei": {},
        "Nucleoli": {"Nuclei": "aggregate"},
    }
    nucleoli = pd.read_csv(EXPORTS / "beginner" / "MyExpt_Nucleoli.csv")
    assert tables["Nucleoli"].n_obs == len(nucleoli)
    assert tables["Nucleoli"].obs["Metadata_NucleiObjectNumber"].tolist() == nucleoli["Parent_Nuclei"].tolist()
    for table in tables.values():
        assert validate(table).ok, validate(table).errors


def test_a_table_of_locations_only_is_valid_and_round_trips(tmp_path):
    """Translocation measures nothing on its cells, which keep their locations and links."""
    cells = mt.io.read_cellprofiler_csv(EXPORTS / "translocation")["Cells"]
    assert cells.n_vars == 0
    assert {"Metadata_Center_X", "Cells_Location_Center_X"} <= set(cells.obs.columns)
    mt.io.write(cells, tmp_path / "cells.h5ad")
    assert mt.io.read(tmp_path / "cells.h5ad").uns["mantispy"]["links"] == {"Nuclei": "compartment"}


def test_a_tab_delimited_export_reads_like_the_csv_one():
    """A run set to tab delimiters writes Run1_Image.txt, which was not recognised as an export."""
    _assert_same_tables(
        mt.io.read_cellprofiler_csv(EXPORTS / "beginner_nulltab"), mt.io.read_cellprofiler_csv(EXPORTS / "beginner")
    )


def test_a_combined_table_splits_into_the_per_object_tables(caplog):
    """ExportToSpreadsheet can write every object into one file with two header rows, and no pipeline beside it."""
    beginner = mt.io.read_cellprofiler_csv(EXPORTS / "beginner")
    with caplog.at_level(logging.WARNING, logger="scverse.mantispy"):
        _assert_same_tables(mt.io.read_cellprofiler_csv(EXPORTS / "beginner_combined"), beginner)
    assert "relations={'NucleoliChildObjects': {'Nucleoli': 'carrier'}}" in caplog.text
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="scverse.mantispy"):
        combined = mt.io.read_cellprofiler_csv(
            EXPORTS / "beginner_combined", relations={"NucleoliChildObjects": {"Nucleoli": "carrier"}}
        )
    assert not _warnings_besides_counts(caplog)
    _assert_same_tables(combined, beginner)


@pytest.mark.parametrize("database", ["beginner_db_view.db", "beginner_db_single.db"])
def test_an_sqlite_export_reads_like_the_csv_one(database):
    """One table per object with a Per_Object view, or one Per_Object table that lines the objects up."""
    _assert_same_tables(
        mt.io.read_cellprofiler_sqlite(SQLITE / database), mt.io.read_cellprofiler_csv(EXPORTS / "beginner")
    )


def test_a_single_object_table_with_calculate_math_reads_like_the_csv_one():
    """Translocation ships ExportToDatabase with one Per_Object table."""
    _assert_same_tables(
        mt.io.read_cellprofiler_sqlite(SQLITE / "translocation_db.db"),
        mt.io.read_cellprofiler_csv(EXPORTS / "translocation"),
    )


def test_every_export_of_a_run_gives_the_same_obs_with_file_locations_in_the_image_table():
    """The tab export copied file names into obs as Cells_FileName_*, LoadData's as Metadata_Image_FileName_*."""
    beginner = [
        EXPORTS / "beginner",
        EXPORTS / "beginner_nulltab",
        SQLITE / "beginner_db_view.db",
        SQLITE / "beginner_db_single.db",
    ]
    profiles = [mt.io.read_cellprofiler(path) for path in beginner]
    profiles.append(
        mt.io.read_cellprofiler(
            EXPORTS / "beginner_combined", relations={"NucleoliChildObjects": {"Nucleoli": "carrier"}}
        )
    )
    expected = list(profiles[0].obs.columns)
    for adata in profiles:
        assert list(adata.obs.columns) == expected
        assert "FileName_OrigDNA" in adata.uns["mantispy"]["image_table"]
    assert not [c for c in expected if "FileName" in c or "PathName" in c]
    assert not {"Metadata_FileLocation", "Metadata_Frame", "Metadata_Series", "Metadata_ChannelNumber"} & set(expected)

    advanced = mt.io.read_cellprofiler(EXPORTS / "advanced")
    assert list(advanced.obs.columns) == list(mt.io.read_cellprofiler(SQLITE / "advanced_db.db").obs.columns)
    # LoadData read an earlier run's Image_Metadata_BROAD_ID back as Metadata_Image_Metadata_BROAD_ID.
    assert {"Metadata_BROAD_ID", "Metadata_Plate", "Metadata_Well", "Metadata_Site"} <= set(advanced.obs.columns)
    assert not [c for c in advanced.obs.columns if "FileName" in c or "PathName" in c]


def test_the_profile_leaves_cellprofilers_bookkeeping_in_the_per_object_tables():
    """Translocation measures nothing on its cells, whose links, counts and Z centroid filled the profile's obs."""
    bookkeeping = ["Cells_Children_Cytoplasm_Count", "Cells_Number_Object_Number", "Cells_Location_Center_Z"]
    cells = mt.io.read_cellprofiler_csv(EXPORTS / "translocation")["Cells"]
    assert set(bookkeeping) <= set(cells.obs.columns)
    adata = mt.io.read_cellprofiler(EXPORTS / "translocation")
    assert not set(bookkeeping) & set(adata.obs.columns)
    assert not [c for c in adata.obs.columns if c.startswith("Cells_Location_")]
    identity = ["Metadata_ImageID", "Metadata_ObjectNumber", "Metadata_ImageNumber", "Metadata_Plate", "Metadata_Well"]
    assert set(identity + ["Metadata_NucleiObjectNumber", "Metadata_Center_X", "Metadata_Dose"]) <= set(adata.obs)
    assert validate(adata).ok, validate(adata).errors


def test_column_names_exportodatabase_shortened_are_restored():
    """BBBC022 as shipped writes no table prefix and shortens names such as ..._FirstClosestObjectNumbr_Expndd."""
    with sqlite3.connect(SQLITE / "advanced_db.db") as connection:
        columns = [row[1] for row in connection.execute("PRAGMA table_info(Per_Cells)")]
    assert any(len(column) == 64 for column in columns)
    database = mt.io.read_cellprofiler_sqlite(SQLITE / "advanced_db.db")
    spreadsheet = mt.io.read_cellprofiler_csv(EXPORTS / "advanced")
    for name, table in spreadsheet.items():
        assert list(database[name].var_names) == list(table.var_names), name
        np.testing.assert_allclose(database[name].X, table.X, rtol=1e-12)
    assert set(database["Nuclei"].obs["Metadata_ImportedImageNumber"]) == set(
        spreadsheet["Nuclei"].obs["Metadata_ImportedImageNumber"]
    )


@pytest.mark.parametrize("source", [EXPORTS / "qc", SQLITE / "qc_db.db"], ids=["csv", "sqlite"])
def test_an_image_only_export_gives_one_row_per_image(tmp_path, source):
    """A QC pipeline identifies no objects; the read raised for want of a Cells table."""
    adata = mt.io.read_cellprofiler(source)
    assert adata.n_obs == 3
    assert adata.uns["mantispy"]["resolution"] == "aggregate"
    assert list(adata.uns["mantispy"]["grouped_by"]) == ["Metadata_ImageID"]
    assert list(adata.obs_names) == list(adata.obs["Metadata_ImageID"].astype(str))
    assert set(adata.var["feature_group"]) == {"ImageQuality"}
    mt.io.write(adata, tmp_path / "qc.h5ad")
    assert mt.io.read(tmp_path / "qc.h5ad").n_obs == 3
    # Asked for cells, the read returned the images.
    with pytest.raises(ValueError, match="no 'Cells' table.*image measurements only"):
        mt.io.read_cellprofiler(source, root="Cells")


def test_an_export_of_image_metadata_only_reads_as_a_table_without_features(tmp_path, caplog):
    """Input-module pipelines measure nothing; their export is a list of images and their metadata."""
    with caplog.at_level(logging.WARNING, logger="scverse.mantispy"):
        adata = mt.io.read_cellprofiler(EXPORTS / "im_2d_ex1")
    assert adata.n_vars == 0
    assert validate(adata).ok, validate(adata).errors
    assert "holds image metadata and no measurement" in caplog.text
    mt.io.write(adata, tmp_path / "images.h5ad")
    assert list(mt.io.read(tmp_path / "images.h5ad").obs_names) == list(adata.obs_names)


def test_a_profile_of_locations_only_warns_and_names_the_per_object_reader(tmp_path, caplog):
    """The bonus tutorials segment with ilastik or Cellpose and measure nothing; the read returned 848 x 0 silently."""
    directory = tmp_path / "locations"
    shutil.copytree(EXPORTS / "translocation", directory)
    for name in ("Cytoplasm", "Nuclei"):
        table = pd.read_csv(directory / f"MyExpt_{name}.csv")
        kept = [
            c for c in table.columns if c in ("ImageNumber", "ObjectNumber") or c.startswith(("Location_", "Parent_"))
        ]
        table[kept].to_csv(directory / f"MyExpt_{name}.csv", index=False)
    with caplog.at_level(logging.WARNING, logger="scverse.mantispy"):
        adata = mt.io.read_cellprofiler(directory)
    assert adata.n_vars == 0
    assert "the Cells profile holds no feature" in caplog.text
    assert "mt.io.read_cellprofiler_csv returns every object" in caplog.text


def test_an_identity_column_left_empty_is_left_out(tmp_path):
    """The Metadata module writes Metadata_Well even when it extracted nothing, and no image id can be built from that."""
    directory = tmp_path / "qc"
    shutil.copytree(EXPORTS / "qc", directory)
    image = pd.read_csv(directory / "MyExpt_Image.csv").assign(Metadata_Well=np.nan)
    image.to_csv(directory / "MyExpt_Image.csv", index=False)
    assert "Metadata_Well" not in mt.io.read_cellprofiler(directory).obs
    # A copy in an object table was kept, all missing.
    directory = tmp_path / "translocation"
    shutil.copytree(EXPORTS / "translocation", directory)
    for name in ("Image", "Nuclei"):
        path = directory / f"MyExpt_{name}.csv"
        pd.read_csv(path).assign(Metadata_Well=np.nan).to_csv(path, index=False)
    assert "Metadata_Well" not in mt.io.read_cellprofiler(directory, root="Nuclei").obs


def test_a_repeated_header_with_different_values_is_refused(tmp_path):
    """Adding image metadata to the object tables writes Metadata_Well twice; the copies must agree to keep one."""
    directory = tmp_path / "nulltab"
    shutil.copytree(EXPORTS / "beginner_nulltab", directory)
    path = directory / "Run1_Cells.txt"
    lines = path.read_text().splitlines()
    second = [i for i, name in enumerate(lines[0].split("\t")) if name == "Metadata_Well"][1]
    row = lines[1].split("\t")
    row[second] = "Z99"
    lines[1] = "\t".join(row)
    path.write_text("\n".join(lines) + "\n")
    with pytest.raises(ValueError, match="'Metadata_Well' holding different values"):
        mt.io.read_cellprofiler_csv(directory)


def test_an_imported_image_number_does_not_replace_cellprofilers(caplog):
    """The BBBC022 metadata file has an ImageNumber column, read as Metadata_ImageNumber beside CellProfiler's own."""
    with caplog.at_level(logging.INFO, logger="scverse.mantispy"):
        adata = mt.io.read_cellprofiler(EXPORTS / "advanced")
    assert caplog.text.count("Metadata_ImportedImageNumber") == 1
    image = pd.read_csv(EXPORTS / "advanced" / "MyExpt_Image.csv")
    assert set(adata.obs["Metadata_ImageNumber"]) == set(image["ImageNumber"])
    assert set(adata.obs["Metadata_ImportedImageNumber"]) == set(image["Metadata_ImageNumber"])


def test_calculate_math_features_keep_their_object():
    row = mt.io.read_cellprofiler_csv(EXPORTS / "translocation")["Cytoplasm"].var.loc["Cytoplasm_Math_IntensityRatio"]
    assert (row["object"], row["feature_group"], row["feature_kind"]) == ("Cytoplasm", "Math", "measurement")


def test_periscope_keeps_measured_foci_as_tables_and_leaves_out_the_copies_that_carry_links():
    """Foci and BarcodeFoci carry barcode calls and intensities; the Resize copies and the pre-mask foci carry links only."""
    tables = mt.io.read_cellprofiler_csv(EXPORTS / "periscope_site21")
    assert sorted(tables) == ["BarcodeFoci", "Cells", "Cytoplasm", "Foci", "Foci_NonCellEdge", "Nuclei"]
    assert tables["BarcodeFoci"].uns["mantispy"]["links"] == {"Cells": "aggregate", "Foci": "subset"}
    assert tables["Foci"].uns["mantispy"]["links"] == {"Foci_PreMask": "carrier"}
    foci = tables["Foci"]
    assert foci.n_vars > 0
    assert "Foci_Barcode_MatchedTo_Score" in foci.obs
    assert not [name for name in foci.var_names if "Barcode_" in name]


def test_a_rowless_well_is_kept_and_round_trips(tmp_path, caplog):
    """PERISCOPE names its well Well1; the read raised on it, and a plate position must not be invented."""
    with caplog.at_level(logging.WARNING, logger="scverse.mantispy"):
        adata = mt.io.read_cellprofiler(EXPORTS / "periscope_site21")
    assert "Well1" not in caplog.text
    assert set(adata.obs["Metadata_Well"]) == {"Well1"}
    assert not {"Metadata_Row", "Metadata_Col"} & set(adata.obs.columns)
    report = validate(adata)
    assert report.ok, report.errors
    mt.io.write(adata, tmp_path / "periscope.h5ad")
    assert set(mt.io.read(tmp_path / "periscope.h5ad").obs["Metadata_Well"]) == {"Well1"}


def test_a_platemap_joins_a_rowless_well():
    platemap = pd.DataFrame({"Metadata_Well": ["Well1"], "Metadata_Perturbation": ["library"]})
    adata = mt.io.read_cellprofiler(EXPORTS / "periscope_site21", platemap=platemap)
    assert set(adata.obs["Metadata_Perturbation"]) == {"library"}


def test_a_channel_measured_only_by_colocalization_is_read_whole():
    """PERISCOPE correlates Cycle01_DAPI with each stain but measures no intensity in it, so no MeanIntensity column names it."""
    adata = mt.io.read_cellprofiler(EXPORTS / "periscope_site21")
    var = adata.var.loc["Cells_Correlation_K_Cycle01_DAPI_ConA"]
    assert (var["feature"], var["channel"]) == ("K", "Cycle01_DAPI|ConA")


def test_the_file_names_of_uncorrected_images_are_not_channels(tmp_path, make_cellprofiler_dir):
    """A pipeline loads OrigDNA and measures the corrected image as DNA; only the measured name is a channel."""
    directory = make_cellprofiler_dir(tmp_path / "corrected", channels=["DNA"])
    image = pd.read_csv(directory / "Image.csv")
    image = image.assign(FileName_OrigDNA="a.tif", FileName_IllumDNA="b.npy", FileName_CellOutlines="c.png")
    image.to_csv(directory / "Image.csv", index=False)
    channels = mt.io.read_cellprofiler(directory).var["channel"]
    assert set(channels.dropna()) == {"DNA"}


def test_an_image_only_export_names_the_channels_its_features_carry():
    """The quality features name the raw images (OrigER); the channels were read with Orig stripped, so no feature had one."""
    image = mt.io.read_cellprofiler_csv(EXPORTS / "qc")["Image"]
    assert image.var.loc["Image_ImageQuality_FocusScore_OrigER", "channel"] == "OrigER"
    assert image.var["channel"].notna().any()
    sentinel = image.X[0, 0]
    assert np.isnan(mt.io.read_cellprofiler(EXPORTS / "qc", sentinels=sentinel).X[0, 0])


def test_the_per_object_tables_keep_what_is_not_a_feature_in_obs():
    """Child counts, object numbers and RelateObjects' distances were dropped, so a nucleolus' distance to its nucleus had to be read from the CSV."""
    tables = mt.io.read_cellprofiler_csv(EXPORTS / "beginner")
    nuclei = {"Nuclei_Children_Nucleoli_Count", "Nuclei_Number_Object_Number", "Nuclei_Location_Center_Z"}
    assert nuclei <= set(tables["Nuclei"].obs)
    raw = pd.read_csv(EXPORTS / "beginner" / "MyExpt_Nucleoli.csv")
    distance = tables["Nucleoli"].obs["Nucleoli_Distance_Centroid_Nuclei"]
    np.testing.assert_allclose(distance.to_numpy(), raw["Distance_Centroid_Nuclei"].to_numpy())
    profile = mt.io.read_cellprofiler(EXPORTS / "beginner", func="mean").obs
    assert not [c for c in profile if c.startswith(("Cells_", "Cytoplasm_", "Nuclei_", "Nucleoli_"))]


def test_files_name_tables_inside_the_export(tmp_path, monkeypatch):
    """files= was resolved against the working directory, and a file it did not find was skipped without a word."""
    directory = tmp_path / "beginner"
    shutil.copytree(EXPORTS / "beginner", directory)
    (directory / "MyExpt_Nucleoli.csv").rename(directory / "spots.csv")
    monkeypatch.chdir(tmp_path)
    assert "Nucleoli" in mt.io.read_cellprofiler_csv(directory, files={"Nucleoli": "spots.csv"})
    with pytest.raises(FileNotFoundError, match="spot.csv"):
        mt.io.read_cellprofiler_csv(directory, files={"Nucleoli": "spot.csv"})
    with pytest.raises(ValueError, match="SQLite database"):
        mt.io.read_cellprofiler(SQLITE / "qc_db.db", files={"Nucleoli": "spots.csv"})


def test_a_spreadsheet_saved_with_a_byte_order_mark_reads(tmp_path):
    """Excel's CSV UTF-8 starts the file with a byte-order mark, which hid ImageNumber."""
    directory = tmp_path / "bom"
    shutil.copytree(EXPORTS / "translocation", directory)
    for path in directory.glob("*.csv"):
        path.write_bytes(b"\xef\xbb\xbf" + path.read_bytes())
    expected = mt.io.read_cellprofiler(EXPORTS / "translocation", root="Nuclei")
    np.testing.assert_array_equal(mt.io.read_cellprofiler(directory, root="Nuclei").X, expected.X)


def test_an_sqlite_export_reads_null_and_comma_metadata_from_any_path(tmp_path):
    """Text metadata was re-read as CSV, where a NULL shortened the column and '0,5' became 5; a '#' in the path cut the URI short."""
    database = tmp_path / "run#1" / "translocation.db"
    database.parent.mkdir()
    shutil.copy(SQLITE / "translocation_db.db", database)
    connection = sqlite3.connect(database)
    with connection:
        connection.execute("UPDATE Per_Image SET Image_Metadata_PosNegCtrls = NULL WHERE ImageNumber = 1")
        connection.execute("UPDATE Per_Image SET Image_Metadata_Plate = '0,5'")
    connection.close()
    obs = mt.io.read_cellprofiler(database, root="Nuclei").obs.groupby("Metadata_ImageNumber").first()
    assert pd.isna(obs.loc[1, "Metadata_PosNegCtrls"])
    assert obs.loc[2, "Metadata_PosNegCtrls"] == 1
    assert set(obs["Metadata_Plate"].astype(str)) == {"0,5"}
    assert [path.name for path in tmp_path.iterdir()] == ["run#1"]


def test_a_directory_is_read_by_its_one_exporttodatabase_database(tmp_path):
    """A Thumbs.db beside the database made the directory no export, and two databases failed on a tuple unpack."""
    shutil.copy(SQLITE / "qc_db.db", tmp_path / "qc.db")
    (tmp_path / "Thumbs.db").write_bytes(b"\xd0\xcf\x11\xe0")
    assert mt.io.read_cellprofiler(tmp_path).n_obs == 3
    shutil.copy(SQLITE / "translocation_db.db", tmp_path / "other.db")
    with pytest.raises(FileNotFoundError, match="2 ExportToDatabase databases"):
        mt.io.read_cellprofiler_sqlite(tmp_path)


# --- rolling children into their root ----------------------------------------


@pytest.fixture(scope="module")
def beginner():
    return mt.io.read_cellprofiler_csv(EXPORTS / "beginner")


def test_rolled_statistics_match_pandas(beginner):
    nucleoli = pd.read_csv(EXPORTS / "beginner" / "MyExpt_Nucleoli.csv")
    cells = pd.read_csv(EXPORTS / "beginner" / "MyExpt_Cells.csv")
    adata = mt.tl.aggregate_objects(beginner, root="Cells")

    # Cells reach nucleoli through their nucleus.
    keys = pd.MultiIndex.from_arrays([cells["ImageNumber"], cells["Parent_Nuclei"]])
    grouped = nucleoli.groupby(["ImageNumber", "Parent_Nuclei"])["AreaShape_Area"]
    expected = {
        "count": grouped.size().reindex(keys, fill_value=0),
        "mean": grouped.mean().reindex(keys),
        "median": grouped.median().reindex(keys),
        "std": grouped.std(ddof=1).reindex(keys),
    }
    count = adata[:, "Nucleoli_count"].X.ravel()
    np.testing.assert_array_equal(count, expected["count"].to_numpy())
    for stat in ("mean", "median", "std"):
        np.testing.assert_allclose(adata[:, f"Nucleoli_AreaShape_Area_{stat}"].X.ravel(), expected[stat].to_numpy())
    row = adata.var.loc["Nucleoli_AreaShape_Area_mean"]
    assert (row["object"], row["feature"], row["aggregation"], row["parent"]) == ("Nucleoli", "Area", "mean", "Cells")
    assert adata.var.loc["Nucleoli_count", "feature_kind"] == "derived"
    assert validate(adata).ok, validate(adata).errors


def test_rolled_means_match_cellprofilers_own(beginner):
    """RelateObjects writes Nuclei_Mean_Nucleoli_<column>; the roll-up replaces it with the same numbers."""
    adata = mt.tl.aggregate_objects(beginner, root="Nuclei", func="mean")
    nuclei = pd.read_csv(EXPORTS / "beginner" / "MyExpt_Nuclei.csv").set_index(["ImageNumber", "ObjectNumber"])
    rows = pd.MultiIndex.from_arrays([adata.obs["Metadata_ImageNumber"], adata.obs["Metadata_ObjectNumber"]])
    for column in ("AreaShape_Area", "Intensity_MeanIntensity_OrigDNA"):
        mine = adata[:, f"Nucleoli_{column}_mean"].X.ravel()
        theirs = nuclei.loc[rows, f"Mean_Nucleoli_{column}"].to_numpy()
        both = ~np.isnan(theirs)
        np.testing.assert_allclose(mine[both], theirs[both], rtol=1e-10)
    assert not [name for name in adata.var_names if name.startswith("Nuclei_Mean_Nucleoli_")]


def test_a_root_without_children_has_count_zero_and_nan_statistics(beginner):
    tables = dict(beginner)
    nucleoli = tables["Nucleoli"]
    tables["Nucleoli"] = nucleoli[nucleoli.obs["Metadata_NucleiObjectNumber"] != 1].copy()
    adata = mt.tl.aggregate_objects(tables, root="Nuclei", func=("count", "mean", "std"))
    first = (adata.obs["Metadata_ObjectNumber"] == 1).to_numpy()
    assert (adata[first, "Nucleoli_count"].X == 0).all()
    assert np.isnan(adata[first, "Nucleoli_AreaShape_Area_mean"].X).all()
    single = adata[:, "Nucleoli_count"].X.ravel() == 1
    assert np.isnan(adata[single, "Nucleoli_AreaShape_Area_std"].X).all()


def test_a_missing_value_of_a_child_is_skipped(beginner):
    tables = dict(beginner)
    nucleoli = tables["Nucleoli"].copy()
    column = nucleoli.var_names.get_loc("Nucleoli_AreaShape_Area")
    nucleoli.X[0, column] = np.nan
    tables["Nucleoli"] = nucleoli
    adata = mt.tl.aggregate_objects(tables, root="Nuclei", func=("count", "mean"))

    obs = nucleoli.obs
    parent = (obs["Metadata_ImageID"].iloc[0], obs["Metadata_NucleiObjectNumber"].iloc[0])
    siblings = ((obs["Metadata_ImageID"] == parent[0]) & (obs["Metadata_NucleiObjectNumber"] == parent[1])).to_numpy()
    row = ((adata.obs["Metadata_ImageID"] == parent[0]) & (adata.obs["Metadata_ObjectNumber"] == parent[1])).to_numpy()
    assert siblings.sum() > 1
    assert adata[row, "Nucleoli_count"].X.item() == siblings.sum()
    np.testing.assert_allclose(
        adata[row, "Nucleoli_AreaShape_Area_mean"].X.item(), np.nanmean(nucleoli.X[siblings, column])
    )


def test_children_are_rolled_in_by_default():
    adata = mt.io.read_cellprofiler(EXPORTS / "beginner")
    assert "Nucleoli_count" in adata.var_names
    assert any(name.startswith("Nucleoli_") and name.endswith("_mean") for name in adata.var_names)


def test_without_aggregate_children_are_named_in_one_line(caplog):
    with caplog.at_level(logging.WARNING, logger="scverse.mantispy"):
        adata = mt.io.read_cellprofiler(EXPORTS / "beginner", func=None)
    assert (
        "['Nucleoli'], of which one Cells can have several; pass func= (for example func=('count', 'mean'))"
        in caplog.text
    )
    assert not [name for name in adata.var_names if name.startswith("Nucleoli_")]
    assert "aggregation" not in adata.var


def test_children_linking_to_no_root_are_counted_in_one_warning(caplog):
    """PERISCOPE: a sixth of the foci lie outside cells; three info lines per site were invisible at the default level."""
    with caplog.at_level(logging.WARNING, logger="scverse.mantispy"):
        mt.io.read_cellprofiler(EXPORTS / "periscope_site21", func="count")
    lines = [record.getMessage() for record in caplog.records if "link to no Cells" in record.getMessage()]
    assert lines == ["left out 3 of 9 Foci object(s), which link to no Cells; the per-object readers keep every row."]


def test_aggregated_areas_are_not_scored_as_cell_areas_and_names_keep_the_statistic(beginner, caplog):
    adata = mt.tl.aggregate_objects(beginner, root="Cells", func="mean")
    with caplog.at_level(logging.INFO, logger="scverse.mantispy"):
        mt.pp.calculate_qc_metrics(adata[:, ["Nucleoli_AreaShape_Area_mean"]].copy(), qc_metrics=["area_outlier"])
    assert "no area feature" in caplog.text
    renamed = mt.pp.standardize_feature_names(
        adata[:, ["Cells_AreaShape_Area", "Nucleoli_AreaShape_Area_mean"]], copy=True
    )
    assert list(renamed.var_names) == ["Cells_AreaShape_Area", "Nucleoli_AreaShape_Area_mean"]
    counted = mt.tl.aggregate_objects(beginner, root="Cells", func="count")
    renamed = mt.pp.standardize_feature_names(counted[:, ["Nucleoli_count"]], copy=True)
    assert list(renamed.var_names) == ["Nucleoli_Count_count"]


@pytest.fixture(scope="module")
def periscope():
    return mt.io.read_cellprofiler_csv(EXPORTS / "periscope_site21")


def test_barcode_calls_roll_up_to_the_call_every_focus_agrees_on(periscope):
    """A cell's barcode is the call all its foci carry; a majority vote called a cell whose foci disagree."""
    foci = pd.read_csv(EXPORTS / "periscope_site21" / "Foci.csv")
    linked = pd.read_csv(EXPORTS / "periscope_site21" / "BarcodeFoci.csv").merge(
        foci, left_on="Parent_Foci", right_on="ObjectNumber", suffixes=("", "_focus")
    )
    linked = linked[linked["Parent_Cells"] > 0]
    adata = mt.tl.aggregate_objects(periscope, root="Cells", func="count", score="Foci_Barcode_MatchedTo_Score")

    obs = adata.obs.set_index("Metadata_ObjectNumber")
    calls = linked.groupby("Parent_Cells")["Barcode_MatchedTo_GeneCode"]
    expected = calls.agg(lambda values: values.iloc[0] if values.nunique() == 1 else None)
    column = "Foci_Barcode_MatchedTo_GeneCode"
    assert obs.loc[expected.index, f"{column}_call"].to_dict() == expected.to_dict()
    assert expected.isna().any() and expected.notna().any()
    assert obs[f"{column}_call_score"].dropna().between(0, 1).all()
    assert obs["Foci_Barcode_MatchedTo_ID_call"].dropna().str.isdigit().all()
    assert not [c for c in obs.columns if c.endswith(("_majority", "_fraction", "_n_distinct", "_tie"))]
    assert not [name for name in adata.var_names if "_Barcode_" in name]


def test_foci_that_disagree_give_no_call(periscope):
    tables = dict(periscope)
    foci = tables["Foci"].copy()
    column = "Foci_Barcode_MatchedTo_GeneCode"
    first = (foci.obs["Metadata_ObjectNumber"] == 1).to_numpy()
    foci.obs[column] = foci.obs[column].astype(str).where(~first, "ZZZ")
    tables["Foci"] = foci
    obs = mt.tl.aggregate_objects(tables, root="Cells", func="count").obs.set_index("Metadata_ObjectNumber")
    # Cell 3 now holds one focus each of ZZZ, MYO1F and ATP2A1, which a majority vote called ATP2A1.
    assert pd.isna(obs.loc[3, f"{column}_call"])


def test_a_cell_without_foci_has_no_call_and_round_trips(periscope, tmp_path):
    adata = mt.tl.aggregate_objects(periscope, root="Cells", func="count", score="Foci_Barcode_MatchedTo_Score")
    column = "Foci_Barcode_MatchedTo_Barcode"
    mt.io.write(adata, tmp_path / "cells.h5ad")
    obs = mt.io.read(tmp_path / "cells.h5ad").obs.set_index("Metadata_ObjectNumber")
    assert pd.isna(obs.loc[1, f"{column}_call"])
    assert np.isnan(obs.loc[1, f"{column}_call_score"])
    assert obs[f"{column}_call_score"].dtype == "float64"


def test_the_reader_passes_score_to_the_roll_up(periscope):
    """The barcode score of the winning call could only be had by reading the tables and rolling them up by hand."""
    score = "Foci_Barcode_MatchedTo_Score"
    adata = mt.io.read_cellprofiler(EXPORTS / "periscope_site21", func="count", score=score)
    expected = mt.tl.aggregate_objects(periscope, root="Cells", func="count", score=score)
    column = "Foci_Barcode_MatchedTo_GeneCode_call_score"
    np.testing.assert_array_equal(adata.obs[column].to_numpy(), expected.obs[column].to_numpy())
    assert adata.uns["mantispy"]["params"]["read_cellprofiler"]["score"] == score
    with pytest.raises(ValueError, match="pass func= as well"):
        mt.io.read_cellprofiler(EXPORTS / "periscope_site21", func=None, score=score)


def test_a_score_that_is_no_childs_column_is_refused(periscope):
    with pytest.raises(KeyError, match="'Barcode_MatchedTo_Score' is not a column"):
        mt.tl.aggregate_objects(periscope, root="Cells", func="count", score="Barcode_MatchedTo_Score")


# --- several exports -----------------------------------------------------------


def _site(tmp_path, name, *, site, children=True, source="beginner"):
    """A copy of an export as another site, optionally without nucleoli."""
    directory = tmp_path / name
    shutil.copytree(EXPORTS / source, directory)
    path = directory / "MyExpt_Image.csv"
    image = pd.read_csv(path)
    if site is None:
        image = image.drop(columns=["Metadata_Plate", "Metadata_Well", "Metadata_Site"])
    else:
        image["Metadata_Site"] = site
    if not children:
        image["Count_Nucleoli"] = 0
    image.to_csv(path, index=False)
    if not children:
        for table in ("MyExpt_Nucleoli.csv", "MyExpt_NucleoliChildObjects.csv"):
            pd.read_csv(directory / table).iloc[:0].to_csv(directory / table, index=False)
    return directory


def test_several_exports_stack_and_a_site_without_children_counts_zero(tmp_path):
    sites = [_site(tmp_path, "s1", site=1), _site(tmp_path, "s2", site=2, children=False)]
    adata = mt.io.read_cellprofiler(sites, func=("count", "mean"))
    one = mt.io.read_cellprofiler(sites[0], func=("count", "mean"))

    second = adata.obs_names.str.startswith("s2:")
    assert second.sum() == one.n_obs == (~second).sum()
    assert not adata.obs_names.has_duplicates
    assert (adata[second, "Nucleoli_count"].X == 0).all()
    assert np.isnan(adata[second, "Nucleoli_AreaShape_Area_mean"].X).all()
    np.testing.assert_array_equal(adata[~second].X, one[:, adata.var_names].X)
    assert not [name for name in adata.var_names if "_Mean_Nucleoli_" in name]
    assert len(adata.uns["mantispy"]["image_table"]) == 2 * len(one.uns["mantispy"]["image_table"])
    assert validate(adata).ok, validate(adata).errors


@pytest.mark.parametrize("truncated", [False, True], ids=["no file", "header only"])
def test_a_site_whose_counted_children_have_no_table_is_missing_not_zero(tmp_path, caplog, truncated):
    """The image table counts nucleoli the export does not hold, so 0 nucleoli would be made up."""
    sites = [_site(tmp_path, "s1", site=1), _site(tmp_path, "s2", site=2)]
    for table in ("MyExpt_Nucleoli.csv", "MyExpt_NucleoliChildObjects.csv"):
        if truncated:
            pd.read_csv(sites[1] / table).iloc[:0].to_csv(sites[1] / table, index=False)
        else:
            (sites[1] / table).unlink()
    with caplog.at_level(logging.WARNING, logger="scverse.mantispy"):
        adata = mt.io.read_cellprofiler(sites, func=("count", "mean"))

    second = adata.obs_names.str.startswith("s2:")
    assert np.isnan(adata[second, "Nucleoli_count"].X).all()
    assert not np.isnan(adata[~second, "Nucleoli_count"].X).any()
    assert sum(r.getMessage().startswith("s2: The image table counts Nucleoli ") for r in caplog.records) == 1
    with pytest.raises(ValueError, match=r"s2: The image table counts Nucleoli "):
        mt.io.read_cellprofiler(sites, func=("count", "mean"), strict=True)


@pytest.mark.parametrize("stream", [False, True], ids=["eager", "out"])
def test_barcode_calls_of_a_site_without_its_foci_table_are_missing(tmp_path, stream):
    """The number of distinct barcodes is an integer, so it cannot hold NaN and was filled with 0."""
    sites = []
    for site in (21, 22):
        sites.append(tmp_path / f"s{site}")
        shutil.copytree(EXPORTS / "periscope_site21", sites[-1])
        image = pd.read_csv(sites[-1] / "Image.csv").assign(Metadata_Site=site)
        image.to_csv(sites[-1] / "Image.csv", index=False)
    (sites[1] / "Foci.csv").unlink()
    out = {"out": tmp_path / "cells.h5ad"} if stream else {}
    adata = mt.io.read_cellprofiler(sites, func="count", **out)

    column = "Foci_Barcode_MatchedTo_Barcode_call"
    second = adata.obs_names.str.startswith("s22:")
    assert adata.obs.loc[second, column].isna().all()
    assert adata.obs.loc[~second, column].notna().any()
    X = np.asarray(adata[:, "Foci_count"].X.compute() if stream else adata[:, "Foci_count"].X).ravel()
    assert np.isnan(X[second]).all() and not np.isnan(X[~second]).any()


def test_several_exports_warn_once_for_the_read_and_name_the_possible_roots(tmp_path, caplog):
    """PERISCOPE reads 86 sites at once; each logged its own lines about the foci it left out."""
    sites = [_site(tmp_path, "s1", site=1), _site(tmp_path, "s2", site=2)]
    with caplog.at_level(logging.WARNING, logger="scverse.mantispy"):
        mt.io.read_cellprofiler(sites, func=None)
    assert [record.getMessage() for record in caplog.records] == [
        "the rows of Cells in 4 of 4, Cytoplasm in 4 of 4, Nuclei in 4 of 4, Nucleoli in 4 of 4, NucleoliChildObjects "
        "in 4 of 4 image(s) differ from the image table's Count_ columns, as in an export that was cut or did not "
        "finish.",
        "left out ['Nucleoli'], of which one Cells can have several; pass func= (for example "
        "func=('count', 'mean')) to roll them into it",
    ]
    with pytest.raises(ValueError, match=r"no 'Nope' table in any of the 2 exports; pass root= one of \['Cells'"):
        mt.io.read_cellprofiler(sites, root="Nope")


def test_a_list_of_image_only_exports_read_with_root_raises():
    assert mt.io.read_cellprofiler([EXPORTS / "qc"]).n_obs == 3
    with pytest.raises(
        ValueError, match="no 'Cells' table in any of the 1 exports, of which 1 hold image measurements"
    ):
        mt.io.read_cellprofiler([EXPORTS / "qc"], root="Cells")


def test_several_exports_stream_through_a_file_and_read_back_lazily(tmp_path):
    sites = [_site(tmp_path, "s1", site=1), _site(tmp_path, "s2", site=2, children=False)]
    eager = mt.io.read_cellprofiler(sites, func=("count", "mean"))
    lazy = mt.io.read_cellprofiler(sites, func=("count", "mean"), out=tmp_path / "cells.h5ad")

    assert type(lazy.X).__module__.startswith("dask")
    assert list(lazy.var_names) == list(eager.var_names)
    assert list(lazy.obs_names) == list(eager.obs_names)
    np.testing.assert_array_equal(np.asarray(lazy.X.compute()), eager.X)
    pd.testing.assert_frame_equal(lazy.uns["mantispy"]["image_table"], eager.uns["mantispy"]["image_table"])
    assert list(lazy.uns["mantispy"]["params"]["read_cellprofiler"]["path"]) == [str(site) for site in sites]
    assert not [path.name for path in tmp_path.iterdir() if path.name.startswith(".cells.h5ad")]


def test_streaming_needs_dask(tmp_path, monkeypatch):
    import importlib.util

    find_spec = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *args: None if name == "dask" else find_spec(name))
    with pytest.raises(ImportError, match=r"mantispy\[lazy\]"):
        mt.io.read_cellprofiler([EXPORTS / "beginner"], out=tmp_path / "cells.h5ad")


def test_an_image_only_export_adds_images_and_a_non_export_is_named(tmp_path):
    other = tmp_path / "heatmap"
    other.mkdir()
    (other / "heatmap.png").write_bytes(b"")
    sites = [_site(tmp_path, "s1", site=1), EXPORTS / "qc", other]
    with pytest.raises(FileNotFoundError, match=r"1 of 3 paths are not CellProfiler exports: \[.*heatmap'\]"):
        mt.io.read_cellprofiler(sites)
    adata = mt.io.read_cellprofiler(sites, skip_non_exports=True)
    assert adata.n_obs == mt.io.read_cellprofiler(sites[0]).n_obs
    images = adata.uns["mantispy"]["image_table"]
    assert len(images) == len(mt.io.read_cellprofiler(EXPORTS / "qc").obs) + 2
    assert validate(adata).ok, validate(adata).errors


def test_exports_without_site_metadata_get_the_directory_in_the_image_id(tmp_path):
    sites = [_site(tmp_path, "run1", site=None), _site(tmp_path, "run2", site=None)]
    adata = mt.io.read_cellprofiler(sites)
    assert {image_id.split("|")[0] for image_id in adata.obs["Metadata_ImageID"]} == {"run1", "run2"}
    assert validate(adata).ok, validate(adata).errors


def test_two_exports_of_the_same_image_are_refused(tmp_path):
    sites = [_site(tmp_path, "a", site=1), _site(tmp_path, "b", site=1)]
    with pytest.raises(ValueError, match="both hold the image"):
        mt.io.read_cellprofiler(sites)


def test_several_image_only_exports_stream_into_one_table(tmp_path):
    sites = [_site(tmp_path, "q1", site=1, source="qc"), _site(tmp_path, "q2", site=2, source="qc")]
    adata = mt.io.read_cellprofiler(sites, out=tmp_path / "images.h5ad")
    assert (
        adata.n_obs == len(adata.uns["mantispy"]["image_table"]) == 2 * len(pd.read_csv(sites[0] / "MyExpt_Image.csv"))
    )
    assert adata.uns["mantispy"]["resolution"] == "aggregate"


# --- leaving out channels -----------------------------------------------------

SEQUENCING = ["Cycle*", "Barcodes_*", "Masked*", "CellOutlineImage"]


def test_excluded_channels_leave_x_with_every_pair_they_are_in():
    everything = mt.io.read_cellprofiler(EXPORTS / "periscope_site21", func="count")
    adata = mt.io.read_cellprofiler(EXPORTS / "periscope_site21", func="count", exclude_channels=SEQUENCING)

    assert "Cells_Correlation_K_Cycle01_DAPI_ConA" in everything.var_names
    assert "Cells_Correlation_K_Cycle01_DAPI_ConA" not in adata.var_names
    left = {name for value in adata.var["channel"].dropna() for name in value.split("|")}
    assert "ConA" in left and not [
        name for name in left if name.startswith(("Cycle", "Barcodes_", "Masked", "CellOut"))
    ]
    np.testing.assert_array_equal(adata.X, everything[:, adata.var_names].X)
    pd.testing.assert_frame_equal(adata.obs, everything.obs)


def test_a_child_whose_every_feature_is_excluded_keeps_its_count():
    """Every feature of BarcodeFoci is measured in a sequencing image, and a table without features reads as a link carrier."""
    adata = mt.io.read_cellprofiler(EXPORTS / "periscope_site21", func=("count", "mean"), exclude_channels=SEQUENCING)
    assert "BarcodeFoci_count" in adata.var_names
    assert not [name for name in adata.var_names if name.startswith("BarcodeFoci_Intensity_")]


def test_an_excluded_channel_no_feature_has_is_refused():
    with pytest.raises(ValueError, match=r"\['Cylce\*'\]"):
        mt.io.read_cellprofiler(EXPORTS / "periscope_site21", exclude_channels=["ConA", "Cylce*"])


def test_an_excluded_channel_needs_a_feature_in_one_export_only(tmp_path):
    sites = [_site(tmp_path, "s1", site=1), _site(tmp_path, "s2", site=2)]
    path = sites[1] / "MyExpt_Cells.csv"
    cells = pd.read_csv(path)
    channel = mt.io.read_cellprofiler(sites[0]).var["channel"].dropna().iloc[0].split("|")[0]
    for table in sites[1].glob("MyExpt_*.csv"):
        frame = pd.read_csv(table)
        frame[[c for c in frame.columns if f"_{channel}" not in c]].to_csv(table, index=False)
    assert len(pd.read_csv(path).columns) < len(cells.columns)
    adata = mt.io.read_cellprofiler(sites, exclude_channels=[channel])
    assert channel not in {name for value in adata.var["channel"].dropna() for name in value.split("|")}
    with pytest.raises(ValueError, match="Nope"):
        mt.io.read_cellprofiler(sites, exclude_channels=["Nope"])


def test_cellprofilers_own_means_are_left_out_only_where_mean_replaces_them():
    """func='count' or 'median' dropped Nuclei_Mean_Nucleoli_* and put nothing in their place."""

    def means(adata):
        return [name for name in adata.var_names if name.startswith("Nuclei_Mean_Nucleoli_")]

    assert means(mt.io.read_cellprofiler(EXPORTS / "beginner", func="count"))
    assert means(mt.io.read_cellprofiler(EXPORTS / "beginner", func="median"))
    assert not means(mt.io.read_cellprofiler(EXPORTS / "beginner", func=("count", "mean")))


def test_strict_counts_compartments_and_not_what_a_filter_left_out(tmp_path, caplog):
    """Foci_NonCellEdge is a filtered subset of BarcodeFoci, whose other foci strict read as compartment orphans."""
    directory = _with_sliced_counts(shutil.copytree(EXPORTS / "periscope_site21", tmp_path / "site21"))
    with caplog.at_level(logging.WARNING, logger="scverse.mantispy"):
        adata = mt.io.read_cellprofiler(directory, root="Foci_NonCellEdge", strict=True)
    assert adata.n_obs == 3
    assert "BarcodeFoci" not in caplog.text


def test_relations_name_known_kinds(beginner):
    with pytest.raises(ValueError, match="relations= kinds must be among"):
        mt.tl.aggregate_objects(beginner, relations={"Nucleoli": {"Nuclei": "aggregated"}})


def test_a_compartment_shared_by_several_roots_raises(tmp_path, make_cellprofiler_dir):
    """Three cells naming one nucleus all got its features, and the count named duplicate rows, not nuclei."""
    directory = make_cellprofiler_dir(tmp_path / "shared", link_on="primary")
    cells = pd.read_csv(directory / "Cells.csv")
    cells.loc[:2, "Parent_Nuclei"] = 1
    cells.to_csv(directory / "Cells.csv", index=False)
    with pytest.raises(ValueError, match="but 1 Nuclei have more than one Cells"):
        mt.io.read_cellprofiler(directory)


def test_a_carrier_that_was_measured_rolls_up_with_its_object(tmp_path):
    """A measured copy kept as a table lost its link to the object it copies, and with it every link to a root."""
    directory = tmp_path / "beginner"
    shutil.copytree(EXPORTS / "beginner", directory)
    path = directory / "MyExpt_NucleoliChildObjects.csv"
    pd.read_csv(path).assign(AreaShape_Area=1.0).to_csv(path, index=False)
    adata = mt.io.read_cellprofiler(directory, func="count")
    np.testing.assert_array_equal(adata[:, "NucleoliChildObjects_count"].X, adata[:, "Nucleoli_count"].X)


def test_the_objects_a_filter_or_a_border_discard_makes_are_linked(tmp_path):
    """IdentifySecondaryObjects' new primary objects and FilterObjects' relabeled objects were links nothing explained."""
    directory = tmp_path / "beginner"
    shutil.copytree(EXPORTS / "beginner", directory)
    experiment = directory / "MyExpt_Experiment.csv"
    text = experiment.read_text().replace(
        "Discard the associated primary objects?:No", "Discard the associated primary objects?:Yes"
    )
    module = (
        "FilterObjects:[module_num:99|svn_version:'Unknown'|variable_revision_number:9|show_window:False|notes:[]|"
        "batch_state:array([], dtype=uint8)|enabled:True|wants_pause:False]\n"
        "    Select the objects to filter:Nuclei\n    Name the output objects:BigNuclei\n"
        "    Select additional object to relabel:Cells\n    Name the relabeled objects:BigCells\n\n"
    )
    experiment.write_text(text.replace("RelateObjects:[module_num:15", module + "RelateObjects:[module_num:15"))
    nuclei = pd.read_csv(directory / "MyExpt_Nuclei.csv")
    cells = pd.read_csv(directory / "MyExpt_Cells.csv")
    locations = ["ImageNumber", "ObjectNumber", "Location_Center_X", "Location_Center_Y", "Number_Object_Number"]
    for name, source, parent in (("FilteredNuclei", nuclei, "Nuclei"), ("BigNuclei", nuclei, "Nuclei")):
        source[locations].assign(**{f"Parent_{parent}": source["ObjectNumber"]}).to_csv(
            directory / f"MyExpt_{name}.csv", index=False
        )
    cells[locations].assign(Parent_Cells=cells["ObjectNumber"]).to_csv(directory / "MyExpt_BigCells.csv", index=False)
    cells.assign(Parent_FilteredNuclei=cells["Parent_Nuclei"]).to_csv(directory / "MyExpt_Cells.csv", index=False)
    image = pd.read_csv(directory / "MyExpt_Image.csv")
    image.assign(
        **{f"Count_{name}": image["Count_Nuclei"] for name in ("FilteredNuclei", "BigNuclei", "BigCells")}
    ).to_csv(directory / "MyExpt_Image.csv", index=False)
    tables = mt.io.read_cellprofiler_csv(directory)
    assert tables["FilteredNuclei"].uns["mantispy"]["links"] == {"Nuclei": "subset"}
    assert tables["Cells"].uns["mantispy"]["links"]["FilteredNuclei"] == "compartment"
    assert tables["BigCells"].uns["mantispy"]["links"] == {"Cells": "subset", "BigNuclei": "compartment"}


def test_an_object_filterobjects_relabels_joins_the_cell_it_was():
    """CellProfiler links LargeCells to nothing, so they were left out; LargeCells k is the cell of LargeNuclei k."""
    adata = mt.io.read_cellprofiler(EXPORTS / "filter_relabel")
    large = adata.obs["Metadata_LargeCellsObjectNumber"]
    # Nucleus 54 failed the filter, so from it on LargeNuclei and LargeCells are numbered one lower.
    assert large.isna().sum() == 1
    assert (large.dropna().to_numpy() < adata.obs.loc[large.notna(), "Metadata_ObjectNumber"].to_numpy()).any()
    area = adata[:, ["Cells_AreaShape_Area", "LargeCells_AreaShape_Area"]].X[large.notna().to_numpy()]
    np.testing.assert_array_equal(area[:, 0], area[:, 1])


@pytest.mark.parametrize("source", ["beginner", "beginner_combined"])
def test_an_export_that_found_no_object_keeps_its_images(tmp_path, source):
    """ExportToSpreadsheet writes header-only object tables for a site without objects, which read as no export at all."""
    directory = tmp_path / source
    shutil.copytree(EXPORTS / source, directory)
    for path in directory.glob("*.csv"):
        if path.name.endswith("Image.csv"):
            image = pd.read_csv(path)
            image[[c for c in image.columns if c.startswith("Count_")]] = 0
            image.to_csv(path, index=False)
        elif not path.name.endswith("Experiment.csv"):
            lines = path.read_text().splitlines(keepends=True)
            path.write_text("".join(lines[: 2 if lines[0].startswith("Image,") else 1]))
    tables = mt.io.read_cellprofiler_csv(directory)
    assert list(tables) == ["Image"]
    assert len(tables["Image"].uns["mantispy"]["image_table"]) == len(
        pd.read_csv(EXPORTS / "beginner" / "MyExpt_Image.csv")
    )


def _periscope_site(tmp_path, site, *, empty=()):
    """A copy of the PERISCOPE site as `site`, with the tables of `empty` cut to their header and counted 0."""
    directory = tmp_path / f"s{site}"
    shutil.copytree(EXPORTS / "periscope_site21", directory)
    image = pd.read_csv(directory / "Image.csv").assign(Metadata_Site=site)
    image.assign(**{f"Count_{name}": 0 for name in empty}).to_csv(directory / "Image.csv", index=False)
    for name in empty:
        pd.read_csv(directory / f"{name}.csv").iloc[:0].to_csv(directory / f"{name}.csv", index=False)
    return directory


def test_a_site_that_found_no_object_adds_its_images(tmp_path):
    """Every pooled screen has such a site, and a list holding one stopped with a bare StopIteration."""
    objects = ["Cells", "Cytoplasm", "Nuclei", "Foci", "Foci_PreMask", "BarcodeFoci", "Foci_NonCellEdge"]
    objects += ["RelateObjects", "Resize_Foci", "ResizeCells", "ResizeNuclei", "ResizeConfluent", "ConfluentRegions"]
    sites = [_periscope_site(tmp_path, 21), _periscope_site(tmp_path, 22, empty=objects)]
    adata = mt.io.read_cellprofiler(sites, func="mean")
    assert adata.n_obs == mt.io.read_cellprofiler(sites[0]).n_obs
    assert set(adata.uns["mantispy"]["image_table"]["Metadata_Site"]) == {21, 22}


def test_a_score_needs_its_column_in_one_export_only(tmp_path):
    """A site whose foci tables are empty has no score column, which stopped the whole read."""
    foci = ["Foci", "Foci_PreMask", "BarcodeFoci", "Foci_NonCellEdge", "RelateObjects", "Resize_Foci"]
    sites = [_periscope_site(tmp_path, 21), _periscope_site(tmp_path, 22, empty=foci)]
    score = "Foci_Barcode_MatchedTo_Score"
    adata = mt.io.read_cellprofiler(sites, func="count", score=score)
    column = adata.obs["Foci_Barcode_MatchedTo_GeneCode_call_score"]
    second = adata.obs_names.str.startswith("s22:")
    assert column[second].isna().all() and column[~second].notna().any()
    assert (adata[second, "Foci_count"].X == 0).all()
    with pytest.raises(KeyError, match="in any export"):
        mt.io.read_cellprofiler(sites, func="count", score="Nope")


def test_metadata_one_export_lacks_is_missing_there_not_made_up(tmp_path):
    """Metadata_Site of an export without it read 0, and a control flag it lacked read True."""
    sites = [_site(tmp_path, "s1", site=1), _site(tmp_path, "s2", site=2)]
    path = sites[0] / "MyExpt_Image.csv"
    pd.read_csv(path).assign(Metadata_IsControl=False).to_csv(path, index=False)
    path = sites[1] / "MyExpt_Image.csv"
    pd.read_csv(path).drop(columns="Metadata_Site").to_csv(path, index=False)
    obs = mt.io.read_cellprofiler(sites).obs
    second = obs.index.str.startswith("s2:")
    assert obs.loc[second, "Metadata_Site"].isna().all()
    assert (obs.loc[~second, "Metadata_Site"] == 1).all()
    assert obs.loc[second, "Metadata_IsControl"].isna().all()
    assert not obs.loc[~second, "Metadata_IsControl"].any()


def test_cellprofilers_own_means_stay_in_a_list_read_without_mean(tmp_path):
    sites = [_site(tmp_path, "s1", site=1), _site(tmp_path, "s2", site=2, children=False)]
    adata = mt.io.read_cellprofiler(sites, func="count")
    assert [name for name in adata.var_names if name.startswith("Nuclei_Mean_Nucleoli_")]


def test_a_list_read_refuses_what_it_cannot_read_before_reading(tmp_path, caplog):
    """A bad out= suffix failed after every export was read, a repeated path was read once, and a wrong root reported a channel."""
    sites = [_site(tmp_path, "s1", site=1), _site(tmp_path, "s2", site=2)]
    with pytest.raises(ValueError, match=r"\.h5ad or \.zarr"):
        mt.io.read_cellprofiler(sites, out=tmp_path / "cells.h5")
    assert sorted(path.name for path in tmp_path.iterdir()) == ["s1", "s2"]
    with pytest.raises(ValueError, match="more than once"):
        mt.io.read_cellprofiler([*sites, sites[0]])
    with pytest.raises(ValueError, match="no 'Spots' table"):
        mt.io.read_cellprofiler(sites, root="Spots", exclude_channels="OrigDNA")
    with pytest.raises(ValueError, match="relative to the export"):
        mt.io.read_cellprofiler(sites, files={"Nucleoli": sites[0] / "MyExpt_Nucleoli.csv"})
    platemap = pd.DataFrame({"Metadata_Well": ["Z99"], "Metadata_Perturbation": ["x"]})
    with caplog.at_level(logging.WARNING, logger="scverse.mantispy"):
        mt.io.read_cellprofiler(sites, platemap=platemap)
    assert caplog.text.count("have no row in the platemap") == 1


def test_exports_of_the_same_name_and_a_stray_database_are_told_apart(tmp_path):
    """Two directories both named analysis shared their observation names; a Thumbs.db made a directory a database."""
    sites = [_site(tmp_path / plate, "analysis", site=site) for plate, site in (("p1", 1), ("p2", 2))]
    (tmp_path / "thumbs").mkdir()
    (tmp_path / "thumbs" / "Thumbs.db").write_bytes(b"\xd0\xcf\x11\xe0")
    adata = mt.io.read_cellprofiler([*sites, tmp_path / "thumbs"], skip_non_exports=True)
    assert {name.split(":")[0] for name in adata.obs_names} == {"p1/analysis", "p2/analysis"}


# --- the link check ----------------------------------------------------------

FIXTURES = [
    "advanced",
    "beginner",
    "beginner_combined",
    "beginner_nulltab",
    "filter_keep_removed",
    "filter_relabel",
    "periscope_site21",
    "qc",
    "translocation",
    *(f"sqlite/{db.name}" for db in sorted(SQLITE.glob("*.db"))),
]


def _codes(report) -> list[tuple[str, str]]:
    return sorted((f.code, f.severity) for f in report.findings)


@pytest.fixture
def reader_findings(monkeypatch):
    """The findings of every export the readers check."""
    found = []
    add = _links.Findings.add

    def record(self, report, *args, **kwargs):
        found.append(report)
        return add(self, report, *args, **kwargs)

    monkeypatch.setattr(_links.Findings, "add", record)
    return found


@pytest.mark.parametrize("source", FIXTURES)
def test_every_fixture_has_no_link_error_and_the_check_finds_what_the_reader_does(source, reader_findings):
    path = EXPORTS / source
    report = mt.io.validate_links(path, root=None)
    assert report.ok, report.errors
    read = mt.io.read_cellprofiler_sqlite if path.suffix == ".db" else mt.io.read_cellprofiler_csv
    reader_findings.clear()
    tables = read(path)
    assert {name: report.graph.links.get(name, {}) for name in tables} == {
        name: table.uns["mantispy"]["links"] for name, table in tables.items()
    }
    assert [_codes(r) for r in reader_findings] == ([_codes(report)] if reader_findings else [])
    if "Cells" in tables:
        expected = _codes(mt.io.validate_links(path))
        reader_findings.clear()
        mt.io.read_cellprofiler(path, func="count")
        assert [_codes(r) for r in reader_findings] == [expected]


def _edit(directory: Path, table: str, edit) -> None:
    path = directory / f"MyExpt_{table}.csv"
    frame = pd.read_csv(path)
    edit(frame)
    frame.to_csv(path, index=False)


def _set(column, row, value):
    def edit(frame):
        frame.loc[row, column] = value

    return edit


_SPLIT = (
    "\nSplitOrMergeObjects:[module_num:99|svn_version:'Unknown'|variable_revision_number:6|show_window:False|"
    "notes:[]|batch_state:array([], dtype=uint8)|enabled:True|wants_pause:False]\n"
    "    Select the input objects:Nuclei\n    Name the new objects:Nucleoli\n"
)


def _split(directory: Path) -> None:
    path = directory / "MyExpt_Experiment.csv"
    frame = pd.read_csv(path)
    frame.loc[frame["Key"] == "Pipeline_Pipeline", "Value"] += _SPLIT
    frame.to_csv(path, index=False)


def _twice(directory: Path) -> None:
    for path in directory.glob("MyExpt_*.csv"):
        if path.name != "MyExpt_Experiment.csv":
            frame = pd.read_csv(path)
            pd.concat([frame, frame]).to_csv(path, index=False)


@pytest.mark.parametrize(
    ("code", "severity", "count", "edit"),
    [
        ("key.duplicate", "error", 2, _twice),
        ("link.unexplained", "warning", 0, lambda d: (d / "MyExpt_Experiment.csv").unlink()),
        ("link.split", "error", 0, _split),
        (
            "link.cycle",
            "error",
            0,
            lambda d: _edit(d, "Nuclei", lambda f: f.insert(2, "Parent_Cells", f["ObjectNumber"])),
        ),
        ("ref.dangling", "error", 1, lambda d: _edit(d, "Nucleoli", _set("Parent_Nuclei", 0, 99))),
        ("ref.orphan", "warning", 1, lambda d: _edit(d, "Nucleoli", _set("Parent_Nuclei", 0, 0))),
        ("ref.count_mismatch", "warning", 2, lambda d: None),
        ("ref.missing_table", "error", 0, lambda d: (d / "MyExpt_Nuclei.csv").unlink()),
        ("ref.missing_table", "warning", 2, lambda d: (d / "MyExpt_Cytoplasm.csv").unlink()),
        ("card.compartment", "error", 1, lambda d: _edit(d, "Cytoplasm", _set("Parent_Cells", 1, 1))),
        ("card.children_count", "warning", 1, lambda d: _edit(d, "Nuclei", _set("Children_Nucleoli_Count", 0, 99))),
        ("path.ambiguous", "error", 2, lambda d: _edit(d, "Cytoplasm", _set("Parent_Nuclei", [0, 1], [2, 1]))),
        (
            "path.unlinked",
            "warning",
            33,
            lambda d: _edit(d, "Nucleoli", lambda f: f.drop(columns="Parent_Nuclei", inplace=True)),
        ),
    ],
)
def test_each_finding_is_found_on_a_cut_export(tmp_path, code, severity, count, edit):
    directory = shutil.copytree(EXPORTS / "beginner", tmp_path / "beginner")
    edit(directory)
    found = [f for f in mt.io.validate_links(directory).findings if f.code == code]
    assert [(f.severity, f.count) for f in found][:1] == [(severity, count)]
    assert found[0].fix


def test_a_missing_table_others_link_to_fails_the_read_and_says_how_to_export_it(tmp_path):
    """Without the nuclei, the profile lost every Nuclei feature without a word."""
    directory = shutil.copytree(EXPORTS / "beginner", tmp_path / "beginner")
    (directory / "MyExpt_Nuclei.csv").unlink()
    report = mt.io.validate_links(directory)
    assert not report.ok
    assert report.errors[0].startswith("The export has no Nuclei table, but Cells link to Nuclei and the image table")
    with pytest.raises(ValueError, match="Select Nuclei in ExportToSpreadsheet"):
        mt.io.read_cellprofiler(directory)


def test_a_dangling_link_is_one_finding_on_the_table_that_lacks_the_object(tmp_path):
    """Its knock-on effects, a disagreeing child count and the orphans, are in its message, not findings of their own."""
    directory = shutil.copytree(EXPORTS / "beginner", tmp_path / "beginner")
    _edit(directory, "Cells", _set("Parent_Nuclei", 2, 999))
    findings = mt.io.validate_links(directory).findings
    assert {f.code for f in findings} - {"ref.count_mismatch"} == {"ref.dangling"}
    (dangling,) = [f for f in findings if f.code == "ref.dangling"]
    assert dangling.objects == ("Nuclei", "Cells")
    assert "image 1, Cells 3 names Nuclei 999, but image 1 has Nuclei 1 to " in dangling.message
    assert "Nuclei's Children_Cells_Count disagrees in 1 Nuclei" in dangling.message
    # A carrier that names objects of a cut table points at that table.
    directory = shutil.copytree(EXPORTS / "beginner", tmp_path / "cut")
    _edit(directory, "Nucleoli", lambda f: f.drop(index=f.index[-3:], inplace=True))
    (dangling,) = [f for f in mt.io.validate_links(directory).findings if f.code == "ref.dangling"]
    assert dangling.objects == ("Nucleoli", "NucleoliChildObjects")
    assert dangling.count == 3


def test_duplicated_keys_are_an_error_not_a_crash(tmp_path):
    directory = shutil.copytree(EXPORTS / "beginner", tmp_path / "beginner")
    _twice(directory)
    report = mt.io.validate_links(directory)
    assert {f.code for f in report.findings} == {"key.duplicate"}
    assert "such as image 1, Cells 1" in report.errors[1]
    with pytest.raises(ValueError, match="Write each run to a folder of its own"):
        mt.io.read_cellprofiler(directory)


def test_an_object_related_to_nothing_asks_for_relateobjects(tmp_path):
    directory = shutil.copytree(EXPORTS / "beginner", tmp_path / "beginner")
    _edit(directory, "Nucleoli", lambda f: f.drop(columns="Parent_Nuclei", inplace=True))
    (unlinked,) = [f for f in mt.io.validate_links(directory).findings if f.code == "path.unlinked"]
    assert unlinked.fix == "Add RelateObjects (parent Cells, child Nucleoli) before the export module and re-run."


def test_a_link_of_the_root_nothing_explains_is_an_error(tmp_path):
    directory = shutil.copytree(EXPORTS / "beginner", tmp_path / "beginner")
    (directory / "MyExpt_Experiment.csv").unlink()
    found = mt.io.validate_links(directory, root="NucleoliChildObjects").findings
    assert [f.severity for f in found if f.code == "link.unexplained"] == ["error"]


@pytest.mark.parametrize(("code", "count"), [("card.subset", 1), ("link.relabel", 0)])
def test_subsets_and_relabels_are_found_on_the_filter_export(tmp_path, code, count):
    directory = shutil.copytree(EXPORTS / "filter_relabel", tmp_path / "filter")
    if code == "card.subset":
        frame = pd.read_csv(directory / "MyExpt_LargeNuclei.csv")
        _edit(directory, "LargeNuclei", _set("Parent_Nuclei", 1, frame.loc[0, "Parent_Nuclei"]))
    found = [f for f in mt.io.validate_links(directory).findings if f.code == code]
    assert len(found) == 1
    assert found[0].count == count


def test_a_filter_that_keeps_the_removed_objects_links_them_and_the_relabelled_ones():
    """With "Keep removed objects as a separate set?" CellProfiler 4.2.8 writes the Parent_ column of both."""
    tables = mt.io.read_cellprofiler_csv(EXPORTS / "filter_keep_removed")
    assert tables["SmallNuclei"].uns["mantispy"]["links"] == {"Nuclei": "subset"}
    assert tables["LargeCells"].uns["mantispy"]["links"] == {"Cells": "subset", "LargeNuclei": "compartment"}
    adata = mt.io.read_cellprofiler(EXPORTS / "filter_keep_removed", root="Nuclei")
    assert adata.obs["Metadata_SmallNucleiObjectNumber"].notna().sum() == 1


def test_the_readers_raise_every_error_at_once(tmp_path):
    directory = shutil.copytree(EXPORTS / "beginner", tmp_path / "beginner")
    _edit(directory, "Nucleoli", _set("Parent_Nuclei", 0, 99))
    _edit(directory, "Cytoplasm", _set("Parent_Cells", 1, 1))
    for read in (mt.io.read_cellprofiler_csv, mt.io.read_cellprofiler):
        with pytest.raises(ValueError, match=r"problems with the links") as raised:
            read(directory)
        assert "Nuclei objects the Nuclei table lacks" in str(raised.value)
        assert "more than one Cytoplasm" in str(raised.value)


def test_after_an_export_with_an_error_the_others_are_only_checked(tmp_path, monkeypatch):
    sites = [_site(tmp_path, "s1", site=1), _site(tmp_path, "s2", site=2), _site(tmp_path, "s3", site=3)]
    _edit(sites[0], "Nucleoli", _set("Parent_Nuclei", 0, 99))
    _edit(sites[2], "Cytoplasm", _set("Parent_Cells", 1, 1))
    built = []
    table = _cellprofiler._table
    monkeypatch.setattr(
        _cellprofiler, "_table", lambda frame, name, *a, **k: built.append(name) or table(frame, name, *a, **k)
    )
    with pytest.raises(ValueError, match=r"2 problems with the links") as raised:
        mt.io.read_cellprofiler(sites)
    assert str(raised.value).count("s1: ") == 1 and str(raised.value).count("s3: ") == 1
    assert not built


def test_rows_that_differ_from_the_image_counts_warn_and_raise_under_strict(tmp_path, caplog):
    """The fixtures are slices that keep the image table's counts of the whole export."""
    with caplog.at_level(logging.WARNING, logger="scverse.mantispy"):
        mt.io.read_cellprofiler(EXPORTS / "translocation")
    assert caplog.text.count("the rows of Cells in 2 of 2, Cytoplasm in 2 of 2, Nuclei in 2 of 2 image(s)") == 1
    with pytest.raises(ValueError, match="Count_ columns.*Pass strict=False"):
        mt.io.read_cellprofiler(EXPORTS / "translocation", strict=True)
    report = mt.io.validate_links(EXPORTS / "translocation", strict=True)
    assert {(f.code, f.severity) for f in report.findings} == {("ref.count_mismatch", "error")}
    assert not [message for message in report.errors if "strict" in message]
    directory = _with_sliced_counts(shutil.copytree(EXPORTS / "translocation", tmp_path / "t"), "MyExpt_Image.csv")
    assert mt.io.read_cellprofiler(directory, strict=True).n_obs == 20


def test_a_table_one_export_of_a_list_lacks_is_a_warning_naming_the_export(tmp_path):
    sites = [_site(tmp_path, "s1", site=1), _site(tmp_path, "s2", site=2)]
    for table in ("MyExpt_Nucleoli.csv", "MyExpt_NucleoliChildObjects.csv"):
        (sites[1] / table).unlink()
    report = mt.io.validate_links(sites)
    (missing,) = [f for f in report.findings if f.code == "ref.missing_table" and f.objects[0] == "Nucleoli"]
    assert (missing.severity, missing.source) == ("warning", str(sites[1]))
    assert missing.message.startswith("s2: ")


def test_tables_in_memory_are_checked_without_their_counts(beginner, caplog):
    """A table filtered after reading no longer matches the counts CellProfiler wrote."""
    report = mt.io.validate_links(beginner)
    assert report.ok
    assert not report.findings
    assert report.graph.links["Nucleoli"] == {"Nuclei": "aggregate"}
    tables = dict(beginner)
    nucleoli = tables["Nucleoli"]
    tables["Nucleoli"] = nucleoli[::2].copy()
    with caplog.at_level(logging.WARNING, logger="scverse.mantispy"):
        mt.tl.aggregate_objects(tables, root="Nuclei", func="count")
    assert not caplog.records


def test_the_relationship_table_says_what_a_link_means_without_the_pipeline(tmp_path):
    directory = shutil.copytree(EXPORTS / "beginner", tmp_path / "beginner")
    (directory / "MyExpt_Experiment.csv").unlink()
    _edit(directory, "Nucleoli", lambda f: f.drop(columns=[c for c in f if c.startswith("Distance_")], inplace=True))
    _edit(directory, "Nuclei", lambda f: f.drop(columns=[c for c in f if c.startswith("Mean_Nucleoli_")], inplace=True))
    assert "Nucleoli" not in mt.io.validate_links(directory).graph.links
    pd.DataFrame(
        [["RelateObjects", 15, "Parent", "Nuclei", 1, 1, "Nucleoli", 1, 1]],
        columns=[
            "Module",
            "Module Number",
            "Relationship",
            "First Object Name",
            "First Image Number",
            "First Object Number",
            "Second Object Name",
            "Second Image Number",
            "Second Object Number",
        ],
    ).to_csv(directory / "MyExpt_Object relationships.csv", index=False)
    assert mt.io.validate_links(directory).graph.links["Nucleoli"] == {"Nuclei": "aggregate"}


@pytest.mark.parametrize("source", ["advanced_db.db", "beginner_db_single.db", "beginner_db_view.db"])
def test_the_relationship_table_and_the_pipeline_agree(tmp_path, source):
    path = Path(shutil.copy(SQLITE / source, tmp_path / source))
    with sqlite3.connect(path) as connection:
        assert connection.execute("SELECT count(*) FROM Per_RelationshipTypes").fetchone()[0]
    with_table = mt.io.validate_links(path).graph.links
    with sqlite3.connect(path) as connection:
        connection.execute("DROP VIEW IF EXISTS Per_RelationshipsView")
        connection.execute("DROP TABLE Per_Relationships")
        connection.execute("DROP TABLE Per_RelationshipTypes")
    assert mt.io.validate_links(path).graph.links == with_table


def test_the_check_reads_the_key_columns_of_an_object_whose_names_exportodatabase_shortened(tmp_path):
    """ExportToDatabase shortens column names to 64 characters, Parent_ and Children_ among them."""
    from mantispy.io._cp_export import _shorten

    long = "NucleoliChildObjectsKeptTogetherWithTheNucleusThey"
    path = Path(shutil.copy(SQLITE / "beginner_db_view.db", tmp_path / "long.db"))
    with sqlite3.connect(path) as connection:
        connection.execute("DROP VIEW Per_Object")
        renames = {
            "Per_NucleoliChildObjects": [
                c for (c,) in connection.execute("SELECT name FROM pragma_table_info('Per_NucleoliChildObjects')")
            ],
            "Per_Nucleoli": ["Nucleoli_Children_NucleoliChildObjects_Count"],
            "Per_Image": ["Image_Count_NucleoliChildObjects"],
        }
        for table, columns in renames.items():
            for column in columns:
                if "NucleoliChildObjects" in column:
                    new = _shorten(column.replace("NucleoliChildObjects", long), 64)
                    connection.execute(f'ALTER TABLE {table} RENAME COLUMN "{column}" TO "{new}"')
        connection.execute(f"ALTER TABLE Per_NucleoliChildObjects RENAME TO Per_{long}")
        connection.execute(
            "UPDATE Per_Experiment SET Pipeline_Pipeline = replace(Pipeline_Pipeline, 'NucleoliChildObjects', ?)",
            (long,),
        )
    tables = mt.io.read_cellprofiler_sqlite(path)
    assert tables["Nucleoli"].uns["mantispy"]["links"] == {"Nuclei": "aggregate"}
    report = mt.io.validate_links(path, root=None)
    assert report.graph.links[long] == {"Nucleoli": "carrier"}
    assert not [f for f in report.findings if f.code == "card.children_count"]


@pytest.mark.parametrize("source", ["advanced", "sqlite/advanced_db.db", "beginner_combined"])
def test_the_check_of_a_path_reads_only_the_key_columns(monkeypatch, source):
    read: list[str] = []
    real_csv, real_sql = pd.read_csv, pd.read_sql_query

    def read_csv(*args, **kwargs):
        frame = real_csv(*args, **kwargs)
        read.extend(map(str, frame.columns))
        return frame

    def read_sql(query, *args, **kwargs):
        frame = real_sql(query, *args, **kwargs)
        read.extend(map(str, frame.columns))
        return frame

    monkeypatch.setattr(pd, "read_csv", read_csv)
    monkeypatch.setattr(pd, "read_sql_query", read_sql)
    mt.io.validate_links(EXPORTS / source)
    assert read
    assert not [c for c in read if "AreaShape" in c or "Intensity" in c]
