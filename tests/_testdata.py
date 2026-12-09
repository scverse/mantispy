from __future__ import annotations

import gzip
from collections.abc import Sequence
from pathlib import Path

import anndata as ad
import h5py
import imageio.v3 as iio
import numpy as np
import pandas as pd
from skimage.segmentation import find_boundaries

BATCH = "2020_01_01_TEST"
PLATES = ("BR00000001", "BR00000002")
PLATE, OVERLAY_PLATE = PLATES
CELL_PAINTING_CHANNELS = ("DNA", "RNA")
SHAPE = (32, 32)
PIXEL_SIZE = 1e-6


def _truth(kind: str) -> np.ndarray:
    """Two objects; nuclei sit inside cells, as CellProfiler grows them."""
    labels = np.zeros(SHAPE, np.uint32)
    if kind == "Cells":
        labels[3:16, 3:29] = 1
        labels[17:29, 3:29] = 2
    else:
        labels[7:13, 10:22] = 1
        labels[20:26, 10:22] = 2
    return labels


def _write_site(directory: Path, well: str, site: int, *, overlay: bool) -> None:
    (directory / "outlines").mkdir(parents=True)
    for kind, name in (("Cells", "cell"), ("Nuclei", "nuclei")):
        truth = _truth(kind)
        path = directory / "outlines" / f"{well}_s{site}--{name}_outlines"
        if not overlay:
            iio.imwrite(path.with_suffix(".png"), (find_boundaries(truth, mode="inner") * 255).astype(np.uint8))
            continue
        # the outlines drawn over the greyscale image, and the cell image carries the nuclei outlines too
        image = np.full((*SHAPE, 3), 40, np.uint8)
        image[find_boundaries(truth, mode="inner")] = (0, 255, 255) if kind == "Cells" else (0, 128, 0)
        if kind == "Cells":
            image[find_boundaries(_truth("Nuclei"), mode="inner")] = (0, 128, 0)
        iio.imwrite(path.with_suffix(".tiff"), image)

    # The Image table the gallery's ExportToSpreadsheet writes beside the objects, which makes the site a CSV export.
    plate = directory.name.removesuffix(f"-{well}-{site}")
    pd.DataFrame(
        {"ImageNumber": [1], "Metadata_Plate": [plate], "Metadata_Well": [well], "Metadata_Site": [site]}
        | {"Count_Cells": [2], "Count_Nuclei": [2]}
    ).to_csv(directory / "Image.csv", index=False)
    for kind in ("Cells", "Nuclei"):
        truth = _truth(kind)
        pd.DataFrame(
            {
                "ImageNumber": [1, 1],
                "ObjectNumber": [1, 2],
                "AreaShape_Center_X": [16.0, 16.0],
                "AreaShape_Center_Y": [float(np.argwhere(truth == n)[:, 0].mean()) for n in (1, 2)],
                "AreaShape_Area": [float((truth == n).sum()) for n in (1, 2)],
                "Intensity_MeanIntensity_DNA": [0.5, 0.25],
            }
        ).to_csv(directory / f"{kind}.csv", index=False)


def write_plate(root: Path, plate: str, *, overlay: bool, located: bool) -> None:
    folder = f"{plate}__2020-01-01T00_00_00-Measurement1"
    images = root / "images" / BATCH / "images" / folder / "Images"
    images.mkdir(parents=True)
    rows = []
    for well, (row, column) in (("A01", (1, 1)), ("B02", (2, 2))):
        for site, (x, y) in enumerate([(-8e-6, 8e-6), (8e-6, -8e-6)], start=1):
            urls = {}
            for index, channel in enumerate(CELL_PAINTING_CHANNELS, start=1):
                name = f"r{row:02d}c{column:02d}f{site:02d}p01-ch{index}.tiff"
                iio.imwrite(images / name, np.full(SHAPE, index * 100, np.uint16))
                urls[f"URL_Orig{channel}"] = f"s3://bucket/acc/source_1/images/{BATCH}/images/{folder}/Images/{name}"
            stage = (
                {
                    "Metadata_PositionX": x,
                    "Metadata_PositionY": y,
                    "Metadata_ImageResolutionX": PIXEL_SIZE,
                    "Metadata_ImageResolutionY": PIXEL_SIZE,
                }
                if located
                else {}
            )
            rows.append(
                {
                    **urls,
                    # an illumination-correction column, which must not be read as a channel
                    "URL_IllumDNA": "ignored",
                    "Metadata_Plate": plate,
                    "Metadata_Well": well,
                    "Metadata_Site": site,
                    **stage,
                    "Metadata_ImageSizeX": SHAPE[1],
                    "Metadata_ImageSizeY": SHAPE[0],
                }
            )
    load_data = root / "workspace/load_data_csv" / BATCH / plate
    load_data.mkdir(parents=True)
    pd.DataFrame(rows).to_csv(load_data / "load_data.csv", index=False)

    analysis = root / "workspace/analysis" / BATCH / plate / "analysis"
    for site in (1, 2):
        _write_site(analysis / f"{plate}-A01-{site}", "A01", site, overlay=overlay)

    profiles = root / "workspace/profiles" / BATCH / plate
    profiles.mkdir(parents=True)
    plate_map = pd.DataFrame(
        {
            "Metadata_Plate": [plate] * 384,
            "Metadata_Well": [f"{chr(ord('A') + r)}{c + 1:02d}" for r in range(16) for c in range(24)],
            "Cells_AreaShape_Area": np.arange(384, dtype=float),
        }
    )
    with gzip.open(profiles / f"{plate}_test.csv.gz", "wt") as handle:
        plate_map.to_csv(handle, index=False)


PREFIX = "Testrun"
EXPORT_OBJECTS = ("Nuclei", "Cells")
EXPORT_SHAPE = (8, 16)
FIELDS = ("A01_01_img1", "A01_02_img2")
ELEMENT_COLUMNS = (
    "sample_key",
    "image_number",
    "element_type",
    "element_name",
    "path",
    "shape",
    "element_dtype",
    "region_key_value",
    "status",
    "error",
)


def _write_h5(path: Path, array: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as handle:
        handle.create_dataset("data", data=array, compression="gzip", compression_opts=1)


def _export_labels(n: int, dtype: str) -> np.ndarray:
    labels = np.zeros(EXPORT_SHAPE, dtype)
    for i in range(n):
        labels[2 * i + 1, 1 : 4 + i] = i + 1
    return labels


def build_export(tmp_path: Path, *, plate: str = PLATE, failed: str | None = None, label_dtype: str = "int8") -> Path:
    """Build one plate folder as ExportForSpatialData writes it, including the manifest.

    `failed` names a field whose arrays are not written, as when a cycle raises, so its manifest rows carry a status of `failed` and an error.
    """
    folder = tmp_path / f"{PREFIX}_export" / plate
    rows, obs = [], []
    for number, field in enumerate(FIELDS, start=1):
        broken = field == failed
        error = "RuntimeError: the cycle failed" if broken else ""
        if not broken:
            _write_h5(
                folder / "images" / f"{field}.h5", np.full((len(CELL_PAINTING_CHANNELS), *EXPORT_SHAPE), 0.5, "float32")
            )
        rows.append(
            {
                "sample_key": field,
                "image_number": number,
                "element_type": "image",
                "element_name": "",
                "path": f"images/{field}.h5",
                "shape": "" if broken else f"{len(CELL_PAINTING_CHANNELS)},{EXPORT_SHAPE[0]},{EXPORT_SHAPE[1]}",
                "element_dtype": "" if broken else "float32",
                "region_key_value": "",
                "status": "failed" if broken else "ok",
                "error": error,
            }
        )
        for obj in EXPORT_OBJECTS:
            if not broken:
                labels = _export_labels(2, label_dtype)
                # Spec §5.4: compartments need not share instance numbers. Give non-primary objects
                # distinct ids so the linkage test fails if a row ever resolves to the wrong compartment.
                if obj != "Cells":
                    labels = np.where(labels, labels + 10, 0)
                _write_h5(folder / "labels" / field / f"{obj}.h5", labels)
            rows.append(
                {
                    "sample_key": field,
                    "image_number": number,
                    "element_type": "labels",
                    "element_name": obj,
                    "path": f"labels/{field}/{obj}.h5",
                    "shape": "" if broken else f"{EXPORT_SHAPE[0]},{EXPORT_SHAPE[1]}",
                    "element_dtype": "" if broken else label_dtype,
                    "region_key_value": f"{field}__{obj}",
                    "status": "failed" if broken else "ok",
                    "error": error,
                }
            )
        # ExportForSpatialData carries the schema-2.0 identity (spec §18): canonical plate and well, the
        # source image number, the primary object type, and the object number within the image.
        parts = field.split("_")
        well, site = parts[0], int(parts[1])
        obs += [
            {
                "Metadata_Plate": plate,
                "Metadata_Well": well,
                "Metadata_Site": site,
                "Metadata_ImageNumber": number,
                "Metadata_ObjectType": "Cells",
                "Metadata_ObjectNumber": i + 1,
                "region": f"{field}__Cells",
            }
            for i in range(2)
        ]

    adata = ad.AnnData(
        np.arange(len(obs) * 3, dtype="float32").reshape(len(obs), 3),
        obs=pd.DataFrame(obs).astype(
            {"Metadata_Site": "int32", "Metadata_ImageNumber": "int32", "Metadata_ObjectNumber": "int32"}
        ),
        var=pd.DataFrame(index=["Cells__AreaShape_Area", "Cells__Intensity_MeanIntensity_DNA", "Nuclei__A"]),
    )
    adata.obs_names = [f"{str(row['region']).rsplit('__', 1)[0]}_{row['Metadata_ObjectNumber']}" for row in obs]
    adata.uns["cellprofiler_mapping"] = {
        "elements": pd.DataFrame(rows, columns=list(ELEMENT_COLUMNS)),
        "image_channels": pd.DataFrame(
            {"channel": list(CELL_PAINTING_CHANNELS), "stack_index": range(len(CELL_PAINTING_CHANNELS))}
        ),
    }
    adata.uns["spatialdata_attrs"] = {
        "region": sorted(set(adata.obs["region"])),
        "region_key": "region",
        "instance_key": "Metadata_ObjectNumber",
    }
    (folder / "tables").mkdir(parents=True, exist_ok=True)
    adata.write_h5ad(folder / "tables" / f"{PREFIX}.h5ad")
    return folder


CHANNELS = ("DNA", "ER")


def write_cellprofiler_dir(
    directory: Path,
    n_images: int = 4,
    n_cells: int = 6,
    channels: Sequence[str] = CHANNELS,
    link_on: str = "child",
    one_to_one: bool = True,
    prefix: str = "",
    extra_object_columns: int = 0,
) -> Path:
    """One directory as the ExportToSpreadsheet CellProfiler module writes it.

    Columns inside an object table do not carry the object's name, and every file carries `prefix`, the way a run configured with ``MyExpt_`` writes ``MyExpt_Image.csv``.
    `link_on` says where the parent/child link lives: ``"child"`` writes ``Parent_Cells`` on Nuclei, ``"primary"`` writes ``Parent_Nuclei`` on Cells, and CellProfiler emits both depending on the pipeline.
    ``one_to_one=False`` gives one cell a second nucleus.
    `extra_object_columns` adds that many object-dtype columns to each object table, so the frame carries more than a hundred pandas blocks and reproduces the fragmentation warning a single-column insert would raise.
    """
    rng = np.random.default_rng(0)
    directory.mkdir(parents=True, exist_ok=True)

    image = pd.DataFrame(
        {
            "ImageNumber": np.arange(1, n_images + 1),
            "Metadata_Plate": ["P1"] * n_images,
            "Metadata_Well": (["A01", "A01", "A02", "A02"] * n_images)[:n_images],
            "Metadata_Site": ([1, 2] * n_images)[:n_images],
            "Count_Cells": [n_cells] * n_images,
            "Count_Cytoplasm": [n_cells] * n_images,
            "Count_Nuclei": [n_cells] * n_images,
        }
    )
    for channel in channels:
        image[f"ImageQuality_FocusScore_{channel}"] = rng.normal(0.5, 0.05, n_images)
        image[f"ImageQuality_PowerLogLogSlope_{channel}"] = rng.normal(-2.0, 0.1, n_images)
        image[f"FileName_{channel}"] = [f"img{i}_{channel}.tif" for i in range(n_images)]
        image[f"PathName_{channel}"] = ["/data"] * n_images

    image_no = np.repeat(np.arange(1, n_images + 1), n_cells)
    object_no = np.tile(np.arange(1, n_cells + 1), n_images)
    n = len(image_no)

    cells = pd.DataFrame({"ImageNumber": image_no, "ObjectNumber": object_no})
    cells["AreaShape_Area"] = rng.normal(500, 50, n)
    cells["AreaShape_Perimeter"] = rng.normal(90, 5, n)
    for channel in channels:
        cells[f"Intensity_MeanIntensity_{channel}"] = rng.normal(0.3, 0.05, n)
        cells[f"Texture_Contrast_{channel}_3_00_256"] = rng.normal(1.0, 0.2, n)
    cells["Location_Center_X"] = rng.uniform(0, 1024, n)
    cells["Location_Center_Y"] = rng.uniform(0, 1024, n)
    cells["Number_Object_Number"] = object_no

    nuclei = pd.DataFrame({"ImageNumber": image_no, "ObjectNumber": object_no})
    nuclei["AreaShape_Area"] = rng.normal(200, 20, n)
    for channel in channels:
        nuclei[f"Intensity_MeanIntensity_{channel}"] = rng.normal(0.4, 0.05, n)

    for index in range(extra_object_columns):
        # Object-dtype columns, each its own pandas block, so the table crosses the fragmentation threshold.
        cells[f"AreaShape_Note{index}"] = [f"c{index}_{value}" for value in object_no]
        nuclei[f"AreaShape_Note{index}"] = [f"n{index}_{value}" for value in object_no]

    if link_on == "child":
        nuclei["Parent_Cells"] = object_no
        cells["Children_Nuclei_Count"] = 1
    else:
        cells["Parent_Nuclei"] = object_no
    if not one_to_one:
        nuclei = pd.concat(
            [nuclei, nuclei.iloc[[0]].assign(ObjectNumber=nuclei["ObjectNumber"].max() + 1)], ignore_index=True
        )
        if link_on == "child":
            cells.loc[0, "Children_Nuclei_Count"] = 2

    for name, frame in (("Image", image), ("Cells", cells), ("Nuclei", nuclei)):
        frame.to_csv(directory / f"{prefix}{name}.csv", index=False)
    return directory
