"""OME-Zarr I/O helpers for linumpy.

Only zarr is imported with this module. dask and ome_zarr are imported by the
functions that write a pyramid, so a script that only reads a volume does not
load them: together they open about 1,500 files at start, and they bring in
cupy and scipy. dask takes its scheduler settings from the environment set by
:mod:`linumpy.config.threads`.
"""

# Sets the thread limits, and the dask settings, in the environment
import linumpy.config.threads  # noqa: F401

import atexit
import logging
import shutil
import tempfile
from collections.abc import Sequence
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import zarr
import zarr.storage

if TYPE_CHECKING:
    import dask.array as da
    from ome_zarr.format import CurrentFormat


def create_tempstore(dir: str | None = None, suffix: str | None = None) -> zarr.storage.LocalStore:
    """
    Create a zarr store inside a temporary directory.

    Defaults to creating the temp directory inside the current working
    directory (typically a Nextflow task scratch dir) rather than ``/tmp``,
    so leaked temp zarrs are reclaimed when the work dir is cleaned and do
    not pile up on small ``/tmp`` partitions.

    :type dir: str
    :param dir: Directory inside which to create the temporary directory.
                Defaults to the current working directory.
    :type suffix: str
    :param suffix: Suffix of temporary directory.
    :type zarr_store: zarr.storage.LocalStore
    :return zarr_store: Temporary ZarrStore.
    """
    parent = dir if dir is not None else "."
    tempdir = Path(tempfile.mkdtemp(dir=parent, suffix=suffix))
    # Register cleanup explicitly. mkdtemp does not auto-clean, but atexit
    # is more reliable than TemporaryDirectory's finalizer when zarr keeps
    # handles open until interpreter shutdown.
    atexit.register(shutil.rmtree, tempdir, ignore_errors=True)
    zarr_store = zarr.storage.LocalStore(tempdir)
    return zarr_store


def create_transformation_dict(nlevels: int, voxel_size: Sequence, ndims: int = 3) -> list:
    """Create a list of coordinate transformation dicts for OME-Zarr pyramid levels.

    Supports images up to 4 dimensions.

    :type nlevels: int
    :param nlevels: The number of levels in the pyramid.
    :type voxel_size: tuple
    :param voxel_size: The voxel size of the dataset.
    :type ndims: int
    :param ndims: The number of dimensions of the dataset.
    :type coord_transforms: list of Dict
    :return coord_transforms: List of coordinate transformations
    """

    def _get_scale(i: int) -> list:
        scale = np.zeros(ndims)
        scale[: -len(voxel_size) - 1 : -1] = np.asarray(voxel_size)[::-1] * 2.0**i
        return scale.tolist()

    coord_transforms = []
    for i in range(nlevels):
        transform_dict = [{"type": "scale", "scale": _get_scale(i)}]
        coord_transforms.append(transform_dict)
    return coord_transforms


def generate_axes_dict(ndims: int = 3, unit: str = "millimeter") -> list:
    """
    Generate the axes dictionary for up to 4 dimensions.

    Dimensions are returned in order (c, z, y, x).

    :type ndims: int
    :param ndims: Number of dimensions.

    :type axes: list of Dict
    :return axes: The axes dictionary.
    """
    axes = [
        {"name": "c", "type": "channel"},
        {"name": "z", "type": "space", "unit": unit},
        {"name": "y", "type": "space", "unit": unit},
        {"name": "x", "type": "space", "unit": unit},
    ]
    offset = len(axes) - ndims
    return axes[offset:]


#: OME-Zarr (NGFF) version of the metadata the writers produce.
NGFF_VERSION = "0.6"
#: Name of the coordinate system every pyramid level maps into.
COORDINATE_SYSTEM = "intrinsic"


def build_multiscales(
    paths: Sequence[str],
    scales: Sequence[Sequence[float]],
    axes: list,
    metadata: dict,
    name: str = "/",
    translations: Sequence[Sequence[float]] | None = None,
    downscaling: str | None = None,
) -> dict:
    """Return the OME-Zarr 0.6 ``multiscales`` entry of a pyramid.

    Every level maps into one coordinate system (``intrinsic``): the first
    level by a ``scale``, a coarser level by a ``sequence`` of a ``scale`` and
    a ``translation``. linumpy makes a coarse level from blocks of level 0
    that start at the outer edge of the volume, so the centre of coarse voxel
    0 lies ``(v - v0) / 2`` from the centre of voxel 0 of level 0 on every
    space axis (``v``, ``v0``: voxel sizes of the level and of level 0).
    This is the translation the specification asks for after binning, and the
    one used when *translations* is not given. Levels that were not made from
    level 0 this way (each rendered on its own grid, for instance) need their
    own *translations*.

    :type paths: list of str
    :param paths: Path of the array of each level in the group, level 0 first.
    :type scales: list of list of float
    :param scales: Voxel size of each level, one value per axis.
    :type axes: list of dict
    :param axes: The axes, as :func:`generate_axes_dict` returns them.
    :type metadata: dict
    :param metadata: How the levels were made (``method``, ``version``, ``args``).
    :type name: str
    :param name: Name of the multiscale image.
    :type translations: list of list of float
    :param translations: Position of the centre of the first voxel of each
        level in the coordinate system, one value per axis; default: the
        levels share their outer edge.
    :type downscaling: str
    :param downscaling: How the coarse levels were made, stored as the
        ``type`` of the entry ("gaussian", or a free description); default:
        no ``type``.
    :return multiscales: The entry to store in ``ome.multiscales``.
    """
    if len(paths) != len(scales) or not paths:
        raise ValueError(f"Expected one voxel size per level, got {len(paths)} levels and {len(scales)} voxel sizes.")
    if translations is not None and len(translations) != len(paths):
        raise ValueError(f"Expected one translation per level, got {len(paths)} levels and {len(translations)} translations.")
    is_space = [axis.get("type") == "space" for axis in axes]
    base = [float(v) for v in scales[0]]
    datasets = []
    for level, (path, level_scale) in enumerate(zip(paths, scales, strict=True)):
        scale = [float(v) for v in level_scale]
        if len(scale) != len(axes):
            raise ValueError(f"Level {path} has {len(scale)} voxel sizes for {len(axes)} axes.")
        if translations is None:
            # Rounded to 1e-12 of the unit, so that (0.025 - 0.01) / 2 reads 0.0075.
            translation = [
                round((v - v0) / 2, 12) if space else 0.0 for v, v0, space in zip(scale, base, is_space, strict=True)
            ]
        else:
            translation = [float(v) for v in translations[level]]
            if len(translation) != len(axes):
                raise ValueError(f"Level {path} has {len(translation)} translation values for {len(axes)} axes.")
        ends = {"input": {"path": path}, "output": {"name": COORDINATE_SYSTEM}}
        transform: dict[str, Any]
        if any(translation):
            steps = [{"type": "scale", "scale": scale}, {"type": "translation", "translation": translation}]
            transform = {"type": "sequence", **ends, "transformations": steps}
        else:
            transform = {"type": "scale", "scale": scale, **ends}
        datasets.append({"path": path, "coordinateTransformations": [transform]})
    multiscales = {
        "name": name,
        "coordinateSystems": [{"name": COORDINATE_SYSTEM, "axes": axes}],
        "datasets": datasets,
        "metadata": metadata,
    }
    if downscaling:
        multiscales["type"] = downscaling
    return multiscales


def write_multiscales_metadata(
    group: zarr.Group,
    paths: Sequence[str],
    scales: Sequence[Sequence[float]],
    axes: list,
    metadata: dict,
    name: str = "/",
    translations: Sequence[Sequence[float]] | None = None,
    downscaling: str | None = None,
) -> None:
    """Describe the pyramid of *group* in OME-Zarr 0.6 (see :func:`build_multiscales`).

    Other keys under ``ome`` (``omero`` for instance) are kept.
    """
    attrs: dict[str, Any] = dict(group.attrs.asdict())
    ome: dict[str, Any] = dict(attrs.get("ome") or {})
    ome["version"] = NGFF_VERSION
    ome["multiscales"] = [
        build_multiscales(paths, scales, axes, metadata, name=name, translations=translations, downscaling=downscaling)
    ]
    group.attrs.update({"ome": ome})


def write_omezarr_levels(
    store_path: Path | str,
    levels: Sequence[Any],
    scales: Sequence[Sequence[float]],
    translations: Sequence[Sequence[float]],
    *,
    chunks: Sequence[int] = (128, 128, 128),
    unit: str = "millimeter",
    name: str = "/",
    metadata: dict | None = None,
    image_label: dict | None = None,
    downscaling: str | None = None,
    overwrite: bool = False,
) -> zarr.Group:
    """Write ready-made pyramid levels as one OME-Zarr 0.6 folder store.

    Nothing is resampled and nothing is derived: every level is stored as it
    is given, with the voxel size and the translation given for it. Use this
    for levels that were each rendered on their own grid, where the
    translation is not the ``(v - v0) / 2`` of levels that share their outer
    edge. Pack the folder with :func:`pack_zipstore` afterwards.

    :type store_path: str or Path
    :param store_path: The folder store to write.
    :type levels: list of arrays
    :param levels: The levels, finest first: all ``(z, y, x)`` or all
        ``(c, z, y, x)``, of one data type. Anything that can be indexed like
        an array; a level is read one block along its first axis at a time.
    :type scales: list of 3 float
    :param scales: Voxel size ``(z, y, x)`` of each level in *unit*.
    :type translations: list of 3 float
    :param translations: Position ``(z, y, x)`` of the centre of the first
        voxel of each level in *unit*, against the first voxel of level 0
        (zeros for level 0).
    :type chunks: tuple of 3 int
    :param chunks: Chunk size ``(z, y, x)``; a channel is never split over a chunk.
    :type unit: str
    :param unit: Unit of the space axes.
    :type name: str
    :param name: Name of the multiscale image.
    :type metadata: dict
    :param metadata: Free description of how the levels were made.
    :type image_label: dict
    :param image_label: For a label volume, the ``image-label`` entry (colours, properties).
    :type overwrite: bool
    :param overwrite: Replace an existing folder; by default an existing folder is an error.
    :return group: The group of the written store.
    """
    if not levels or not (len(levels) == len(scales) == len(translations)):
        raise ValueError(
            f"Expected a voxel size and a translation per level: {len(levels)} levels, "
            f"{len(scales)} voxel sizes, {len(translations)} translations."
        )
    ndim = len(levels[0].shape)
    if ndim not in (3, 4) or any(len(level.shape) != ndim for level in levels):
        raise ValueError("The levels must all be (z, y, x) or all be (c, z, y, x).")
    dtype = np.dtype(levels[0].dtype)
    if any(np.dtype(level.dtype) != dtype for level in levels):
        raise ValueError("The levels must have one data type.")
    if any(len(values) != 3 for values in [*scales, *translations]):
        raise ValueError("A voxel size and a translation have three values: z, y, x.")

    has_channels = ndim == 4
    axes = generate_axes_dict(ndim, unit=unit)
    if has_channels:
        # A channel is a category, not a position: no interpolation along this axis.
        axes[0] = {**axes[0], "discrete": True}
    lead = [1.0] if has_channels else []
    shift = [0.0] if has_channels else []

    create_directory(Path(store_path), overwrite)
    group = zarr.open_group(str(store_path), mode="w", zarr_format=3)
    paths = []
    for index, level in enumerate(levels):
        shape = tuple(int(v) for v in level.shape)
        level_chunks = tuple(min(int(c), n) for c, n in zip(([1] if has_channels else []) + list(chunks), shape, strict=True))
        array = group.create_array(
            str(index),
            shape=shape,
            dtype=dtype,
            chunks=level_chunks,
            fill_value=np.nan if dtype.kind == "f" else 0,
            dimension_names=[axis["name"] for axis in axes],
        )
        # One channel, or a slab of whole chunks along z, at a time: a 10 um level does not have to fit in memory.
        step = 1 if has_channels else max(1, (1 << 28) // max(1, shape[1] * shape[2]) // level_chunks[0]) * level_chunks[0]
        for start in range(0, shape[0], step):
            array[start : start + step] = np.asarray(level[start : start + step], dtype=dtype)
        paths.append(str(index))

    described = metadata if metadata is not None else {"method": "linumpy.io.zarr.write_omezarr_levels"}
    write_multiscales_metadata(
        group,
        paths,
        [lead + [float(v) for v in scale] for scale in scales],
        axes,
        described,
        name=name,
        translations=[shift + [float(v) for v in translation] for translation in translations],
        downscaling=downscaling,
    )
    if image_label is not None:
        attrs: dict[str, Any] = dict(group.attrs.asdict())
        group.attrs.update({"ome": {**attrs["ome"], "image-label": image_label}})
    return group


def _level_transforms(dataset: dict) -> list[dict]:
    """Return the scale and the translation of a level as one flat list.

    OME-Zarr 0.6 wraps them in one ``sequence``; 0.4 and 0.5 list them side by side.
    """
    flat: list[dict] = []
    for transform in dataset.get("coordinateTransformations") or []:
        flat.extend(transform["transformations"] if transform.get("type") == "sequence" else [transform])
    return flat


def _level_values(dataset: dict, kind: str) -> list | None:
    """Return the values of the first transformation of type *kind* (``scale`` or ``translation``) of a level."""
    for transform in _level_transforms(dataset):
        if transform.get("type") == kind:
            return transform[kind]
    return None


def _axes_of(multiscales: dict) -> list:
    """Return the axes of a pyramid: in its coordinate system (OME-Zarr 0.6) or beside the levels (0.4, 0.5)."""
    if "axes" in multiscales:
        return multiscales["axes"]
    return multiscales["coordinateSystems"][0]["axes"]


def create_directory(store_path: Path, overwrite: bool = False) -> Path:
    """Create directory at *store_path*, optionally removing an existing one."""
    directory = Path(store_path)
    # Check for symlink first: is_symlink() is True even for dangling symlinks,
    # while exists() follows the link and returns False for dangling ones.
    # shutil.rmtree raises OSError on symlinks, so handle them separately.
    if directory.is_symlink():
        if overwrite:
            directory.unlink()  # Remove the symlink only; target is NOT deleted
        else:
            raise FileExistsError(f"Path {directory.as_posix()} already exists as a symlink. Set overwrite=True to overwrite.")
    elif directory.exists():
        if overwrite:
            shutil.rmtree(directory)
        else:
            raise FileExistsError(f"Directory {directory.as_posix()} already exists. Set overwrite=True to overwrite.")
    directory.mkdir(parents=True)
    return directory


def validate_n_levels(n_levels: int, shape: Sequence, downscale_factor: int = 2) -> int:
    """
    Validate n_levels such that it does not go beyond the volume shape.

    :type n_levels: int
    :param n_levels: Requested number of levels
    :type shape: tuple of int
    :param shape: Shape of volume to save
    :type downscale_factor: int
    :param downscale_factor: The downscale factor

    :type adjusted_n_levels: int
    :return adjusted_n_levels: Adjusted n_levels such that we don't exceed volume shape.
    """

    def logn(arr: np.ndarray | Sequence, n: int) -> np.ndarray:
        return np.log2(arr) / np.log2(n)

    adjusted_n_levels = min(*logn(shape, downscale_factor).astype(int), n_levels)
    if n_levels > adjusted_n_levels:
        print(
            f"WARNING: Requested n_levels {n_levels} too high for image dimensions: {shape}.\nSetting to {adjusted_n_levels}."
        )
    return int(adjusted_n_levels)


def save_omezarr(
    data: np.ndarray | da.Array,
    store_path: Path,
    voxel_size: tuple | Sequence = (1e-3, 1e-3, 1e-3),
    chunks: tuple | Sequence = (128, 128, 128),
    n_levels: int = 5,
    overwrite: bool = True,
    shards: tuple | Sequence | None = None,
) -> zarr.Group:
    """Save array to disk in OME-NGFF zarr format.

    Expected ordering for axes in `data` and `scales` is `(c, z, y, x)`.

    :type data: numpy or dask array
    :param data: numpy or dask array to save as zarr.
    :type store_path: str
    :param store_path: The path of the output zarr group.
    :type voxel_size: tuple of n `float`, with n the number of dimensions.
    :param voxel_size: Voxel size in mm.
    :type chunks: tuple of n `int`, with n the number of dimensions.
    :param chunks: Chunk size on disk.
    :type n_levels: int
    :param n_levels: Number of pyramid levels (downsamples by 2 along all spatial
        axes including Z).
    :type overwrite: bool
    :param overwrite: Overwrite `store_path` if it already exists.
    :type shards: tuple of n `int` or None
    :param shards: If provided, group multiple chunks together into a single
        shard on disk (zarr v3 native sharding). Must be a multiple of
        ``chunks`` along every dimension. Sharding reduces the number of files
        on disk dramatically for large pyramids while keeping per-chunk random
        access; useful for stacked volumes whose chunk size is far smaller than
        the per-axis extent. ``None`` disables sharding.

    :type zarr_group: zarr.hierarchy.group
    :return zarr_group: Resulting zarr group saved to disk.
    """
    n_levels = validate_n_levels(n_levels, data.shape)

    # axes and physical scale (c, z, y, x order)
    ndims = len(data.shape)
    axes = generate_axes_dict(ndims)

    # ome-zarr's default ``scale_factors`` (e.g. ``(2, 4, 8, 16)``) applies
    # downsampling only to spatial axes *except z*. linumpy datasets are
    # acquired with isotropic-ish voxel sizes, so we want true 3D downsampling
    # at every level. Build the per-level dict explicitly.
    spatial_axes = [a["name"] for a in axes if a.get("type") == "space"]
    voxel_size_seq = tuple(float(v) for v in voxel_size)
    if len(voxel_size_seq) != len(spatial_axes):
        raise ValueError(
            f"voxel_size length ({len(voxel_size_seq)}) must match spatial axes ({len(spatial_axes)}): {spatial_axes}"
        )
    scale = dict(zip(spatial_axes, voxel_size_seq, strict=True))
    scale_factors: list[dict[str, int]] = [dict.fromkeys(spatial_axes, 2**i) for i in range(1, n_levels + 1)]

    # storage_options: one dict per dataset (level0 + n_levels). Each level
    # gets the same chunk shape; sharding (when requested) likewise applies
    # to every level.
    storage_options: list[dict[str, Any]] = []
    for _ in range(n_levels + 1):
        opts: dict[str, Any] = {"chunks": tuple(chunks)}
        if shards is not None:
            opts["shards"] = tuple(shards)
        storage_options.append(opts)

    from ome_zarr.io import parse_url
    from ome_zarr.scale import Methods
    from ome_zarr.writer import write_image

    pyramid_kw = {"max_layer": int(n_levels), "method": Methods.RESIZE.value, "downscale": 2}
    ome_zarr_version = version("ome-zarr")
    metadata = {"method": "ome_zarr.writer.write_image", "version": ome_zarr_version, "args": pyramid_kw}

    create_directory(store_path, overwrite)
    loc = parse_url(store_path, mode="w")
    assert loc is not None
    store = loc.store
    zarr_group = zarr.group(store=store)

    write_image(
        data,
        zarr_group,
        scale_factors=scale_factors,
        method=Methods.RESIZE,
        axes=axes,
        storage_options=storage_options,
        scale=scale,
        compute=True,
        metadata=metadata,
    )

    # ome_zarr writes OME-Zarr 0.5. Its resize maps the whole extent of a
    # level onto the next one, so the levels share their outer edge like those
    # of the other writers, and the same translation holds.
    zarr_group = zarr.open_group(str(store_path), mode="r+")
    written = _multiscales_of(zarr_group)
    paths = [dataset["path"] for dataset in written["datasets"]]
    scales = [_level_values(dataset, "scale") or [] for dataset in written["datasets"]]
    write_multiscales_metadata(zarr_group, paths, scales, axes, written.get("metadata", metadata))

    return zarr_group


def resolve_omezarr_level_path(zarr_path: Path, level: int = 0) -> Path:
    """Return the on-disk path of the array for *level* of an OME-Zarr group.

    Resolves the multiscale dataset path advertised by the OME-Zarr metadata
    (``zarr_path / multiscale.datasets[level]``) without opening the array.
    This is the backend-agnostic way to locate the actual chunked store on
    disk — independent of any particular ``zarr.storage`` implementation.

    Parameters
    ----------
    zarr_path
        Path to the OME-Zarr group.
    level
        Pyramid level (0 = full resolution).

    Returns
    -------
    Path
        On-disk path of the level's zarr array.
    """
    return Path(zarr_path) / _read_multiscales(zarr_path)["datasets"][level]["path"]


def read_omezarr(zarr_path: Path, level: int = 0) -> tuple:
    """Read OME-Zarr image at *zarr_path* and return the array and voxel size.

    Loads image data for *level* in the pyramid.

    :type zarr_path: str
    :param zarr_path: Path of OME-zarr file to load: a folder store, or a Zarr
        ZipStore archive (see :func:`pack_zipstore`), which is opened read-only.
    :type level: int >= 0
    :param level: The level of the pyramid to load (0 is full resolution data).

    :type vol: zarr.array
    :return vol: Requested zarr array.
    :type res: tuple (3,)
    :return res: Voxel size of zarr array.
    """
    dataset = _read_multiscales(zarr_path)["datasets"][level]
    vol = zarr.open_array(store=_store_of(zarr_path), path=dataset["path"], mode="r")

    scale = _level_values(dataset, "scale") or [1] * len(vol.shape)

    return vol, scale


def _store_of(zarr_path: Path | str) -> Any:
    """Return what zarr opens for *zarr_path*: the folder itself, or a read-only ZipStore for an archive file."""
    path = Path(zarr_path)
    if path.is_file():
        return zarr.storage.ZipStore(path, mode="r")
    return str(path)


def pack_zipstore(store_path: Path | str, zip_path: Path | str | None = None) -> Path:
    """Pack a Zarr folder store into one Zarr ZipStore archive.

    Every file of the folder becomes one entry of the archive, under the key
    it has in the store, written once through :class:`zarr.storage.ZipStore`
    and stored without compression (the chunks are compressed already). The
    archive has no top folder: ``zarr.json`` of the root is its first entry,
    followed by the metadata of the arrays and then the chunks. zarr opens it
    with ``zarr.storage.ZipStore(path, mode="r")``, and so do the readers of
    this module.

    A pyramid cannot be written into a ZipStore directly: a zip cannot replace
    an entry, so every later write of ``zarr.json`` leaves a second entry of
    the same name. Write the folder store first, then pack it.

    The folder is left as it is. The archive is written beside its final
    place and renamed when it is complete, so a run that is interrupted does
    not leave half an archive under the final name.

    :type store_path: str or Path
    :param store_path: The folder store (Zarr version 3: ``zarr.json`` at its root).
    :type zip_path: str or Path
    :param zip_path: The archive to write; default: the folder's name with ``.zip`` added.
    :return zip_path: Path of the archive.
    :raises FileExistsError: If the archive exists; it is never overwritten.
    """
    import asyncio
    import os
    import zipfile

    from zarr.buffer import default_buffer_prototype

    source = Path(store_path)
    if not (source / "zarr.json").is_file():
        raise ValueError(f"{source} is not a Zarr version 3 folder store: it has no zarr.json.")
    target = Path(zip_path) if zip_path is not None else source.with_name(source.name + ".zip")
    if target.exists() or target.is_symlink():
        raise FileExistsError(f"{target} exists and is not overwritten.")

    def position(key: str) -> tuple[bool, int, str]:
        is_metadata = key.rsplit("/", 1)[-1] == "zarr.json"
        return (not is_metadata, key.count("/") if is_metadata else 0, key)

    # Files whose name starts with a dot (.DS_Store) are not part of a Zarr version 3 store.
    files = (path for path in source.rglob("*") if path.is_file() and not path.name.startswith("."))
    keys = sorted((path.relative_to(source).as_posix() for path in files), key=position)

    temporary = target.with_name(target.name + ".tmp")
    temporary.unlink(missing_ok=True)
    archive = zarr.storage.ZipStore(temporary, mode="w", compression=zipfile.ZIP_STORED)
    buffer = default_buffer_prototype().buffer

    async def copy() -> None:
        for key in keys:
            await archive.set(key, buffer.from_bytes((source / key).read_bytes()))

    try:
        try:
            asyncio.run(copy())
        finally:
            archive.close()
        with zipfile.ZipFile(temporary) as written:
            names = written.namelist()
        if names != keys:
            raise RuntimeError(f"{target.name}: the archive holds {len(names)} entries for {len(keys)} files of the store.")
        with temporary.open("rb") as handle:
            os.fsync(handle.fileno())
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    temporary.rename(target)
    return target


def _multiscales_of(group: zarr.Group) -> dict:
    """Return the multiscales entry of an OME-Zarr group (NGFF 0.5 and 0.6, or 0.4 at the top level)."""
    attrs: dict[str, Any] = dict(group.attrs.asdict())
    holder: dict[str, Any] = attrs.get("ome", attrs)
    return holder["multiscales"][0]


def _read_multiscales(zarr_path: Path | str) -> dict:
    """Return the multiscales entry of the OME-Zarr group at *zarr_path*, read with zarr alone.

    The entry lists the pyramid levels: ``datasets[i]["path"]`` is the array
    of level ``i`` and ``datasets[i]["coordinateTransformations"]`` holds its
    voxel size. ome_zarr's ``Reader`` gives the same, at the cost of loading
    ome_zarr and dask for every script that opens a volume.
    """
    group = zarr.open_group(store=_store_of(zarr_path), mode="r")
    attrs: dict[str, Any] = dict(group.attrs.asdict())
    holder: dict[str, Any] = attrs.get("ome", attrs)
    multiscales = holder.get("multiscales")
    assert multiscales, "No Multiscales spec found in zarr file"
    return multiscales[0]


def create_omezarr_level(
    zarr_path: Path,
    shape: tuple | Sequence,
    chunk_shape: tuple | Sequence,
    shards: tuple | None = None,
) -> tuple[zarr.Array, str]:
    """Create the array of one more pyramid level in an existing OME-Zarr.

    The array is laid out like the levels ``OmeZarrWriter.add_level`` makes,
    with the data type of level 0. It is not listed in the pyramid metadata
    yet: fill it, then call :func:`register_omezarr_level`. An array of the
    same name that is not listed, left by a run that did not finish, is
    replaced.

    :type zarr_path: str or Path
    :param zarr_path: Path of the OME-Zarr group.
    :type shape: tuple of n `int`
    :param shape: Shape of the level.
    :type chunk_shape: tuple of n `int`
    :param chunk_shape: Chunk size on disk.
    :type shards: tuple of `int`
    :param shards: Dimension of shards. `None` for no sharding.
    :return array, name: The empty array and its path in the group.
    """
    from ome_zarr.format import CurrentFormat

    group = zarr.open_group(str(zarr_path), mode="r+")
    listed = [dataset["path"] for dataset in _multiscales_of(group)["datasets"]]
    level0 = group[listed[0]]
    assert isinstance(level0, zarr.Array)
    name = str(len(listed))
    leftover = Path(zarr_path) / name
    if leftover.exists():
        shutil.rmtree(leftover)
    array = group.require_array(
        name,
        shape=tuple(int(v) for v in shape),
        exact=True,
        chunks=tuple(int(v) for v in chunk_shape),
        shards=shards,
        dtype=level0.dtype,
        chunk_key_encoding=CurrentFormat().chunk_key_encoding,
        dimension_names=[axis["name"] for axis in _axes_of(_multiscales_of(group))],
    )
    return array, name


def register_omezarr_level(zarr_path: Path, name: str, resolution: Sequence[float]) -> None:
    """List a level made with :func:`create_omezarr_level` in the pyramid metadata.

    :type zarr_path: str or Path
    :param zarr_path: Path of the OME-Zarr group.
    :type name: str
    :param name: Path of the array in the group.
    :type resolution: list of float
    :param resolution: Voxel size of the level in the unit of the axes.
    """
    group = zarr.open_group(str(zarr_path), mode="r+")
    attrs: dict[str, Any] = dict(group.attrs.asdict())
    holder: dict[str, Any] = attrs.get("ome", attrs)
    multiscales = holder["multiscales"][0]
    scale = [float(v) for v in resolution]
    # The levels are no longer a factor 2 apart: describe them as a grid written with its levels.
    metadata = {
        "method": "linumpy.io.zarr.OmeZarrWriter.add_level",
        "version": version("ome-zarr"),
        "args": {"max_layer": len(multiscales["datasets"])},
    }
    if "coordinateSystems" in multiscales:
        # OME-Zarr 0.6: the new level gets its translation with its scale.
        paths = [dataset["path"] for dataset in multiscales["datasets"]] + [name]
        scales = [_level_values(dataset, "scale") or [] for dataset in multiscales["datasets"]] + [scale]
        described = build_multiscales(paths, scales, _axes_of(multiscales), metadata, name=multiscales.get("name", "/"))
        multiscales["datasets"] = described["datasets"]
    else:
        # A file of an earlier version keeps the form it has: voxel sizes only.
        multiscales["datasets"].append({"path": name, "coordinateTransformations": [{"type": "scale", "scale": scale}]})
    multiscales["metadata"] = metadata
    group.attrs.update(attrs)


def read_omezarr_origins(zarr_path: Path) -> list[list[float]]:
    """Return, for every pyramid level, the position of the centre of its first voxel.

    This is the translation of the level, in the unit of the axes; zeros for a
    level that has none. The volumes that :class:`OmeZarrWriter` and
    :class:`AnalysisOmeZarrWriter` wrote before OME-Zarr 0.6 list only voxel
    sizes, although their levels share their outer edge too: for such a file
    the positions are ``(v - v0) / 2``, which this function does not assume.

    :type zarr_path: str or Path
    :param zarr_path: Path of the OME-Zarr group.
    :return origins: One position per level, one value per axis, level 0 first.
    """
    origins = []
    for dataset in _read_multiscales(zarr_path)["datasets"]:
        translation = _level_values(dataset, "translation")
        if translation is None:
            scale = _level_values(dataset, "scale")
            assert scale is not None, "A pyramid level has no scale transformation"
            translation = [0.0] * len(scale)
        origins.append([float(v) for v in translation])
    return origins


def read_omezarr_resolutions(zarr_path: Path) -> list[list[float]]:
    """Return the voxel size of every pyramid level of the OME-Zarr at *zarr_path*.

    The levels of a pyramid do not have to be a factor 2 apart: a mosaic grid
    can hold its native resolution at level 0 and, for instance, an isotropic
    10 µm copy at level 1. This lists what is there without opening an array.

    :type zarr_path: str or Path
    :param zarr_path: Path of the OME-Zarr group.
    :return resolutions: One ``[z, y, x]`` voxel size per level, level 0 first.
    """
    resolutions = []
    for dataset in _read_multiscales(zarr_path)["datasets"]:
        scale = _level_values(dataset, "scale")
        assert scale is not None, "A pyramid level has no scale transformation"
        resolutions.append([float(v) for v in scale])
    return resolutions


def read_omezarr_array(
    zarr_path: Path,
    level: int = 0,
    *,
    use_gpu: bool = False,
) -> tuple[Any, list[float]]:
    """Read an OME-Zarr image and materialise it into a single in-memory array.

    Unlike :func:`read_omezarr` (which returns a lazy ``zarr.Array``), this helper
    returns a fully-loaded array sized to fit in host or device memory, plus the
    voxel size for *level*.

    When ``use_gpu=True`` the underlying multiscale array is loaded via
    :func:`linumpy.gpu.zarr_io.read_zarr_to_gpu`, which selects the fastest path
    available at runtime (kvikio / GPUDirect Storage when native mode is on and
    the array is uncompressed; otherwise ``zarr.config.enable_gpu``). The
    returned array is a ``cupy.ndarray``.

    When ``use_gpu=False`` (default) the array is returned as a contiguous
    ``numpy.ndarray`` — keeps existing CPU-only pipelines working unchanged.

    Parameters
    ----------
    zarr_path
        Path to the OME-Zarr group.
    level
        Pyramid level to load (0 = full resolution).
    use_gpu
        If True and CuPy is available, return a device-resident ``cupy.ndarray``
        loaded through the GPU dispatcher.

    Returns
    -------
    array : numpy.ndarray or cupy.ndarray
        Fully-materialised volume.
    scale : list of float
        Voxel size for the requested pyramid level.
    """
    vol, scale = read_omezarr(zarr_path, level=level)
    if use_gpu:
        # Resolve the on-disk path of the actual array (level subdirectory) so
        # the GPU dispatcher can hit kvikio's raw-bytes fast path when possible.
        from linumpy.gpu.zarr_io import read_zarr_to_gpu

        array_path = resolve_omezarr_level_path(zarr_path, level=level)
        return read_zarr_to_gpu(array_path), scale
    return np.asarray(vol[:]), scale


class OmeZarrWriter:
    """Write OME-Zarr files to disk in a pyramidal format, chunk by chunk."""

    fmt: CurrentFormat
    shape: Sequence
    downscale_factor: int
    root: zarr.Group
    axes: list
    zarray: zarr.Array
    level_arrays: list

    def __init__(
        self,
        store_path: Path,
        shape: tuple | Sequence,
        chunk_shape: tuple | Sequence,
        shards: tuple | None = None,
        dtype: type | np.dtype = np.float32,
        overwrite: bool = True,
        downscale_factor: int = 2,
        unit: str = "millimeter",
    ) -> None:
        """
        Class for writing ome-zarr files to disk in a pyramidal format.

        :type store_path: str or Path
        :param store_path: Path to the output zarr group.
        :type shape: tuple of n `int`, with n the number of dimensions.
        :param shape: Shape of the dataset.
        :type chunk_shape: tuple of n `int`, with n the number of dimensions.
        :param chunk_shape: Chunk size on disk.
        :type shards: tuple of `int`
        :param shards: Dimension of shards. `None` for no sharding.
        :type dtype: np.dtype
        :param dtype: Data type of the dataset.
        :type overwrite: bool
        :param overwrite: Overwrite `store_path` if it already exists.
        :type downscale_factor: int
        :param downscale_factor: Downscale factor between levels in the pyramid.
        :type unit: str
        :param unit: Unit of the spatial dimensions.

        Notes
        -----
        * Expected ordering for axes in `shape` and `chunk_shape` is `(c,
            z, y, x)`.
        """
        from ome_zarr.format import CurrentFormat
        from ome_zarr.io import parse_url

        self.fmt = CurrentFormat()
        self.shape = shape
        self.downscale_factor = downscale_factor

        store_path = Path(store_path)
        if store_path.exists() or store_path.is_symlink():
            if overwrite:
                if store_path.is_symlink():
                    store_path.unlink()
                else:
                    shutil.rmtree(store_path)
            else:
                raise ValueError(f"Overwrite set to False and {store_path} non-empty.")

        store_loc = parse_url(store_path, mode="w", fmt=self.fmt)
        assert store_loc is not None
        store = store_loc.store
        self.root = zarr.group(store=store)

        shape = tuple(int(v) for v in shape)
        chunk_shape = tuple(int(v) for v in chunk_shape)

        # create empty array at root of pyramid
        # This is the array we will fill on-the-fly
        self.axes = generate_axes_dict(len(shape), unit=unit)
        self.zarray = self.root.require_array(
            "0",
            shape=shape,
            exact=True,
            chunks=chunk_shape,
            shards=shards,
            dtype=dtype,
            chunk_key_encoding=self.fmt.chunk_key_encoding,
            dimension_names=[axis["name"] for axis in self.axes],  # omit for v0.4
        )
        # Levels the caller fills itself (see add_level).
        self.level_arrays = []

    def add_level(
        self,
        shape: tuple | Sequence,
        chunk_shape: tuple | Sequence,
        shards: tuple | None = None,
    ) -> zarr.Array:
        """Create the array of a further pyramid level that the caller fills itself.

        ``finalize`` builds the lower levels by reading level 0 back from disk.
        When the data of a level is at hand while level 0 is written (a tile
        that is in memory anyway), it is cheaper to write that level in the
        same pass. Levels are numbered in the order they are added, starting
        at 1, and can have any shape. Close the file with ``finalize_levels``.

        :type shape: tuple of n `int`
        :param shape: Shape of the level.
        :type chunk_shape: tuple of n `int`
        :param chunk_shape: Chunk size on disk.
        :type shards: tuple of `int`
        :param shards: Dimension of shards. `None` for no sharding.
        :return array: The empty zarr array of the new level.
        """
        array = self.root.require_array(
            str(len(self.level_arrays) + 1),
            shape=tuple(int(v) for v in shape),
            exact=True,
            chunks=tuple(int(v) for v in chunk_shape),
            shards=shards,
            dtype=self.zarray.dtype,
            chunk_key_encoding=self.fmt.chunk_key_encoding,
            dimension_names=[axis["name"] for axis in self.axes],
        )
        self.level_arrays.append(array)
        return array

    def finalize_levels(self, resolutions: Sequence[Sequence[float]]) -> None:
        """Write the pyramid metadata for level 0 and the levels made with ``add_level``.

        Parameters
        ----------
        resolutions : list of list of float
            Voxel size of each level in the unit of the axes (mm by default),
            level 0 first: one entry for level 0 plus one per added level.
        """
        n_expected = len(self.level_arrays) + 1
        if len(resolutions) != n_expected:
            raise ValueError(f"Expected {n_expected} voxel sizes (one per level), got {len(resolutions)}.")
        for i, res in enumerate(resolutions):
            if len(res) != len(self.shape):
                raise ValueError(f"Voxel size of level {i} has {len(res)} values for {len(self.shape)} axes.")

        metadata = {
            "method": "linumpy.io.zarr.OmeZarrWriter.add_level",
            "version": version("ome-zarr"),
            "args": {"max_layer": len(self.level_arrays)},
        }
        write_multiscales_metadata(self.root, [str(i) for i in range(n_expected)], resolutions, self.axes, metadata)

    def _downsample_pyramid_on_disk(self, parent: zarr.Group, paths: list) -> None:
        """Downsample the high-resolution array at *paths[0]* to fill each remaining level."""
        import dask.array as da
        from ome_zarr.dask_utils import resize as da_resize

        group_path = str(parent.store_path)
        img_path = parent.store_path / parent.path
        image_path = Path(group_path) / parent.path
        print("downsample_pyramid_on_disk", image_path)
        for count, path in enumerate(paths[1:]):
            target_path = image_path / path
            if target_path.exists():
                print(f"path exists: {target_path}")
                continue
            # open previous resolution from disk via dask...
            path_to_array = image_path / paths[count]
            dask_image = da.from_zarr(path_to_array)

            # resize in X and Y
            dims = list(dask_image.shape)
            dims[-1] = dims[-1] // self.downscale_factor
            dims[-2] = dims[-2] // self.downscale_factor
            if len(dims) > 2:
                dims[-3] = dask_image.shape[-3] // self.downscale_factor
            output = da_resize(dask_image, tuple(dims), preserve_range=True, anti_aliasing=False)

            options = {}
            if self.fmt.zarr_format == 2:
                options["dimension_separator"] = "/"
            else:
                options["chunk_key_encoding"] = self.fmt.chunk_key_encoding
                options["dimension_names"] = [axis["name"] for axis in self.axes]
            # write to disk
            da.to_zarr(arr=output, url=img_path, component=path, zarr_format=self.fmt.zarr_format, **options)

    def __setitem__(self, index: Any, data: Any) -> None:
        """Write *data* at *index* into the underlying zarr array."""
        from linumpy.gpu import to_cpu
        from linumpy.io.chunk_writer import write_volume_chunks

        data = to_cpu(data)
        # A whole volume is encoded on threads; anything else, and any layout
        # the threaded writer does not handle, goes through zarr.
        whole = (
            index is Ellipsis
            or index == slice(None)
            or (isinstance(index, tuple) and all(part == slice(None) for part in index))
        )
        if whole and isinstance(data, np.ndarray) and write_volume_chunks(self.zarray, data):
            return
        self.zarray[index] = data

    def __getitem__(self, index: Any) -> Any:
        """Read a slice from the underlying zarr array."""
        return self.zarray[index]

    @property
    def ndim(self) -> int:
        """Number of dimensions."""
        return len(self.shape)

    @property
    def dtype(self) -> np.dtype:
        """Data type of the underlying zarr array."""
        return self.zarray.dtype

    def finalize(self, res: list | tuple, n_levels: int = 5) -> None:
        """
        Finalize the OME-Zarr with traditional power-of-2 pyramid levels.

        Parameters
        ----------
        res : list of float
            Resolution in mm for each axis (e.g., [0.01, 0.01, 0.01] for 10 µm isotropic)
        n_levels : int
            Number of pyramid levels (default: 5). Each level is 2x downsampled.
        """
        if self.level_arrays:
            raise ValueError("This file has levels made with add_level; close it with finalize_levels.")
        n_levels = validate_n_levels(n_levels, self.shape, self.downscale_factor)
        paths = [f"{i}" for i in range(n_levels + 1)]
        self._downsample_pyramid_on_disk(self.root, paths)
        transformations = create_transformation_dict(n_levels + 1, res, len(self.shape))
        scales = [transformation[0]["scale"] for transformation in transformations]

        pyramid_kw = {
            "max_layer": n_levels,
            "method": "resize",
            "downscale": self.downscale_factor,
        }

        ome_zarr_version = version("ome-zarr")
        metadata = {
            "method": "linumpy.io.zarr.OmeZarrWriter._downsample_pyramid_on_disk",
            "version": ome_zarr_version,
            "args": pyramid_kw,
        }

        write_multiscales_metadata(self.root, paths, scales, self.axes, metadata)


def _as_dtype(volume: np.ndarray, dtype: Any) -> np.ndarray:
    """Return a resampled float32 *volume* in *dtype*: integers rounded and kept inside the range of the type."""
    dtype = np.dtype(dtype)
    if dtype.kind == "f":
        return volume.astype(dtype, copy=False)
    if dtype.kind == "b":
        return volume >= 0.5
    limits = np.iinfo(dtype.name)
    # In float64: float32 cannot hold the top of a 32-bit range.
    return np.clip(np.rint(volume.astype(np.float64)), limits.min, limits.max).astype(dtype)


class AnalysisOmeZarrWriter(OmeZarrWriter):
    """
    OmeZarrWriter subclass that supports custom analysis-friendly resolution pyramids.

    This class extends OmeZarrWriter to create pyramid levels at specific target
    resolutions (e.g., 10, 25, 50, 100 µm) instead of traditional power-of-2
    downsampling. This is useful for creating output volumes optimized for
    downstream analysis at specific scales.

    Example
    -------
    >>> writer = AnalysisOmeZarrWriter("output.ome.zarr", shape, chunks, dtype=np.float32)
    >>> writer[:] = data  # Write data at full resolution
    >>> writer.finalize(base_res, target_resolutions_um=[10, 25, 50, 100])

    Notes
    -----
    - Use `finalize()` for traditional power-of-2 pyramids (inherited from OmeZarrWriter)
    - Use `finalize_with_resolutions()` for custom analysis-friendly resolutions
    """

    def _downsample_to_resolution(
        self, parent: zarr.Group, source_path: str, target_path: str, target_shape: tuple | list
    ) -> None:
        """Downsample from *source_path* to *target_path* with a specific target shape."""
        group_path = str(parent.store_path)
        # Remove file:// prefix if present (from zarr URL format)
        group_path = group_path.removeprefix("file://")
        img_path = parent.store_path / parent.path
        image_path = Path(group_path) / parent.path

        full_target_path = image_path / target_path
        if full_target_path.exists():
            print(f"Path exists: {full_target_path}")
            return

        import dask.array as da
        from ome_zarr.dask_utils import resize as da_resize

        # Open source from disk via dask
        path_to_array = image_path / source_path
        dask_image = da.from_zarr(path_to_array)

        output = da_resize(dask_image, tuple(target_shape), preserve_range=True, anti_aliasing=True)

        options = {}
        if self.fmt.zarr_format == 2:
            options["dimension_separator"] = "/"
        else:
            options["chunk_key_encoding"] = self.fmt.chunk_key_encoding
            options["dimension_names"] = [axis["name"] for axis in self.axes]

        da.to_zarr(arr=output, url=img_path, component=target_path, zarr_format=self.fmt.zarr_format, **options)

    def _write_lower_levels(
        self, lower_levels: list[tuple[str, list[int], list[float]]], use_gpu: bool | None, source: Any
    ) -> None:
        """Make the levels below level 0, all from one pass over level 0."""
        if not lower_levels:
            return
        if use_gpu is None:
            from linumpy.gpu import GPU_AVAILABLE

            use_gpu = GPU_AVAILABLE
        if len(self.shape) not in (3, 4):
            # Neither a ZYX nor a CZYX volume: resized chunk by chunk as before.
            for path, shape, _factors in lower_levels:
                self._downsample_to_resolution(self.root, "0", path, shape)
            return

        from linumpy.io.pyramid import downsample_antialiased

        base = source if source is not None else self.root["0"]
        dtype = self.zarray.dtype
        levels = [
            self.root.require_array(
                path,
                shape=tuple(int(v) for v in shape),
                exact=True,
                chunks=tuple(min(int(c), int(s)) for c, s in zip(self.zarray.chunks, shape, strict=True)),
                dtype=dtype,
                chunk_key_encoding=self.fmt.chunk_key_encoding,
                dimension_names=[axis["name"] for axis in self.axes],
            )
            for path, shape, _factors in lower_levels
        ]
        shapes = [shape[-3:] for _path, shape, _factors in lower_levels]
        factors = [level_factors for _path, _shape, level_factors in lower_levels]
        # A CZYX volume is resized one channel at a time: the channels are not mixed.
        channels: list[Any] = [None] if len(self.shape) == 3 else list(range(self.shape[0]))
        for channel in channels:
            volume_in = base if channel is None else base[channel]
            volumes = None
            if use_gpu:
                try:
                    volumes = downsample_antialiased(volume_in, shapes, use_gpu=True, factors=factors)
                except Exception:
                    # Nothing of this channel is on disk yet, so the same products can run in NumPy.
                    logging.getLogger(__name__).warning("Pyramid on the GPU failed, using NumPy", exc_info=True)
            if volumes is None:
                volumes = downsample_antialiased(volume_in, shapes, use_gpu=False, factors=factors)
            for level, volume in zip(levels, volumes, strict=True):
                level[... if channel is None else channel] = _as_dtype(volume, dtype)

    def finalize(
        self,
        res: list | tuple,
        n_levels: int | None = None,
        *,
        target_resolutions_um: tuple | Sequence = (10, 25, 50, 100),
        make_isotropic: bool = True,
        use_gpu: bool | None = None,
        source: Any = None,
    ) -> None:
        """
        Finalize the OME-Zarr with pyramid levels.

        Parameters
        ----------
        res : list of float
            Base resolution in mm (e.g., [0.01, 0.01, 0.01] for 10 µm isotropic,
            or [0.0015, 0.01, 0.01] for anisotropic z=1.5µm, xy=10µm). For a
            CZYX volume: the resolution of z, y, x (a fourth, leading value
            for the channel axis is ignored).
        target_resolutions_um : list of float, optional
            Target resolutions in microns (default: [10, 25, 50, 100]).
            Ignored if n_levels is specified.
        n_levels : int, optional
            If specified, uses traditional power-of-2 downsampling instead of
            custom resolutions (backward compatible with OmeZarrWriter).
        make_isotropic : bool, optional
            If True (default), resamples anisotropic data to produce isotropic
            voxels at each target resolution. Each dimension is scaled independently
            to achieve the target resolution.
            If False, preserves the original aspect ratio by scaling all dimensions
            uniformly based on the finest (smallest) base resolution.
        use_gpu : bool, optional
            Do the matrix products that make the lower levels on the GPU.
            ``None`` (default) uses the GPU when one is available; NumPy gives
            the same levels to rounding. The levels are made in one pass over
            level 0 (see :mod:`linumpy.io.pyramid`), at exactly the ratio of
            the voxel sizes, for every data type: integer volumes are rounded
            to the nearest value. A CZYX volume is resized one channel at a
            time. The levels are weighted means of level 0, so this is for
            intensities; store the levels of a label volume with
            :func:`write_omezarr_levels`.
        source : array, optional
            Level 0 in host memory, when the caller still holds it, so the GPU
            path does not read it back from disk.

        Notes
        -----
        By default, creates pyramid levels at specific analysis-friendly
        resolutions (e.g., 10, 25, 50, 100 µm). If n_levels is provided,
        falls back to traditional power-of-2 downsampling for backward
        compatibility.

        Examples
        --------
        For anisotropic data with base resolution [1.5, 10, 10] µm targeting 25 µm:

        With make_isotropic=True (default):
            - Scale factors: [16.67, 2.5, 2.5] (per-dimension)
            - Output: isotropic 25 µm voxels
            - Shape aspect ratio changes

        With make_isotropic=False:
            - Scale factor: 16.67 (uniform, based on finest dimension 1.5 µm)
            - Output: anisotropic [25, 167, 167] µm voxels
            - Shape aspect ratio preserved
        """
        # Backward compatibility: if n_levels is specified, use parent's power-of-2 method
        if n_levels is not None:
            super().finalize(res, n_levels)
            return
        # A leading channel axis is kept as it is: only z, y, x are resampled.
        lead = [int(v) for v in self.shape[:-3]] if len(self.shape) == 4 else []
        res = list(res)[-3:] if lead else res
        # Convert base resolution to microns
        base_res_um = [r * 1000 for r in res]  # mm to µm
        min_base_res_um = min(base_res_um)

        # Filter target resolutions to only include those >= finest base resolution
        valid_targets = sorted([t for t in target_resolutions_um if t >= min_base_res_um])

        if not valid_targets:
            print(f"WARNING: No valid target resolutions. Base resolution is {base_res_um} µm")
            # Fall back to parent's power-of-2 finalize with no levels
            super().finalize(res, n_levels=0)
            return

        # Inform user about anisotropic handling
        is_anisotropic = max(base_res_um) / min_base_res_um > 1.1  # 10% threshold
        if is_anisotropic:
            if make_isotropic:
                print("Creating ISOTROPIC pyramid from anisotropic data")
                print(f"  Base resolution: {base_res_um} µm (anisotropic)")
                print(f"  Output: isotropic voxels at {valid_targets} µm")
            else:
                print("Creating pyramid PRESERVING ASPECT RATIO")
                print(f"  Base resolution: {base_res_um} µm (anisotropic)")
                print(f"  Scaling uniformly based on finest dimension ({min_base_res_um} µm)")
        else:
            print(f"Creating pyramid with target resolutions: {valid_targets} µm")

        paths = []
        resolutions = []
        lower_levels: list[tuple[str, list[int], list[float]]] = []

        # Get the path to level 0 (base resolution) for downsampling source
        # Remove file:// prefix if present (from zarr URL format)
        group_path = str(self.root.store_path)
        group_path = group_path.removeprefix("file://")  # Remove "file://" prefix

        for i, target_um in enumerate(valid_targets):
            path = f"{i}"
            paths.append(path)

            if make_isotropic:
                # Per-dimension scaling to achieve isotropic target resolution
                # Each dimension scales independently to reach the target resolution
                scale_factors = [target_um / base_res_um_d for base_res_um_d in base_res_um]
            else:
                # Uniform scaling to preserve aspect ratio
                # All dimensions scale by the same factor based on finest resolution
                uniform_scale = target_um / min_base_res_um
                scale_factors = [uniform_scale] * len(base_res_um)

            # Calculate target shape using scale factors
            target_shape = lead + [max(1, int(s / sf)) for s, sf in zip(self.shape[len(lead) :], scale_factors, strict=False)]

            # Calculate target resolution per-dimension
            target_res_mm = [r * sf for r, sf in zip(res, scale_factors, strict=False)]
            resolutions.append([1.0] * len(lead) + target_res_mm)

            # Display resolution info
            target_res_um = [r * 1000 for r in target_res_mm]
            if make_isotropic or not is_anisotropic:
                print(f"  Level {i}: {target_um} µm -> shape {target_shape}")
            else:
                print(f"  Level {i}: {target_res_um} µm -> shape {target_shape}")

            if i == 0 and tuple(target_shape) == tuple(int(v) for v in self.shape):
                # The base already is the first target (a 10 um volume with a
                # 10 um first level): resizing it to its own shape returns the
                # same voxels, at the cost of reading and writing the whole
                # volume once more. Level 0 stays as it was written.
                pass
            elif i == 0:
                # For level 0, we need to replace the base resolution data
                # First downsample to a temp location, then replace
                temp_path = f"_temp_{i}"
                self._downsample_to_resolution(self.root, "0", temp_path, target_shape)

                # Remove original level 0 and rename temp
                original_path = Path(group_path) / self.root.path / "0"
                temp_full_path = Path(group_path) / self.root.path / temp_path

                if original_path.exists():
                    shutil.rmtree(original_path)
                shutil.move(temp_full_path, original_path)
                # The caller's copy of level 0 is no longer what is on disk.
                source = None
            else:
                # The other levels are made from level 0, after this loop.
                lower_levels.append((path, target_shape, scale_factors))

        self._write_lower_levels(lower_levels, use_gpu, source)

        ome_zarr_version = version("ome-zarr")
        metadata = {
            "method": "custom_resolution_pyramid",
            "version": ome_zarr_version,
            "args": {"target_resolutions_um": valid_targets, "make_isotropic": make_isotropic},
        }

        write_multiscales_metadata(self.root, paths, resolutions, self.axes, metadata)
