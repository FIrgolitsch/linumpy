#!/usr/bin/env python3
import numpy as np


def test_help(script_runner):
    ret = script_runner.run(["linum-normalize-intensities-per-slice", "--help"])
    assert ret.success


def _slab_without_a_cut_face() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Agarose at 3; one region bright at the top and dim below, one empty at the top with a surface deeper down."""
    rng = np.random.default_rng(11)
    nz, ny, nx = 30, 96, 96
    vol = np.full((nz, ny, nx), 3.0, dtype=np.float32) * (1.0 + 0.05 * rng.random((nz, ny, nx)).astype(np.float32))
    above = np.zeros((ny, nx), dtype=bool)  # tissue that starts above the window
    above[12:52, 12:84] = True
    dome = np.zeros((ny, nx), dtype=bool)  # uncut surface at plane 18
    dome[60:86, 20:76] = True
    texture = 1.0 + 0.1 * rng.random((nz, ny, nx)).astype(np.float32)
    level = np.linspace(12.0, 1.0, nz, dtype=np.float32)[:, None, None]  # below the agarose from plane 24 on
    vol[:, above] = (level * texture)[:, above]
    # Its mean over the depth is as bright as the first planes of the other region.
    deep = np.where(np.arange(nz) >= 18, 24.0, 0.5).astype(np.float32)[:, None, None]
    vol[:, dome] = (deep * texture)[:, dome]
    return vol, above, dome


def test_outline_grows_into_dim_tissue_next_to_the_bright_tissue(script_runner, tmp_path):
    import dask.array as da

    from linumpy.io.zarr import read_omezarr, save_omezarr

    # Agarose at 3, bright tissue and, beside it, tissue of the same section that is half as bright:
    # the Otsu threshold falls between the two kinds of tissue.
    rng = np.random.default_rng(5)
    nz, ny, nx = 30, 96, 96
    vol = np.full((nz, ny, nx), 3.0, dtype=np.float32) * (1.0 + 0.05 * rng.random((nz, ny, nx)).astype(np.float32))
    texture = 1.0 + 0.1 * rng.random((nz, ny, nx)).astype(np.float32)
    vol[:, 20:70, 20:50] = (np.linspace(12.0, 1.0, nz, dtype=np.float32)[:, None, None] * texture)[:, 20:70, 20:50]
    vol[:, 20:70, 50:80] = (np.linspace(6.0, 1.0, nz, dtype=np.float32)[:, None, None] * texture)[:, 20:70, 50:80]
    src = tmp_path / "slab.ome.zarr"
    save_omezarr(da.from_array(vol), src, (0.01, 0.01, 0.01), n_levels=0)

    def run(name: str, *extra: str) -> np.ndarray:
        out = tmp_path / name
        ret = script_runner.run(
            [
                "linum-normalize-intensities-per-slice",
                str(src),
                str(out),
                "--no-use_gpu",
                "--n_levels",
                "0",
                "--face_above_window",
                *extra,
            ]
        )
        assert ret.success, ret.stderr
        result, _ = read_omezarr(out, level=0)
        return np.asarray(result[:])

    grown = run("grown.ome.zarr")
    otsu_only = run("otsu.ome.zarr", "--outline_margin", "0")
    dim = (slice(0, 10), slice(24, 66), slice(54, 76))
    assert float(np.mean(otsu_only[dim] > 0)) == 0.0
    assert float(np.mean(grown[dim] > 0)) > 0.95
    # The agarose around the section stays out of the outline.
    assert float(np.abs(grown[:, :14, :]).max()) == 0.0
    assert float(np.abs(grown[:, :, 86:]).max()) == 0.0


def test_face_above_window_keeps_dim_tissue_inside_the_section(script_runner, tmp_path):
    import dask.array as da

    from linumpy.io.zarr import read_omezarr, save_omezarr

    vol, above, dome = _slab_without_a_cut_face()
    src = tmp_path / "slab.ome.zarr"
    save_omezarr(da.from_array(vol), src, (0.01, 0.01, 0.01), n_levels=0)

    def run(name: str, *extra: str) -> np.ndarray:
        out = tmp_path / name
        ret = script_runner.run(
            ["linum-normalize-intensities-per-slice", str(src), str(out), "--no-use_gpu", "--n_levels", "0", *extra]
        )
        assert ret.success, ret.stderr
        result, _ = read_omezarr(out, level=0)
        return np.asarray(result[:])

    plain = run("plain.ome.zarr")
    kept = run("kept.ome.zarr", "--face_above_window")
    inner_above = np.zeros_like(above)
    inner_above[16:48, 16:80] = True
    inner_dome = np.zeros_like(dome)
    inner_dome[64:82, 24:72] = True
    outside = ~(above | dome)
    outside[8:90, 8:88] = False  # leave a margin around the two regions out of the check

    # Deep planes of the region that starts above the window: zero as agarose, kept with the flag.
    assert float(np.mean(plain[27:, inner_above] > 0)) < 0.05
    assert float(np.mean(kept[27:, inner_above] > 0)) > 0.95
    # The uncut surface deeper in the window belongs to the section too.
    assert float(np.mean(kept[20:, inner_dome] > 0)) > 0.95
    # Nothing is left outside the section.
    assert float(np.abs(kept[:, outside]).max()) == 0.0


def test_keep_dim_tissue_gives_the_same_slab_as_a_face_above_the_window(script_runner, tmp_path):
    """The two flags differ in the crop, a step before this one; here they do the same."""
    import dask.array as da

    from linumpy.io.zarr import read_omezarr, save_omezarr

    vol, _, _ = _slab_without_a_cut_face()
    src = tmp_path / "slab.ome.zarr"
    save_omezarr(da.from_array(vol), src, (0.01, 0.01, 0.01), n_levels=0)
    results = []
    for flag in ("--face_above_window", "--keep_dim_tissue"):
        out = tmp_path / f"{flag.strip('-')}.ome.zarr"
        ret = script_runner.run(
            ["linum-normalize-intensities-per-slice", str(src), str(out), "--no-use_gpu", "--n_levels", "0", flag]
        )
        assert ret.success, ret.stderr
        results.append(np.asarray(read_omezarr(out, level=0)[0][:]))
    np.testing.assert_array_equal(results[0], results[1])
