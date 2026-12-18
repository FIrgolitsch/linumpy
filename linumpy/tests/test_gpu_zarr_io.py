"""Tests for linumpy/gpu/zarr_io.py: GPU reads when the caller works on another device than zarr's threads."""

import numpy as np
import pytest
import zarr

from linumpy.gpu import GPU_AVAILABLE
from linumpy.gpu.zarr_io import gpu_zarr_context, read_zarr_via_zarr_gpu

pytestmark = pytest.mark.skipif(not GPU_AVAILABLE, reason="GPU not available")


@pytest.fixture
def array_path(tmp_path):
    path = tmp_path / "volume.zarr"
    array = zarr.open_array(str(path), mode="w", shape=(4, 64, 64), chunks=(4, 32, 32), dtype="float32")
    array[:] = np.arange(4 * 64 * 64, dtype=np.float32).reshape(4, 64, 64)
    return path


def _device_ids() -> list[int]:
    import cupy as cp

    return list(range(cp.cuda.runtime.getDeviceCount()))


def test_tiles_read_in_the_context_can_be_used_on_every_device(array_path):
    """A tile read in the context is usable there, whichever device the caller had selected."""
    import cupy as cp

    expected = float(np.asarray(zarr.open_array(str(array_path), mode="r")[:, :32, :32]).mean())
    for device_id in _device_ids():
        with cp.cuda.Device(device_id):
            with gpu_zarr_context():
                tile = zarr.open_array(str(array_path), mode="r")[:, :32, :32]
                assert isinstance(tile, cp.ndarray)
                mean = float(cp.mean(tile.astype(cp.float32)))
            assert mean == pytest.approx(expected)
            # The caller's device is back after the block.
            assert cp.cuda.Device().id == device_id


def test_whole_array_arrives_on_the_callers_device(array_path):
    import cupy as cp

    expected = np.asarray(zarr.open_array(str(array_path), mode="r")[:])
    for device_id in _device_ids():
        with cp.cuda.Device(device_id):
            volume = read_zarr_via_zarr_gpu(array_path)
            assert volume.device.id == device_id
            np.testing.assert_array_equal(cp.asnumpy(volume * 1), expected)
