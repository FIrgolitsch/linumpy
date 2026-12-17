"""Tests for linumpy/intensity/slab_harmonize.py"""

import numpy as np
import pytest

from linumpy.intensity.slab_harmonize import (
    coarse_log_tissue,
    depth_band_field,
    harmonize_slab_intensity,
    local_depth_field,
    plane_log_gains,
    slab_depth_trends,
    slab_log_gains,
    slab_period,
    slab_reference_gains,
)

PERIOD = 10
N_SLABS = 8


def _bounds(n_slabs=N_SLABS, period=PERIOD):
    return [(s * period, (s + 1) * period) for s in range(n_slabs)]


def _tissue(shape=(N_SLABS * PERIOD, 96, 96), seed=0, drift_per_plane=0.0):
    """Smooth anatomy inside a round footprint, optionally drifting with depth."""
    rng = np.random.default_rng(seed)
    nz, ny, nx = shape
    yy, xx = np.mgrid[:ny, :nx]
    base = 0.25 + 0.08 * np.sin(xx / 17.0) * np.cos(yy / 23.0)
    drift = 1.0 + drift_per_plane * np.arange(nz)[:, None, None]
    vol = (base[None] * drift * rng.uniform(0.95, 1.05, size=shape)).astype(np.float32)
    mask = np.broadcast_to(((yy - ny / 2) ** 2 + (xx - nx / 2) ** 2) < (0.42 * ny) ** 2, shape).copy()
    vol[~mask] = 0.0
    return vol, mask


def _slab_levels(vol, mask, bounds):
    return np.array([np.median(vol[a:b][mask[a:b]]) for a, b in bounds])


def test_coarse_log_tissue_averages_only_tissue():
    vol = np.full((2, 16, 16), 0.5, dtype=np.float32)
    mask = np.zeros((2, 16, 16), dtype=bool)
    mask[:, :, :12] = True
    level, weight = coarse_log_tissue(vol, mask, block=8)
    assert level.shape == (2, 2, 2)
    assert weight[0, 0, 0] == 1.0
    assert weight[0, 0, 1] == 0.5
    assert level[0, 0, 1] == pytest.approx(np.log(0.5), abs=1e-5)


def test_coarse_log_tissue_rejects_a_plane_smaller_than_one_cell():
    with pytest.raises(ValueError, match="smaller than one"):
        coarse_log_tissue(np.ones((2, 4, 4), np.float32), np.ones((2, 4, 4), bool), block=8)


def test_slab_period_is_the_median_height():
    assert slab_period([(0, 19), (19, 38), (38, 76), (76, 95)]) == 19


def test_slab_gains_recover_per_slab_factors():
    vol, mask = _tissue()
    bounds = _bounds()
    factors = np.array([1.0, 1.6, 0.7, 1.0, 2.0, 1.1, 0.5, 1.0])
    for (a, b), f in zip(bounds, factors, strict=True):
        vol[a:b] *= f
    level, weight = coarse_log_tissue(vol, mask, block=8)
    gains, info = slab_log_gains(level, weight, bounds)
    recovered = np.exp(gains - gains.mean())
    expected = factors / np.exp(np.log(factors).mean())
    # The loose pull towards the common level shrinks the estimate a little.
    np.testing.assert_allclose(recovered, expected, rtol=0.12)
    assert np.all(np.isfinite(info["steps"]))


def test_slab_gains_ignore_a_step_across_a_missing_slice():
    vol, mask = _tissue()
    bounds = [(0, 10), (10, 20), (20, 40), (40, 50), (50, 60), (60, 70), (70, 80)]
    level, weight = coarse_log_tissue(vol, mask, block=8)
    _gains, info = slab_log_gains(level, weight, bounds)
    # Slab 2 is two cuts tall, so slab 3 does not start one cut below it.
    assert np.isnan(info["steps"][2])
    assert np.isfinite(info["steps"][0])


def test_plane_gains_ramp_over_the_blended_planes():
    gains = np.array([0.0, 1.0])
    out = plane_log_gains(gains, [(0, 10), (10, 20)], 20, blend_planes=4)
    assert out[9] == 0.0
    assert 0.0 < out[10] < out[13] < 1.0
    assert out[14] == 1.0


def test_depth_band_field_finds_a_periodic_ramp_and_ignores_a_trend():
    nz = N_SLABS * PERIOD
    ramp = -0.3 * (np.arange(nz) % PERIOD) / PERIOD
    trend = 0.004 * np.arange(nz)
    level = np.broadcast_to((ramp + trend)[:, None, None], (nz, 12, 12)).astype(np.float32).copy()
    weight = np.ones_like(level)
    field = depth_band_field(level, weight, PERIOD, sigma_cells=2.0)
    inner = slice(PERIOD, nz - PERIOD)
    expected = ramp - ramp[:PERIOD].mean()
    np.testing.assert_allclose(field[inner, 6, 6], expected[inner], atol=0.02)


def test_harmonize_removes_slab_steps_and_depth_bands():
    vol, mask = _tissue()
    clean = vol.copy()
    bounds = _bounds()
    factors = np.array([1.0, 1.5, 0.8, 1.0, 1.8, 1.2, 0.6, 1.0])
    depth = np.exp(-0.5 * np.arange(PERIOD) / PERIOD)
    for (a, b), f in zip(bounds, factors, strict=True):
        vol[a:b] *= f * depth[:, None, None]
    before = _slab_levels(vol, mask, bounds)
    info = harmonize_slab_intensity(vol, mask, bounds, slab_gain=True, band_sigma_px=24, target_level=0.25, block=8)
    after = _slab_levels(vol, mask, bounds)
    assert after.std() / after.mean() < 0.25 * before.std() / before.mean()
    # Depth ramp inside the middle slabs is flattened.
    a, b = bounds[3]
    profile = np.array([np.median(vol[z][mask[z]]) for z in range(a, b)])
    assert profile.max() / profile.min() < 1.1
    # The brain-wide level lands on the requested value.
    assert np.median(vol[mask]) == pytest.approx(0.25, rel=0.08)
    assert info["period"] == PERIOD
    # In-plane structure is kept: each plane still correlates with the clean one.
    z = a + PERIOD // 2
    assert np.corrcoef(vol[z][mask[z]], clean[z][mask[z]])[0, 1] > 0.95


def test_harmonize_leaves_background_and_a_consistent_volume_alone():
    vol, mask = _tissue()
    original = vol.copy()
    harmonize_slab_intensity(vol, mask, _bounds(), slab_gain=True, band_sigma_px=24, block=8)
    assert np.all(vol[~mask] == 0.0)
    ratio = vol[mask] / original[mask]
    assert np.percentile(np.abs(ratio - 1.0), 99) < 0.03


def test_harmonize_keeps_a_structure_that_enters_the_stack():
    """A bright region that appears part-way down must not darken the rest."""
    vol, mask = _tissue()
    nz, ny, nx = vol.shape
    bright = np.zeros((ny, nx), dtype=bool)
    bright[: ny // 3] = True
    for z in range(nz // 2, nz):
        vol[z][bright & mask[z]] *= 2.0
    original = vol.copy()
    harmonize_slab_intensity(vol, mask, _bounds(), slab_gain=True, band_sigma_px=0, block=8)
    plain = mask.copy()
    plain[:, bright] = False
    ratio = vol[plain] / original[plain]
    assert ratio.max() / ratio.min() < 1.06


def test_harmonize_target_level_alone_is_one_scale_factor():
    vol, mask = _tissue()
    original = vol.copy()
    info = harmonize_slab_intensity(vol, mask, _bounds(), slab_gain=False, band_sigma_px=0, target_level=0.5, block=8)
    ratio = vol[mask] / original[mask]
    assert ratio.std() < 1e-5
    assert ratio.mean() == pytest.approx(info["scale"], rel=1e-4)


def test_slab_gains_keep_a_joint_a_few_planes_off_the_period():
    vol, mask = _tissue()
    bounds = [(0, 10), (10, 23), (23, 33), (33, 43), (43, 53), (53, 63), (63, 80)]
    level, weight = coarse_log_tissue(vol, mask, block=8)
    _gains, info = slab_log_gains(level, weight, bounds)
    # Slab 1 is 13 planes tall: a measured joint, not a missing slice.
    assert np.isfinite(info["steps"][1])
    assert np.isfinite(info["steps"][0])


def _slab_anatomy(n_slabs=N_SLABS, period=PERIOD, cells=(12, 12), seed=0):
    """Coarse log level with a different, depth-independent anatomy in every slab."""
    rng = np.random.default_rng(seed)
    per_slab = rng.normal(0.0, 0.2, size=(n_slabs, *cells)).astype(np.float32)
    return np.repeat(per_slab, period, axis=0)


def test_local_depth_field_follows_a_trend_that_differs_between_tissues():
    level = _slab_anatomy()
    depth = (np.arange(level.shape[0]) % PERIOD) / PERIOD
    strength = np.full((12, 12), 0.1, np.float32)
    strength[:, 6:] = 0.5  # white matter on the right keeps a stronger trend
    level -= depth[:, None, None] * strength
    field = local_depth_field(level, np.ones_like(level), _bounds(), sigma_cells=0.0)
    profile = -(depth[:PERIOD] - depth[:PERIOD].mean())
    for s in range(N_SLABS):
        np.testing.assert_allclose(field[s * PERIOD : (s + 1) * PERIOD, 3, 2], 0.1 * profile, atol=1e-5)
        np.testing.assert_allclose(field[s * PERIOD : (s + 1) * PERIOD, 3, 9], 0.5 * profile, atol=1e-5)
    corrected = level - field
    # Each slab is flat in depth again, and keeps its own level.
    assert np.abs(np.diff(corrected.reshape(N_SLABS, PERIOD, 12, 12), axis=1)).max() < 1e-5
    np.testing.assert_allclose(
        corrected.reshape(N_SLABS, PERIOD, 12, 12).mean(axis=1),
        level.reshape(N_SLABS, PERIOD, 12, 12).mean(axis=1),
        atol=1e-5,
    )


def test_local_depth_field_leaves_a_structure_that_is_in_one_slab_only():
    level = _slab_anatomy()
    # A structure that ends inside slab 4: a step with depth in a few cells of one slab.
    level[4 * PERIOD + 5 : 5 * PERIOD, 2:5, 2:5] += 0.6
    field = local_depth_field(level, np.ones_like(level), _bounds(), sigma_cells=0.0)
    assert np.abs(field).max() < 1e-5


def test_local_depth_field_needs_tissue_in_enough_slabs():
    level = _slab_anatomy()
    depth = (np.arange(level.shape[0]) % PERIOD) / PERIOD
    level -= 0.4 * depth[:, None, None]
    weight = np.ones_like(level)
    weight[3 * PERIOD :, :, :3] = 0.0  # these cells hold tissue in three slabs only
    field = local_depth_field(level, weight, _bounds(), sigma_cells=0.0)
    assert np.abs(field[:, :, :3]).max() == 0.0
    assert np.abs(field[:, :, 3:]).max() > 0.1
    # Too few slabs for a median that anatomy drops out of.
    assert not local_depth_field(level[: 3 * PERIOD], weight[: 3 * PERIOD], _bounds(3)).any()


def test_local_depth_field_spreads_into_cells_without_a_profile_of_their_own():
    level = _slab_anatomy()
    depth = (np.arange(level.shape[0]) % PERIOD) / PERIOD
    level -= 0.4 * depth[:, None, None]
    weight = np.ones_like(level)
    weight[::PERIOD, :, 0] = 0.5  # an edge cell that is half tissue in one plane of every slab
    field = local_depth_field(level, weight, _bounds())
    np.testing.assert_allclose(field[:, 5, 0], field[:, 5, 6], atol=1e-4)


def test_local_depth_field_with_slabs_of_uneven_height():
    bounds = [(0, 10), (10, 23), (23, 33), (33, 41), (41, 51), (51, 61), (61, 71), (71, 81)]
    level = np.zeros((81, 6, 6), np.float32)
    for start, end in bounds:
        level[start:end] = -0.03 * np.arange(end - start)[:, None, None]
    field = local_depth_field(level, np.ones_like(level), bounds, sigma_cells=0.0)
    ramp = -0.03 * (np.arange(PERIOD) - 4.5)
    np.testing.assert_allclose(field[0:10, 2, 2], ramp, atol=1e-5)
    # A taller slab keeps the last value below one period, a shorter one is zero-mean over its own planes.
    np.testing.assert_allclose(field[10:20, 2, 2], ramp, atol=1e-5)
    np.testing.assert_allclose(field[20:23, 2, 2], ramp[-1], atol=1e-5)
    np.testing.assert_allclose(field[33:41, 2, 2], -0.03 * (np.arange(8) - 3.5), atol=1e-5)


@pytest.mark.parametrize("n_values", [6, 7])
def test_nanmedian_axis0_matches_numpy(n_values):
    import warnings

    from linumpy.intensity.slab_harmonize import _nanmedian_axis0

    rng = np.random.default_rng(5)
    values = rng.standard_normal((n_values, 9, 30, 31)).astype(np.float32)
    values[rng.random(values.shape) < 0.3] = np.nan
    values[:, :, :4] = np.nan  # columns without any value
    count = np.isfinite(values).sum(axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        expected = np.nanmedian(values, axis=0)
    median = _nanmedian_axis0(values, count)
    assert median.dtype == np.float32
    assert np.array_equal(median, expected, equal_nan=True)


def _slab_levels_by_depth(n_slabs=6, planes=40, cells=(4, 4), decay=0.03, level=0.3):
    """Log level of every slab against depth: one level, one decay, in every cell."""
    depth = np.arange(planes, dtype=np.float32)[:, None, None]
    one = (np.log(level) - decay * depth) * np.ones((1, *cells), dtype=np.float32)
    return [one.copy() for _ in range(n_slabs)], [np.ones(cells, dtype=np.float32) for _ in range(n_slabs)]


def test_slab_depth_trends_recover_a_decay_that_the_slabs_share():
    levels, weights = _slab_levels_by_depth(decay=0.03)
    trends, lost_from, _ = slab_depth_trends(levels, weights, half_window=2, reference=(4, 12))
    for trend, lost in zip(trends, lost_from, strict=True):
        # Zero on the reference planes, and the decay of the slab below them.
        assert abs(float(trend[4:12].mean())) < 0.01
        np.testing.assert_allclose(trend[30] - trend[10], -0.03 * 20, atol=0.01)
        # A factor of 2.3 at the last plane: nowhere lost.
        assert np.all(lost == 40)


def test_slab_depth_trends_mark_where_more_than_the_largest_gain_is_needed():
    levels, weights = _slab_levels_by_depth(decay=0.15)
    trends, lost_from, _ = slab_depth_trends(levels, weights, half_window=2, reference=(4, 12), max_gain=4.0)
    # log(4) / 0.15 is 9.2 planes below the level of the reference planes, which lies near plane 7.
    assert np.all((lost_from[0] >= 15) & (lost_from[0] <= 18))
    assert float(trends[0].min()) == pytest.approx(-np.log(4.0), abs=1e-5)
    # The first planes are never lost, however bright they are against the reference.
    assert np.all(lost_from[0] >= 4)


def test_slab_depth_trends_leave_a_structure_that_is_in_one_slab_only():
    levels, weights = _slab_levels_by_depth(decay=0.03)
    levels[2][15:19] += 0.7
    trends, _, _ = slab_depth_trends(levels, weights, half_window=2, reference=(4, 12))
    # The bright layer is anatomy of slab 2: its trend is that of the other slabs.
    np.testing.assert_allclose(trends[2][15:19], trends[0][15:19], atol=0.01)


def test_slab_depth_trends_need_tissue_in_enough_slabs():
    levels, weights = _slab_levels_by_depth(n_slabs=3)
    trends, lost_from, _ = slab_depth_trends(levels, weights, half_window=2, min_slabs=4)
    assert all(not trend.any() for trend in trends)
    assert all(np.all(lost == 40) for lost in lost_from)
    levels, weights = _slab_levels_by_depth(n_slabs=6)
    for weight in weights:
        weight[0, 0] = 0.5
    trends, _, _ = slab_depth_trends(levels, weights, half_window=2, sigma_cells=0.0)
    # A cell that is half empty in every slab has no profile of its own.
    assert not trends[0][:, 0, 0].any()
    assert trends[0][30, 2, 2] < -0.4


def test_slab_reference_gains_recover_per_slab_factors():
    factors = np.array([1.0, 1.5, 0.7, 1.0, 1.8, 1.1, 0.6, 1.0])
    levels, weights = _slab_levels_by_depth(n_slabs=len(factors), cells=(40, 40))
    for level, factor in zip(levels, factors, strict=True):
        level += np.log(factor)
    gains, steps = slab_reference_gains(levels, weights, reference=(4, 12))
    np.testing.assert_allclose(steps, np.diff(np.log(factors)), atol=1e-4)
    recovered = np.exp(gains - gains.mean())
    expected = factors / np.exp(np.log(factors).mean())
    # The pull towards the common level shrinks the estimate a little.
    np.testing.assert_allclose(recovered, expected, rtol=0.12)


def test_slab_reference_gains_measure_no_step_across_a_missing_slice():
    levels, weights = _slab_levels_by_depth(n_slabs=6, cells=(8, 8))
    for level in levels[3:]:
        level += 0.5
    joined = [True, True, False, True, True]
    gains, steps = slab_reference_gains(levels, weights, joined=joined)
    assert np.isnan(steps[2])
    np.testing.assert_allclose(np.delete(steps, 2), 0.0, atol=1e-5)
    # Inside each half the slabs keep one gain.
    np.testing.assert_allclose(np.diff(gains[:3]), 0.0, atol=1e-6)
    np.testing.assert_allclose(np.diff(gains[3:]), 0.0, atol=1e-6)


def test_slab_reference_gains_use_the_reference_planes_only():
    levels, weights = _slab_levels_by_depth(n_slabs=6, cells=(8, 8))
    # Slab 2 loses its signal below the reference planes: its gain does not change.
    levels[2][20:] -= 2.0
    gains, steps = slab_reference_gains(levels, weights, reference=(4, 12))
    np.testing.assert_allclose(steps, 0.0, atol=1e-5)
    np.testing.assert_allclose(gains, 0.0, atol=1e-5)


def test_slab_reference_gains_follow_the_steps_where_the_slab_levels_drift():
    # Towards the end of the brain every slab is a little dimmer on the tissue it shares with
    # the one before, and its own tissue is much dimmer than the brain as a whole.
    levels, weights = _slab_levels_by_depth(n_slabs=10, cells=(8, 8))
    for s in range(6, 10):
        levels[s] += -0.1 * (s - 5)
    gains, steps = slab_reference_gains(levels, weights)
    np.testing.assert_allclose(steps[5:], -0.1, atol=1e-5)
    # After the gains no joint is left with a step of more than a percent.
    assert np.abs(np.diff(gains) - steps).max() < 0.01


def test_slab_reference_gains_ignore_the_cells_where_the_tissue_of_a_slab_ends():
    # The last slab is 1.5 times brighter where its tissue continues. Under 45 % of the cells it
    # shares with the slab above its tissue has ended: far dimmer there, by another amount in every cell.
    rng = np.random.default_rng(3)
    levels, weights = _slab_levels_by_depth(n_slabs=6, cells=(40, 40))
    for level in levels:
        level += rng.normal(0.0, 0.03, size=(1, 40, 40)).astype(np.float32)
    levels[5] += np.log(1.5)
    ended = rng.random((40, 40)) < 0.45
    levels[5][:, ended] -= rng.uniform(0.6, 2.5, size=int(ended.sum())).astype(np.float32)
    _, steps = slab_reference_gains(levels, weights)
    np.testing.assert_allclose(steps[:4], 0.0, atol=0.01)
    assert abs(steps[4] - np.log(1.5)) < 0.02


MAP = (72, 72)
MEDIUM = np.log(15.0)


def _disc(radius, cells=MAP):
    yy, xx = np.mgrid[: cells[0], : cells[1]]
    return (yy - cells[0] / 2 + 0.5) ** 2 + (xx - cells[1] / 2 + 0.5) ** 2 < radius**2


def _brain_slabs(radii):
    """Slabs with one tissue level inside a disc and embedding medium, 15 times darker, around it."""
    levels, weights = _slab_levels_by_depth(n_slabs=len(radii), cells=MAP)
    for level, radius in zip(levels, radii, strict=True):
        level[:, ~_disc(radius)] -= MEDIUM
    return levels, weights


def test_slab_reference_gains_take_the_level_from_the_tissue_not_from_the_medium_around_it():
    # The same tissue in every slab, in a disc that shrinks towards the end of the brain: the medium
    # around it holds 45 % of the cells of the first slab and 84 % of the last.
    radii = [30, 28, 26, 24, 22, 20, 18, 16]
    levels, weights = _brain_slabs(radii)
    gains, steps = slab_reference_gains(levels, weights, joined=[False] * (len(radii) - 1))
    assert np.isnan(steps).all()
    # Without steps each gain is the level of its slab against the others, and the tissue is the same.
    np.testing.assert_allclose(gains, 0.0, atol=1e-5)


def test_slab_reference_gains_take_the_level_on_the_rim_of_the_tissue():
    # The tissue fills the map but for a frame of medium. Slabs 2 and 3 hold a core twice as bright
    # (white matter) on more than half of all their cells, eight cells or more inside the outline.
    # Their rim is that of the other slabs.
    levels, weights = _slab_levels_by_depth(n_slabs=6, cells=MAP)
    for level in levels:
        level[:, :2] -= MEDIUM
        level[:, -2:] -= MEDIUM
        level[:, 2:-2, :2] -= MEDIUM
        level[:, 2:-2, -2:] -= MEDIUM
    for s in (2, 3):
        levels[s][:, 10:-10, 10:-10] += np.log(2.0)
    gains, _ = slab_reference_gains(levels, weights, joined=[False] * 5)
    np.testing.assert_allclose(gains, 0.0, atol=1e-5)


def test_slab_reference_gains_without_steps_are_the_rim_levels_around_their_median():
    factors = np.array([1.0, 1.3, 0.8, 1.1, 0.9])
    levels, weights = _brain_slabs([30] * len(factors))
    for level, factor in zip(levels, factors, strict=True):
        level += np.log(factor)
    gains, _ = slab_reference_gains(levels, weights, joined=[False] * (len(factors) - 1))
    np.testing.assert_allclose(gains, np.log(factors) - np.median(np.log(factors)), atol=1e-5)


def test_slab_reference_gains_weigh_the_rim_level_against_a_step():
    # Two slabs. On the core and on the medium, three quarters of the cells they share, they are
    # level: the step is zero. Outside the core the tissue of the second is 0.3 brighter, so its
    # rim level is 0.3 higher. A level is trusted to 0.2 and a step to 0.03. Least squares of
    # (d - 0.3)^2 / (2 * 0.2^2) + d^2 / 0.03^2 over the difference d of the two gains:
    levels, weights = _brain_slabs([30, 30])
    levels[1][:, _disc(30) & ~_disc(22.5)] += 0.3
    gains, steps = slab_reference_gains(levels, weights)
    assert steps[0] == pytest.approx(0.0, abs=1e-6)
    pull = 1.0 / (2 * 0.2**2)
    assert gains[1] - gains[0] == pytest.approx(0.3 * pull / (pull + 1.0 / 0.03**2), abs=1e-6)


def test_slab_reference_gains_give_no_level_to_a_slab_with_too_little_tissue():
    # The last slab holds 254 cells of tissue, darker than the others, behind a missing slice.
    levels, weights = _brain_slabs([30, 30, 30, 30, 9])
    levels[4] -= 0.4
    gains, steps = slab_reference_gains(levels, weights, joined=[True, True, True, False])
    np.testing.assert_allclose(steps[:3], 0.0, atol=1e-6)
    # It has no level and no step: its gain stays at zero and it does not move the others.
    np.testing.assert_allclose(gains, 0.0, atol=1e-6)


def test_slab_reference_gains_give_no_level_to_a_slab_whose_tissue_is_not_one_group():
    # The tissue of slab 2 rises by a factor 13.5 across the map: no part of it is a reference.
    levels, weights = _slab_levels_by_depth(n_slabs=5, cells=(40, 40))
    levels[2] += np.linspace(0.0, 2.6, 40, dtype=np.float32)[None, None, :]
    gains, _ = slab_reference_gains(levels, weights, joined=[False] * 4)
    np.testing.assert_allclose(gains, 0.0, atol=1e-6)


def test_slab_reference_gains_follow_the_steps_alone_when_no_slab_has_a_level():
    # Maps of 64 cells have no rim to take a level from.
    factors = np.array([1.0, 1.5, 0.7, 1.0, 1.8, 1.1])
    levels, weights = _slab_levels_by_depth(n_slabs=len(factors), cells=(8, 8))
    for level, factor in zip(levels, factors, strict=True):
        level += np.log(factor)
    gains, steps = slab_reference_gains(levels, weights)
    np.testing.assert_allclose(steps, np.diff(np.log(factors)), atol=1e-5)
    np.testing.assert_allclose(gains, np.log(factors) - np.log(factors).mean(), atol=1e-5)


def test_slab_depth_trends_bring_a_slab_that_falls_off_faster_to_its_own_curve():
    levels, weights = _slab_levels_by_depth(n_slabs=7, cells=(20, 20), decay=0.03)
    # Slab 3 loses a quarter of its signal between planes 12 and 20, in all of its tissue.
    dip = np.clip((np.arange(40, dtype=np.float32) - 12.0) / 8.0, 0.0, 1.0) * np.log(0.75)
    levels[3] += dip[:, None, None]
    trends, _, own = slab_depth_trends(levels, weights, half_window=2, reference=(4, 12))
    for s in (0, 1, 2, 4, 5, 6):
        assert not own[s].any()
    np.testing.assert_allclose(own[3][20:], np.log(0.75), atol=0.02)
    np.testing.assert_allclose(own[3][4:12].mean(), 0.0, atol=1e-5)
    # With its trend removed the slab is as flat as its neighbours.
    flat = levels[3] - trends[3]
    np.testing.assert_allclose(flat[30] - flat[8], (levels[2] - trends[2])[30] - (levels[2] - trends[2])[8], atol=0.02)


def test_slab_depth_trends_leave_a_slab_within_a_few_percent_on_the_shared_trend():
    levels, weights = _slab_levels_by_depth(n_slabs=7, cells=(20, 20), decay=0.03)
    levels[3][20:] += np.log(0.96)
    trends, _, own = slab_depth_trends(levels, weights, half_window=2, reference=(4, 12))
    assert not own[3].any()
    np.testing.assert_allclose(trends[3], trends[2], atol=1e-5)


def test_slab_depth_trends_take_no_own_curve_from_too_few_cells():
    levels, weights = _slab_levels_by_depth(n_slabs=7, cells=(8, 8), decay=0.03)
    levels[3][20:] += np.log(0.6)
    _, _, own = slab_depth_trends(levels, weights, half_window=2, reference=(4, 12), min_cells=200)
    assert not own[3].any()
