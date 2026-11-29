"""Tests for the reconstruction report (``linumpy.report``)."""

import json
import re
from pathlib import Path

import pytest

from linumpy.report import charts, images
from linumpy.report.collect import collect, read_defaults, read_euler_transform, slice_id_of
from linumpy.report.findings import LOOK, NOTE, find, robust_outliers, slice_list
from linumpy.report.render import changed_parameters, duration, render, seconds
from linumpy.tests.report_fixture import FAR, N_SLICES, SHALLOW, UNMEASURED, make_run, write_pipeline_config


@pytest.fixture(scope="module")
def run(tmp_path_factory: pytest.TempPathFactory):
    """The made-up run, read once for the tests that do not change it."""
    base = tmp_path_factory.mktemp("report")
    root = make_run(base / "output")
    return collect(root, pipeline_config=write_pipeline_config(base / "nextflow.config"))


def test_collect_reads_every_slice_and_joint(run):
    assert run.subject == "sub-99"
    assert sorted(run.slices) == list(range(1, N_SLICES + 1))
    assert len(run.joints) == N_SLICES - 1
    assert run.missing == []
    record = run.slices[3]
    assert set(record.steps) == {"illumination", "stitch", "beam", "crop", "normalize"}
    assert record.value("stitch", "num_tiles") == 300
    assert set(record.images) == {"stitch", "common_space", "illumination"}
    assert len(record.profile) == 50
    assert record.plan_shift == (109.0, 56.0)
    assert run.interval_planes == 20
    assert set(run.images) == {"stack", "stack_annotated", "atlas"}
    assert run.images["stack"].name == "sub-99.png"
    assert run.atlas["rotation_deg"] == [5.73, -11.46, 17.19]


def test_collect_derives_the_depth_step_and_its_source(run):
    joints = {j.moving_id: j for j in run.joints}
    # 44 planes in the slab above, 24 of them under the incoming slab.
    assert joints[2].step == 20 and joints[2].source == "measured"
    assert joints[FAR].step == 32
    assert joints[UNMEASURED].source == "nominal"
    assert joints[2].slant_shift == (0.8, -0.4)
    assert joints[2].pairwise["translation_magnitude"] == 0.7


def test_collect_prefers_the_step_the_stack_wrote(tmp_path):
    root = make_run(tmp_path / "output")
    decisions = root / "stack" / "stacking_decisions.csv"
    lines = decisions.read_text().splitlines()
    lines[0] += ",z_step,z_step_reason,z_step_slope"
    lines[1:] = [line + (",20,planes disagree,0.8" if line.startswith(f"{UNMEASURED},") else ",21,,1.0") for line in lines[1:]]
    decisions.write_text("\n".join(lines) + "\n")
    joints = {j.moving_id: j for j in collect(root).joints}
    assert joints[2].step == 21
    assert joints[UNMEASURED].reason == "planes disagree"
    assert joints[UNMEASURED].slope == pytest.approx(0.8)


def test_collect_reads_the_depth_decisions_the_stack_wrote_to_the_slice_config(tmp_path):
    root = make_run(tmp_path / "output")
    config = tmp_path / "slice_config_stacked.csv"
    rows = ["slice_id,use,depth_step_planes,depth_step_source,depth_planes_left_out", "01,true,,,"]
    rows += [
        f"{sid:02d},true,20,interval (planes disagree),0" if sid == UNMEASURED else f"{sid:02d},true,23,measured,0"
        for sid in range(2, N_SLICES + 1)
    ]
    config.write_text("\n".join(rows) + "\n")
    joints = {j.moving_id: j for j in collect(root, slice_config=config).joints}
    assert joints[2].step == 23
    assert joints[UNMEASURED].step == 20 and joints[UNMEASURED].reason == "planes disagree"


def test_collect_keeps_only_the_slices_of_this_run(tmp_path):
    """A published folder holds files of slices an earlier run used."""
    root = make_run(tmp_path / "output")
    stale = root / "normalize" / "slice_z40_normalize.ome_metrics.json"
    stale.write_text(json.dumps({"step_name": "normalize_intensities", "metrics": {"mean_background": {"value": 99}}}))
    assert 40 not in collect(root).slices


def test_collect_reads_the_staged_layout_and_the_slice_config(tmp_path):
    root = make_run(tmp_path / "in", staged=True)
    config = tmp_path / "slice_config.csv"
    config.write_text(
        f"slice_id,use,exclude_reason,signal_lost\n00,false,calibration slice,\n{SHALLOW:02d},true,,true\n02,true,,\n"
    )
    data = collect(root, slice_config=config)
    assert "illumination" in data.slices[1].steps and "illumination" in data.slices[1].images
    assert data.excluded[0]["exclude_reason"] == "calibration slice"
    assert data.slices[SHALLOW].config["signal_lost"] == "true"
    titles = [f.title for f in find(data)]
    assert any("1 slice is left out" in t for t in titles)
    assert any("flagged as losing their signal" in t for t in titles)


def test_collect_reports_what_it_did_not_find(tmp_path):
    root = make_run(tmp_path / "output")
    for path in (root / "normalize").glob("*z0[1-4]*"):
        path.unlink()
    assert any(entry.startswith("normalize:") for entry in collect(root).missing)


def test_findings_name_the_slab_and_the_joints(run):
    findings = find(run)
    by_tag = {f.tag: f for f in findings}
    assert by_tag["surface at top"].slices == [SHALLOW] and by_tag["surface at top"].level == LOOK
    assert by_tag["depth far from interval"].slices == [FAR]
    assert by_tag["depth not measured"].slices == [UNMEASURED] and by_tag["depth not measured"].level == NOTE
    # The statuses stored in the metrics files are all "error" and are not used.
    assert not any("error" in f.title.lower() for f in findings)
    assert findings[0].level == LOOK


def test_robust_outliers_and_slice_list():
    values = dict.fromkeys(range(20), 1.0) | {7: 1.02, 9: 9.0}
    assert robust_outliers(values, floor=0.5) == [9]
    assert robust_outliers(values, floor=0.5, side="low") == []
    assert robust_outliers({1: 1.0, 2: 50.0}) == []  # too few values to judge
    assert slice_list([3, 1, 2, 7, 9, 10]) == "z01-z03, z07, z09-z10"


def test_changed_parameters_compares_with_the_pipeline_defaults(run):
    changed, unknown = changed_parameters(run)
    names = {name for name, *_ in changed}
    assert names == {"stack_z_step_search_vox", "align_to_ras_enabled"}  # 10 == 10 and 0.200 == 0.200 are not changes
    assert ("made_up_setting", "1") in unknown
    row = next(row for row in changed if row[0] == "stack_z_step_search_vox")
    assert row[1:] == ("16", "12", "Planes searched around the slicing interval")


def test_read_defaults_stops_at_the_end_of_the_params_block(tmp_path):
    defaults = read_defaults(write_pipeline_config(tmp_path / "nextflow.config"))
    assert defaults["resolution"] == ("10", "Voxel size of the reconstruction (µm)")
    assert "cpus" not in defaults
    assert read_defaults(tmp_path / "absent.config") == {}


def test_small_readers(tmp_path):
    assert slice_id_of(Path("out/21/fix_illumination_basic/z21_metrics.json")) == 21
    assert slice_id_of(Path("register_pairwise/slice_z07_normalize/pairwise_registration_metrics.json")) == 7
    assert read_euler_transform(tmp_path / "absent.tfm") == {}
    assert seconds("1h 5m 21s") == 3921 and seconds("450ms") == pytest.approx(0.45) and seconds("-") == 0
    assert duration(3921) == "1 h 05 min" and duration(210) == "3 min 30 s"


def test_charts_cover_their_values_and_mark_the_flagged_slices():
    ticks = charts.nice_ticks(2.44, 5.39)
    assert ticks[0] <= 2.44 and ticks[-1] >= 5.39
    svg = charts.slice_chart([("depth", {1: 9.0, 2: 3.0, 3: 10.0})], "plane", highlight=[2])
    assert svg.count("<circle") == 3 and svg.count('class="dot s0 flag"') == 1
    assert 'data-tip="z02 · depth: 3 plane"' in svg
    assert charts.slice_chart([("empty", {})]) == ""
    joints = charts.joint_chart([(2, 20.0, "measured", "a"), (3, 32.0, "nominal", "b")], 20.0)
    assert joints.count('class="stem') == 2 and "dot joint nominal" in joints
    profiles = charts.profile_chart({1: [1, 2, 4, 2, 1], 2: [4, 2, 1, 1, 1]}, highlight=[2])
    assert profiles.count("<polyline") == 2 and profiles.count("profile flag") == 1


def test_images_are_smaller_and_come_with_thumbnails(run):
    pictures = images.build(run, workers=2)
    assert "overview/stack_annotated" in pictures.urls and "stitch/z03" in pictures.urls
    thumb, full = pictures.urls["stitch/z03"]
    assert thumb == "img/stitch/z03.t.jpg" and full == "img/stitch/z03.jpg"
    assert pictures.files[full][:2] == b"\xff\xd8"  # JPEG
    assert len(pictures.files[thumb]) < len(pictures.files[full])
    embedded = images.build(run, per_slice=False, embed=True, workers=1)
    assert embedded.files == {} and set(embedded.urls) == {"overview/stack", "overview/stack_annotated", "overview/atlas"}
    assert embedded.urls["overview/atlas"][1].startswith("data:image/jpeg;base64,")


def test_render_writes_every_section_and_links_the_findings(run):
    findings = find(run)
    page = render(run, findings, images.build(run, workers=2))
    sections = re.findall(r'<section id="(\w+)"', page)
    assert sections == [
        "summary",
        "findings",
        "slices",
        "stitching",
        "depth_profile",
        "intensity",
        "placement",
        "depth",
        "atlas",
        "run",
        "pictures",
    ]
    assert page.count('<tr class="slice"') == N_SLICES
    assert f'<template id="pics-{SHALLOW}">' in page
    for finding in findings:
        assert f'href="#{finding.section}"' in page
    assert "surface at top" in page and "Settings that differ from the pipeline defaults (2)" in page
    assert "http://" not in page and "https://" not in page  # the page loads nothing from the network
    assert "nextflow run reconst.nf -resume" in page


def test_render_leaves_out_what_the_run_did_not_do(tmp_path):
    """A run without the atlas step, the previews or a trace still gives a page."""
    import shutil

    root = make_run(tmp_path / "output")
    for name in ("align_to_ras", "previews", "common_space_previews", "pipeline_info", "estimate_slab_slant", "README"):
        shutil.rmtree(root / name)
    data = collect(root)
    page = render(data, find(data), images.build(data, per_slice=False, embed=True, workers=1))
    sections = re.findall(r'<section id="(\w+)"', page)
    assert "atlas" not in sections and "pictures" not in sections
    assert "depth" in sections and "slices" in sections
