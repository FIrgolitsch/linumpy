"""Tests for ``linum-generate-pipeline-report``."""

import zipfile

from linumpy.tests.report_fixture import N_SLICES, SHALLOW, make_run, write_pipeline_config


def test_help(script_runner):
    ret = script_runner.run(["linum-generate-pipeline-report", "--help"])
    assert ret.success


def test_zip_report_holds_the_page_and_the_pictures(script_runner, tmp_path):
    root = make_run(tmp_path / "output")
    config = write_pipeline_config(tmp_path / "nextflow.config")
    out = tmp_path / "report.zip"
    ret = script_runner.run(["linum-generate-pipeline-report", str(root), str(out), "--pipeline_config", str(config)])
    assert ret.success, ret.stderr
    assert "[LOOK] The tissue surface sits at the top of the imaging window" in ret.stdout
    with zipfile.ZipFile(out) as bundle:
        names = set(bundle.namelist())
        page = bundle.read("index.html").decode()
    assert "index.html" in names
    assert f"img/stitch/z{SHALLOW:02d}.jpg" in names and f"img/stitch/z{SHALLOW:02d}.t.jpg" in names
    assert "img/overview/atlas.jpg" in names
    assert page.count('<tr class="slice"') == N_SLICES
    # Every picture the page points at is in the bundle.
    import re

    for address in set(re.findall(r'(?:src|data-full)="(img/[^"]+)"', page)):
        assert address in names, address


def test_html_report_is_one_file_with_the_volume_pictures_only(script_runner, tmp_path):
    root = make_run(tmp_path / "output")
    out = tmp_path / "report.html"
    ret = script_runner.run(["linum-generate-pipeline-report", str(root), str(out), "--subject", "sub-99"])
    assert ret.success, ret.stderr
    page = out.read_text()
    assert "data:image/jpeg;base64," in page
    assert 'src="img/' not in page and "<template" not in page


def test_staged_inputs_with_run_facts_and_a_slice_config(script_runner, tmp_path):
    """The call the workflow makes: staged files, the facts of the run as JSON, the slice list of the stack."""
    import json

    root = make_run(tmp_path / "in", staged=True)
    facts = tmp_path / "run.json"
    facts.write_text(
        json.dumps(
            {
                "params": {"resolution": 10, "registration_slicing_interval_mm": 0.2, "align_to_ras_enabled": True},
                "command": "nextflow run soct_3d_reconst.nf -resume",
                "run_name": "happy_curie",
                "started": "2026-01-02T10:00:00+00:00",
                "config_files": ["/pipe/nextflow.config"],
            }
        )
    )
    config = tmp_path / "slice_config.csv"
    config.write_text("slice_id,use,exclude_reason\n00,false,calibration slice\n01,true,\n")
    out = tmp_path / "report.zip"
    ret = script_runner.run(
        [
            "linum-generate-pipeline-report",
            str(root),
            str(out),
            "--subject",
            "sub-99",
            "--run_json",
            str(facts),
            "--slice_config",
            str(config),
            "--trace",
            str(tmp_path / "absent_trace.txt"),
            "--pipeline_config",
            str(write_pipeline_config(tmp_path / "nextflow.config")),
        ]
    )
    assert ret.success, ret.stderr
    with zipfile.ZipFile(out) as bundle:
        page = bundle.read("index.html").decode()
    assert "happy_curie" in page and "calibration slice" in page
    assert '<code>align_to_ras_enabled</code></td><td class="text">true</td>' in page


def test_text_report_lists_the_findings(script_runner, tmp_path):
    root = make_run(tmp_path / "output")
    out = tmp_path / "report.txt"
    ret = script_runner.run(["linum-generate-pipeline-report", str(root), str(out)])
    assert ret.success, ret.stderr
    text = out.read_text()
    assert text.startswith("Reconstruction report: sub-99") and "[LOOK]" in text


def test_the_call_of_the_workflow_before_the_rebuild_still_works(script_runner, tmp_path):
    """A run that was started before an update calls the report with the options it had then."""
    root = make_run(tmp_path / "output")
    out = tmp_path / "sub-99_quality_report.zip"
    ret = script_runner.run(
        [
            "linum-generate-pipeline-report",
            str(root),
            str(out),
            "--title",
            "Quality Report: sub-99",
            "--format",
            "zip",
            "--overview_png",
            str(root / "correct_bias_field" / "sub-99.png"),
            "--annotated_png",
            str(root / "correct_bias_field" / "sub-99_annotated.png"),
        ]
    )
    assert ret.success, ret.stderr
    with zipfile.ZipFile(out) as bundle:
        assert "<title>Quality Report: sub-99</title>" in bundle.read("index.html").decode()


def test_missing_folder_is_an_error(script_runner, tmp_path):
    ret = script_runner.run(["linum-generate-pipeline-report", str(tmp_path / "absent"), str(tmp_path / "report.zip")])
    assert not ret.success
