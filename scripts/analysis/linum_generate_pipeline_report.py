#!/usr/bin/env python3
"""
Write the report of a 3D reconstruction run.

The report is one HTML page that says what came out of the run, what a person
should look at, how each slice did at each stage, and how the run was made. It
is built from the small files the pipeline steps write (metrics, tables,
previews, parameters, the Nextflow trace); no volume is opened.

Give it the published output folder of a run to make or remake a report by hand:

    linum-generate-pipeline-report /path/to/output report.zip

``.zip`` bundles the page with the pictures of every slice; ``.html`` is a
single file with the pictures of the whole volume only; ``.txt`` lists the
findings.
"""

# Configure thread limits before numpy/scipy imports
import linumpy.config.threads  # noqa: F401

import argparse
import time
import zipfile
from pathlib import Path

from linumpy.report import images as report_images
from linumpy.report.collect import collect
from linumpy.report.findings import LOOK, find
from linumpy.report.render import render


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("input_dir", type=Path, help="Published output folder of the run, or the folder the workflow staged.")
    p.add_argument("output_report", type=Path, help="Report to write (.zip, .html or .txt).")
    p.add_argument(
        "--format",
        choices=["zip", "html", "text", "auto"],
        default="auto",
        help="'zip': page and pictures of every slice. 'html': one file, pictures of the volume only.\n"
        "'text': the findings. 'auto' follows the file name. [%(default)s]",
    )
    p.add_argument("--subject", default=None, help="Subject name. Read from the stack's file names when omitted.")
    p.add_argument("--title", default=None, help="Title of the page. Defaults to the subject name.")
    p.add_argument(
        "--slice_config",
        type=Path,
        default=None,
        help="The slice_config.csv the stack used: slices left out and per-slice flags.\n"
        "Without it, a slice_config.csv at the top of the input folder is read.",
    )
    p.add_argument(
        "--run_json",
        type=Path,
        default=None,
        help="Parameters and run facts written by the workflow (JSON with a 'params' object).\n"
        "Without it they are read from README/readme.txt.",
    )
    p.add_argument("--trace", type=Path, default=None, help="Nextflow trace file. [<input_dir>/pipeline_info/trace.txt]")
    p.add_argument(
        "--pipeline_config",
        type=Path,
        default=None,
        help="The pipeline's own nextflow.config, for the default of each parameter.\n[the one next to the installed linumpy]",
    )
    p.add_argument("--no_images", action="store_true", help="Leave the pictures of the slices out of a zip report.")
    p.add_argument("--workers", type=int, default=None, help="Pictures encoded at the same time. [thread budget, at most 8]")
    # Options of the report before it was rebuilt. A workflow that was started before an update still
    # passes them; they are accepted and have no effect.
    p.add_argument("--verbose", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--overview_png", type=Path, default=None, help=argparse.SUPPRESS)
    p.add_argument("--annotated_png", type=Path, default=None, help=argparse.SUPPRESS)
    return p


def text_report(subject: str, findings: list) -> str:
    """Return the findings as plain text."""
    lines = [f"Reconstruction report: {subject}", ""]
    if not findings:
        lines.append("Nothing flagged: no slice or joint stands out from the rest of this brain.")
    for finding in findings:
        lines.append(f"[{'LOOK' if finding.level == LOOK else 'note'}] {finding.title}")
        lines.append(f"       {finding.detail}")
    return "\n".join(lines) + "\n"


def main() -> None:
    """Run function."""
    parser = _build_arg_parser()
    args = parser.parse_args()
    if not args.input_dir.is_dir():
        parser.error(f"Input directory does not exist: {args.input_dir}")

    output = args.output_report
    fmt = args.format
    if fmt == "auto":
        fmt = {".zip": "zip", ".html": "html"}.get(output.suffix.lower(), "text")

    started = time.perf_counter()
    data = collect(
        args.input_dir,
        subject=args.subject,
        slice_config=args.slice_config,
        run_json=args.run_json,
        trace=args.trace,
        pipeline_config=args.pipeline_config,
    )
    findings = find(data)
    read_s = time.perf_counter() - started
    print(f"Read {len(data.slices)} slices and {len(data.joints)} joints of {data.subject} in {read_s:.1f} s")

    output.parent.mkdir(parents=True, exist_ok=True)
    if fmt == "text":
        output.write_text(text_report(data.subject, findings))
    else:
        started = time.perf_counter()
        pictures = report_images.build(
            data, per_slice=fmt == "zip" and not args.no_images, embed=fmt == "html", workers=args.workers
        )
        page = render(data, findings, pictures, title=args.title)
        if fmt == "zip":
            if output.suffix.lower() != ".zip":
                output = output.with_suffix(".zip")
            # The pictures are JPEG already: stored as they are, deflating them gains nothing.
            with zipfile.ZipFile(output, "w") as bundle:
                bundle.writestr("index.html", page, compress_type=zipfile.ZIP_DEFLATED)
                for name, content in pictures.files.items():
                    bundle.writestr(name, content, compress_type=zipfile.ZIP_STORED)
        else:
            output.write_text(page)
        print(f"Encoded {len(pictures.urls)} pictures and wrote the page in {time.perf_counter() - started:.1f} s")

    n_look = sum(1 for finding in findings if finding.level == LOOK)
    print(f"Report saved to: {output} ({output.stat().st_size / 1e6:.1f} MB)")
    print(f"{n_look} to look at, {len(findings) - n_look} notes")
    for finding in findings:
        print(f"  [{'LOOK' if finding.level == LOOK else 'note'}] {finding.title}")


if __name__ == "__main__":
    main()
